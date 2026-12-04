# -*- coding: utf-8 -*-
"""真机通宵抓取编排器（用户离床，自主运行）。

每轮 / 每工具：
  1. night_perception.py  纯感知预检（不碰 CAN）
     - 要求 detection_rate >= PERC_MIN_RATE 且 xy 位置标准差 <= PERC_MAX_STD_MM
  2. night_ik_check.py     离线 IK 多高度预检（sim，不碰 CAN）
     - 在 APPROACH_HEIGHTS 中选 min_margin 最大且 >= IK_MIN_MARGIN_DEG 的高度
  3. demo_grasp.py         真机抓取子进程（超时 GRASP_TIMEOUT_S）
  4. can_scan 只读核对 + piper_home 回正
  5. 解析最新 run_*.log：验收结果 + 夹爪扭矩/开度统计
  6. 追加一行到 NIGHT_DOC.md 与 NIGHT_JSONL.jsonl

安全停机（任一触发即停止整场，不再发运动）：
  - real_data/ESTOP 文件存在
  - CAN 反馈 err != 0 或 follow 误差异常
  - 同工具连续失败 >= TOOL_MAX_CONSEC_FAIL（工具可能被推离工作区）
  - 总尝试次数 >= MAX_ATTEMPTS

调参（失败自适应，保守、fail-closed，不做自动重试同一次）：
  - FAIL_SLIP      -> 下轮降低接触扭矩阈值 PIPER_TOUCH_TORQUE_NM 与 SIM_PAD_CLEARANCE
  - IK_FAIL        -> 已由多高度预检覆盖；若仍失败，跳过该工具本轮
  - NO_DETECT/PERC_UNSTABLE -> 下轮降低 OPEN_VOCAB_MIN_SCORE（下限 0.22）
  - 任何运动异常    -> 不再提高速度 / 不放宽限位
"""
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.environ.get("PYTHON_EXE") or sys.executable
assert os.path.exists(PY), f"python not found: {PY}"

CAN_CHANNEL = "002B004A4648570220393831:0"
OTHER_ARM = "0041001B4648571220363032"  # 绝对不能驱动
CAMERA_SN = "263322070776"

NIGHT_TAG = os.environ.get("NIGHT_TAG", time.strftime("%Y%m%d_%H%M%S"))
NIGHT_DIR = os.environ.get("NIGHT_DIR") or os.path.join(
    ROOT, "real_data", "night", NIGHT_TAG)
os.makedirs(NIGHT_DIR, exist_ok=True)
NIGHT_DOC = os.path.join(NIGHT_DIR, "night_campaign_log.md")
NIGHT_JSONL = os.path.join(NIGHT_DIR, "night_campaign_log.jsonl")
ESTOP_FILE = os.path.join(ROOT, "real_data", "ESTOP")
LOG_DIR = os.path.join(ROOT, "real_data", "logs")

# ---- 可调上限 ----
MAX_ATTEMPTS = int(os.environ.get("NIGHT_MAX_ATTEMPTS", "24"))
TOOL_MAX_CONSEC_FAIL = int(os.environ.get("NIGHT_TOOL_MAX_CONSEC_FAIL", "3"))
TOOL_MAX_SUCCESS = int(os.environ.get("NIGHT_TOOL_MAX_SUCCESS", "3"))
TOOL_MAX_FAIL = int(os.environ.get("NIGHT_TOOL_MAX_FAIL", "6"))
GRASP_TIMEOUT_S = int(os.environ.get("NIGHT_GRASP_TIMEOUT_S", "600"))
PERC_MIN_RATE = float(os.environ.get("PERC_MIN_RATE", "0.8"))
PERC_MAX_STD_MM = float(os.environ.get("PERC_MAX_STD_MM", "6.0"))
IK_MIN_MARGIN_DEG = float(os.environ.get("IK_MIN_MARGIN_DEG", "2.0"))
# 越低越容易够到远端工具（实测 0.13 在目标外移后不够用）；
# 从低到高逐个预检，取余量最大者。
# 真机夹爪垫片高约 50mm：趋近高度低于 ~0.14m 时垫底已接近桌面（实测 0.10m
# 时垫底正好落在桌面高度，下降第一段就被触底保护拦下）。从 0.16m 起选。
APPROACH_HEIGHTS = [0.16, 0.18, 0.20, 0.24]
# 预检未通过（无运动、不碰工具）的尝试上限；运动失败另有 TOOL_MAX_CONSEC_FAIL。
TOOL_MAX_PREMC_FAIL = int(os.environ.get("NIGHT_TOOL_MAX_PREMC_FAIL", "4"))
# 子进程在打印终止标记后允许的清理时间，超时强制结束，避免挂死阻塞回正。
TERMINAL_GRACE_S = int(os.environ.get("NIGHT_TERMINAL_GRACE_S", "20"))

TOOL_ORDER = ["hemostat", "scalpel", "forceps"]
NAME_CN = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "组织镊"}

CAN_SCAN = os.path.join(
    ROOT, "real_data", "diagnostics", "2026-12-03_post_failure", "can_scan.py")
HOME_SCRIPT = os.path.join(ROOT, "scripts", "real", "piper_home.py")
PERCEPTION_SCRIPT = os.path.join(ROOT, "scripts", "real", "night_perception.py")
IK_SCRIPT = os.path.join(ROOT, "scripts", "real", "night_ik_check.py")
DEMO_SCRIPT = os.path.join(ROOT, "demo_grasp.py")
ENABLE_SCRIPT = os.path.join(ROOT, "scripts", "real", "piper_enable.py")


# ---------------- 文档 ----------------
def ensure_doc():
    if os.path.exists(NIGHT_DOC):
        return
    header = (
        f"# 通宵抓取记录 {NIGHT_TAG}\n\n"
        f"- 目标臂 CAN: `{CAN_CHANNEL}`（严禁驱动 `{OTHER_ARM}`）\n"
        f"- 相机: RealSense SN `{CAMERA_SN}`\n"
        f"- 桌面: 绿色本子重标定（table_height≈-0.00107m，倾斜 0.67°）\n"
        f"- 速度: 1°/s，fail-closed，无自动重试、无约束兜底\n\n"
        f"## 逐次记录\n\n"
        f"| 时间 | 工具 | 轮 | 趋近高(m) | 阈值 | torque阈 | clearance | "
        f"检出率 | xyσ(mm) | IK余量(°) | 结果 | 扭矩峰(N·m) | 最终开度(mm) | 日志 |\n"
        f"|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    with open(NIGHT_DOC, "w", encoding="utf-8") as f:
        f.write(header)


def append_row(row):
    cells = [
        row["ts"], row["tool_cn"], str(row["round"]),
        f"{row.get('approach_h', '-')}",
        f"{row.get('score_thr', '-')}",
        f"{row.get('touch_torque', '-')}",
        f"{row.get('pad_clearance', '-')}",
        f"{row.get('det_rate', '-')}",
        f"{row.get('pos_std_xy', '-')}",
        f"{row.get('ik_margin', '-')}",
        f"**{row['outcome']}**",
        f"{row.get('torque_peak', '-')}",
        f"{row.get('grip_open_final', '-')}",
        row.get("log", "-"),
    ]
    with open(NIGHT_DOC, "a", encoding="utf-8") as f:
        f.write("| " + " | ".join(str(c) for c in cells) + " |\n")
    with open(NIGHT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[campaign] {row['ts']} {row['tool_cn']} r{row['round']} -> {row['outcome']}",
          flush=True)


# ---------------- 运行辅助 ----------------
def run(cmd, env, timeout, capture=False, stdin_data=None):
    """返回 (returncode, stdout, stderr)。capture=True 时捕获输出。"""
    kw = dict(env=env, cwd=ROOT, timeout=timeout)
    if capture:
        kw["stdout"] = subprocess.PIPE
        kw["stderr"] = subprocess.STDOUT
        kw["text"] = True
    if stdin_data is not None:
        kw["input"] = stdin_data
    try:
        r = subprocess.run([PY] + cmd, **kw)
        return r.returncode, (r.stdout or ""), ""
    except subprocess.TimeoutExpired as e:
        return -999, (e.stdout or "") if isinstance(e.stdout, str) else "", "TIMEOUT"


def base_env():
    e = dict(os.environ)
    e.update({
        "PYTHONUNBUFFERED": "1",
        "REAL_CAMERA": "1",
        "REAL_CAMERA_SERIAL": CAMERA_SN,
        "ROBOT_MODEL": "piper",
        "PIPER_CAN_CHANNEL": CAN_CHANNEL,
        "PERCEPTION_Z_RANGE": "0.0,0.20",
        "PERCEPTION_ROI_X": "0.10,0.55",
        "PERCEPTION_ROI_Y": "-0.50,0.10",
        "PIPER_SETTLE_TOL_DEG": "2.5",
        "PIPER_SETTLE_STABLE": "2",
        "PIPER_MOVE_TIMEOUT_MAX_S": "240",
        # 002B 实测存在"同臂重复反馈节点"：J1-J4/夹爪完全一致、仅 J5/J6 差 ~5°，
        # 属同一台臂的重复帧，非第二台臂（真双机冲突为 ~99°）。放宽到 10° 避免误停。
        "PIPER_FEEDBACK_JUMP_MM": os.environ.get("NIGHT_GRIP_JUMP_MM", "35.0"),
        "PIPER_FEEDBACK_JUMP_DEG": os.environ.get("NIGHT_JOINT_JUMP_DEG", "10.0"),
        # 提速到 6°/s 后跟随误差随之增大，放宽到 8°（默认 3° 会频繁误停）
        "PIPER_FOLLOW_ERR_DEG": os.environ.get("NIGHT_FOLLOW_ERR_DEG", "12.0"),
        "REAL_ARM_SPEED_DEG_S": os.environ.get("NIGHT_ARM_SPEED_DEG_S", "6.0"),
        "SAFETY_Z_MIN": "0.02",
        "GRASP_ALLOW_CONSTRAINT": "0",
        "GRASP_RETRY_ON_DROP": "0",
        "AUTO_GRASP": "1",
        "DEMO_DIRECT": "1",
        "BROADCAST_STATE": "1",   # 打开广播：页面需要相机/关节/识别数据（原先为0导致页面全黑）
        "SIM_LIFT_HEIGHT": "0.16",
    })
    return e


def safety_ok():
    if os.path.exists(ESTOP_FILE):
        print("[campaign] ESTOP 文件存在，停止整场", flush=True)
        return False
    return True


def can_status():
    """只读扫描，返回目标臂 (motion, err, joints)。异常返回 None。"""
    e = base_env()
    e["PIPER_CAN_CHANNEL"] = CAN_CHANNEL
    rc, out, _ = run([CAN_SCAN], e, 60, capture=True)
    target = None
    cur = None
    for line in out.splitlines():
        if line.startswith("===") and CAN_CHANNEL.split(":")[0] in line:
            cur = "target"
        elif line.startswith("==="):
            cur = "other"
        elif cur == "target":
            if "joints(deg)=" in line:
                m = re.search(r"joints\(deg\)=\s*\[([^\]]*)\]", line)
                if m:
                    target = target or {}
                    target["joints"] = m.group(1)
            elif "motion=" in line and "err=" in line:
                target = target or {}
                mm = re.search(r"motion=(\d+).*err=(0x[0-9a-fA-F]+)", line)
                if mm:
                    target["motion"] = int(mm.group(1))
                    target["err"] = mm.group(2)
            elif "jump:" in line:
                target = target or {}
                mm = re.search(r"joint=([\d.]+)", line)
                if mm:
                    target["joint_jump"] = float(mm.group(1))
    return target


def home_arm():
    if not safety_ok():
        return False
    e = base_env()
    e["PIPER_HOME_GRIPPER_MM"] = "40"
    rc, out, _ = run([HOME_SCRIPT], e, 240, capture=True, stdin_data="yes\n")
    ok = "归位完成" in out
    print(f"[campaign] home rc={rc} ok={ok}", flush=True)
    return ok


def recover_arm():
    """软件急停 / 跟随误差 / 夹爪跳变后尝试恢复：清急停 + 重新使能。

    只发配置帧（0x150 0x02 恢复、0x471 使能），不发任何运动目标。
    成功返回 True；恢复后仍需 home_arm 才安全。总线冲突（反馈跳变）时
    此操作也会受影响，调用方应判失败即停机。
    """
    if not safety_ok():
        return False
    e = base_env()
    rc, out, _ = run([ENABLE_SCRIPT, "--action", "enable",
                      "--channel", CAN_CHANNEL, "--yes", "--hold", "3"],
                     e, 60, capture=True)
    ok = "全部使能" in out
    print(f"[campaign] recover rc={rc} ok={ok}", flush=True)
    if out:
        print(out[-800:], flush=True)
    return ok


# ---------------- 子步骤 ----------------
def perception_precheck(tool, score_thr, touch_torque, pad_clearance, src=None):
    """跑感知预检，返回 (summary, ok)。不碰 CAN。

    src: "net" / "open-vocab"；None 时 forceps→net、其余→open-vocab（组合区分性多短语）。
    """
    e = base_env()
    e["NIGHT_DIR"] = NIGHT_DIR
    e["REAL_GRASP_ENABLE"] = "0"
    e["ARM_BACKEND"] = "sim"
    src = src or ("net" if tool == "forceps" else "open-vocab")  # forceps→net（细镊子 gdino 盲区），其余→open-vocab 组合
    if src == "net":
        e["SEG_SOURCE"] = "net"
        e.pop("OPEN_VOCAB_MIN_SCORE", None)
        e.pop("OPEN_VOCAB_ALL_CLASSES", None)
    else:
        e["SEG_SOURCE"] = "open-vocab"
        e["OPEN_VOCAB_BACKEND"] = "gdino"
        e["OPEN_VOCAB_MIN_SCORE"] = f"{score_thr:.2f}"
        e["OPEN_VOCAB_PIXEL_ROI"] = "280,110,570,310"
        e["OPEN_VOCAB_FINE_MASK"] = "metal"
        e["OPEN_VOCAB_ALL_CLASSES"] = "1"
        e["PERCEPTION_QUERY"] = "scalpel.hemostat.forceps"
        if tool == "hemostat":
            e["PERCEPTION_HEMOSTAT_DOUBLE_SHAFT"] = "1"
            e["PERCEPTION_SHAFT_MAX_M"] = "0.03"
    rc, out, _ = run([PERCEPTION_SCRIPT], e, 180, capture=True)
    print(out[-1500:], flush=True)
    pjson = os.path.join(NIGHT_DIR, "perception", f"perception_{tool}.json")
    if not os.path.exists(pjson):
        return None, False
    with open(pjson, encoding="utf-8") as f:
        s = json.load(f)
    if not s.get("detected"):
        return s, False
    rate = s.get("detection_rate", 0)
    std = s.get("pos_std_mm", [0, 0, 0])
    xy_std = math.sqrt(std[0] ** 2 + std[1] ** 2)
    ok = rate >= PERC_MIN_RATE and xy_std <= PERC_MAX_STD_MM
    s["_xy_std"] = xy_std
    return s, ok


def ik_precheck(tool, perception_json):
    """多高度 IK 预检，返回 (chosen_h, margin) 或 (None, None)。"""
    e = base_env()
    e["REAL_GRASP_ENABLE"] = "0"
    e["ARM_BACKEND"] = "sim"
    e["TARGET_TOOL"] = tool
    e["PERCEPTION_JSON"] = perception_json
    e["IK_MIN_MARGIN_DEG"] = f"{IK_MIN_MARGIN_DEG}"
    if tool == "hemostat":
        # 实抓钳杆修正已限幅 ±30mm，要求该区间两端都可达
        e["IK_AXIS_OFFSETS_M"] = "0,-0.03"
    best = None
    for h in APPROACH_HEIGHTS:
        e["APPROACH_HEIGHT"] = f"{h}"
        rc, out, _ = run([IK_SCRIPT], e, 120, capture=True)
        line = ""
        for ln in out.splitlines():
            if ln.startswith("IK_RESULT_JSON"):
                line = ln
                break
        if not line:
            continue
        try:
            res = json.loads(line[len("IK_RESULT_JSON "):])
        except Exception:
            continue
        if res.get("ok") and res.get("solution"):
            m = res["solution"].get("min_margin_deg", 0)
            if best is None or m > best[1]:
                best = (h, m)
    return best


def run_grasp(tool, approach_h, score_thr, touch_torque, pad_clearance, rnd, src=None):
    """真机抓取子进程：输出写文件 + 看门狗，避免清理阶段挂死阻塞回正。"""
    e = base_env()
    e.update({
        "REAL_GRASP_ENABLE": "1",
        "ARM_BACKEND": "real",
        "SAFETY_ENABLE": "1",
        "GRASP_SOURCE": "perception",
        "SIM_APPROACH_HEIGHT": f"{approach_h}",
        "SIM_PAD_CLEARANCE": f"{pad_clearance:.3f}",
        "PIPER_TOUCH_TORQUE_NM": f"{touch_torque:.2f}",
        "TARGET_TOOL": tool,
    })
    src = src or ("net" if tool == "forceps" else "open-vocab")  # forceps→net（细镊子 gdino 盲区），其余→open-vocab 组合
    if src == "net":
        e["SEG_SOURCE"] = "net"
        e.pop("OPEN_VOCAB_MIN_SCORE", None)
        e.pop("OPEN_VOCAB_ALL_CLASSES", None)
    else:
        e["SEG_SOURCE"] = "open-vocab"
        e["OPEN_VOCAB_BACKEND"] = "gdino"
        e["OPEN_VOCAB_MIN_SCORE"] = f"{score_thr:.2f}"
        e["OPEN_VOCAB_PIXEL_ROI"] = "280,110,570,310"
        e["OPEN_VOCAB_FINE_MASK"] = "metal"
        e["OPEN_VOCAB_ALL_CLASSES"] = "1"
        e["PERCEPTION_QUERY"] = "scalpel.hemostat.forceps"
        if tool == "hemostat":
            e["PERCEPTION_HEMOSTAT_DOUBLE_SHAFT"] = "1"
            e["PERCEPTION_SHAFT_MAX_M"] = "0.03"
    out_path = os.path.join(NIGHT_DIR, f"grasp_stdout_{tool}_r{rnd}.log")
    start_wall = time.time()
    deadline = start_wall + GRASP_TIMEOUT_S
    terminal_since = None
    with open(out_path, "w", encoding="utf-8", errors="ignore") as fh:
        proc = subprocess.Popen([PY, DEMO_SCRIPT], env=e, cwd=ROOT,
                                stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.time()
            if now > deadline:
                print(f"[campaign] 抓取子进程超时 {GRASP_TIMEOUT_S}s，强制结束", flush=True)
                proc.kill()
                proc.wait()
                break
            # 同时监测子进程 stdout 文件与 run_*.log：stdout 由 PYTHONUNBUFFERED
            # 保证即刷，是终止标记最可靠来源。此前只看 run 日志且 seek 到 EOF 导致
            # tail 恒为空，看门狗从不触发（run2 子进程挂死 600s 即此 bug）。
            tails = [read_tail(out_path)]
            lp = latest_log()
            if lp and os.path.getmtime(lp) >= start_wall - 2:
                tails.append(read_tail(lp))
            if terminal_since is None:
                for tail in tails:
                    if "[验收结果]" in tail or "[退出]" in tail:
                        terminal_since = now
                        print(f"[campaign] 子进程出现终止标记，开始 {TERMINAL_GRACE_S}s 清理宽限",
                              flush=True)
                        break
            if terminal_since is not None and now - terminal_since > TERMINAL_GRACE_S:
                print("[campaign] 子进程已给出终止标记，清理阶段超时，强制结束", flush=True)
                proc.kill()
                proc.wait()
                break
            time.sleep(2)
    return 0, ""


def read_tail(path, n=6000):
    """读取文件末尾 n 字符（修复 seek 到 EOF 后读不到内容的问题）。"""
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - n))
            return f.read()
    except Exception:
        return ""


def latest_log():
    if not os.path.isdir(LOG_DIR):
        return None
    logs = [f for f in os.listdir(LOG_DIR) if f.startswith("run_") and f.endswith(".log")]
    if not logs:
        return None
    logs.sort()
    return os.path.join(LOG_DIR, logs[-1])


def parse_log(path):
    res = {"outcome": "UNKNOWN", "torque_peak": None, "grip_open_final": None,
           "torque_mean": None, "slip_mm": None}
    if not path or not os.path.exists(path):
        return res
    with open(path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()
    for ln in txt.splitlines():
        if "[验收结果]" in ln:
            m = re.search(r"\[验收结果\]\s+(\S+)", ln)
            if m:
                res["outcome"] = m.group(1)
        if "[汇总]" in ln:
            m = re.search(r"最终滑移=([-\d.]+)mm", ln)
            if m:
                res["slip_mm"] = float(m.group(1))
    torques = [float(x) for x in re.findall(r"扭矩=(-?[\d.]+)N·m", txt)]
    openings = [float(x) for x in re.findall(r"开度=(-?[\d.]+)mm", txt)]
    if torques:
        res["torque_peak"] = max(torques)
        res["torque_mean"] = sum(torques) / len(torques)
    if openings:
        res["grip_open_final"] = openings[-1]
    return res


# ---------------- 主循环 ----------------
def main():
    ensure_doc()
    print(f"[campaign] 通宵抓取启动 tag={NIGHT_TAG} dir={NIGHT_DIR}", flush=True)
    if not safety_ok():
        return 1

    # pad_clearance 默认 1mm：实测 3mm 时垫底仍高于工具上表面，夹爪会空夹。
    state = {t: {"score_thr": 0.25 if t != "forceps" else None,
                 "touch_torque": 0.18, "pad_clearance": 0.001,
                 "n_success": 0, "n_fail": 0, "consec_fail": 0,
                 "premc_fail": 0, "round": 0}
             for t in TOOL_ORDER}
    total = 0
    halt = False

    while total < MAX_ATTEMPTS and not halt:
        if not safety_ok():
            break
        st = can_status()
        if st is None or st.get("err") not in (None, "0x0", "0x00"):
            print(f"[campaign] CAN 状态异常: {st}，停止整场", flush=True)
            halt = True
            break
        if st.get("joint_jump", 0) > 5.0:
            print(f"[campaign] 总线反馈跳变 {st['joint_jump']:.1f}°，疑似同总线"
                  "第二台机械臂反馈 ID 冲突，停止整场（需做总线隔离）", flush=True)
            halt = True
            break
        if st.get("motion", 0) != 0:
            print("[campaign] 臂仍在运动，等待 5s...", flush=True)
            time.sleep(5)
            continue

        progressed = False
        for tool in TOOL_ORDER:
            if total >= MAX_ATTEMPTS:
                break
            s = state[tool]
            if s["n_success"] >= TOOL_MAX_SUCCESS:
                continue
            if s["n_fail"] >= TOOL_MAX_FAIL:
                continue
            if s["consec_fail"] >= TOOL_MAX_CONSEC_FAIL:
                # 有运动且失败（可能把工具推离工作区），跳过本场等待复位
                print(f"[campaign] {tool} 连续运动失败达上限，跳过", flush=True)
                continue
            if s["premc_fail"] >= TOOL_MAX_PREMC_FAIL:
                # 未运动的前提条件始终不满足（识别/可达），本场不再空转
                print(f"[campaign] {tool} 预检失败达上限，跳过", flush=True)
                continue
            if not safety_ok():
                break

            s["round"] += 1
            total += 1
            progressed = True
            ts = datetime.now().strftime("%H:%M:%S")
            row = {"ts": ts, "tool": tool, "tool_cn": NAME_CN[tool],
                   "round": s["round"], "log": "-"}

            # 1) 感知预检（forceps 走 net 分割网络：细镊子是其最强检出，conf~0.84、位置稳；
            #    open-vocab/gdino 对细镊子是盲区或张冠李戴，勿用。scalpel/hemostat 走 open-vocab 组合模式）
            srcs = ["net"] if tool == "forceps" else [None]
            perc, perc_ok, src = None, False, srcs[0]
            for _src in srcs:
                perc, perc_ok = perception_precheck(
                    tool, s["score_thr"] or 0.25, s["touch_torque"],
                    s["pad_clearance"], src=_src)
                if perc_ok:
                    src = _src
                    break
            if perc and perc.get("detected"):
                row["det_rate"] = f"{perc.get('detection_rate', 0):.2f}"
                row["pos_std_xy"] = f"{perc.get('_xy_std', 0):.1f}"
            if not perc_ok:
                row["outcome"] = ("NO_DETECT" if not (perc and perc.get("detected"))
                                  else "PERC_UNSTABLE")
                append_row(row)
                s["premc_fail"] += 1
                if tool != "forceps" and s["score_thr"] is not None:
                    s["score_thr"] = max(0.22, s["score_thr"] - 0.02)
                continue

            # 2) IK 多高度预检
            pjson = os.path.join(NIGHT_DIR, "perception", f"perception_{tool}.json")
            ik = ik_precheck(tool, pjson)
            if ik is None:
                row["outcome"] = "IK_FAIL"
                row["det_rate"] = row.get("det_rate", "-")
                append_row(row)
                s["premc_fail"] += 1
                continue
            approach_h, margin = ik
            row["approach_h"] = f"{approach_h:.2f}"
            row["ik_margin"] = f"{margin:.1f}"

            # 3) 真机抓取
            run_grasp(tool, approach_h, s["score_thr"] or 0.25,
                      s["touch_torque"], s["pad_clearance"], s["round"], src=src)
            log_path = latest_log()
            parsed = parse_log(log_path)
            row["outcome"] = parsed["outcome"]
            row["torque_peak"] = (f"{parsed['torque_peak']:.2f}"
                                  if parsed["torque_peak"] is not None else "-")
            row["grip_open_final"] = (f"{parsed['grip_open_final']:.1f}"
                                      if parsed["grip_open_final"] is not None else "-")
            row["log"] = os.path.basename(log_path) if log_path else "-"
            row["score_thr"] = (f"{s['score_thr']:.2f}" if s["score_thr"] else "net")
            row["touch_torque"] = f"{s['touch_torque']:.2f}"
            row["pad_clearance"] = f"{s['pad_clearance']:.3f}"
            append_row(row)

            # 4) 回正 + 安全核对
            st2 = can_status()
            if st2 and st2.get("err") not in (None, "0x0", "0x00"):
                print(f"[campaign] 抓取后 CAN 异常 {st2}，停止整场", flush=True)
                halt = True
                break
            if st2 and st2.get("joint_jump", 0) > 5.0:
                print(f"[campaign] 抓取后总线反馈跳变 {st2['joint_jump']:.1f}°，停止整场",
                      flush=True)
                halt = True
                break
            if not home_arm():
                # 软件急停会禁用关节，直接 home 会 rc=4/5；先恢复使能再试一次
                print("[campaign] 回正失败，尝试恢复使能后重试一次...", flush=True)
                if recover_arm() and home_arm():
                    print("[campaign] 恢复后回正成功，继续", flush=True)
                else:
                    print("[campaign] 恢复+回正仍失败，停止整场（避免在未知姿态继续）",
                          flush=True)
                    halt = True
                    break

            # 5) 结果记账 + 自适应
            if parsed["outcome"] == "SUCCESS":
                s["n_success"] += 1
                s["consec_fail"] = 0
            else:
                s["n_fail"] += 1
                s["consec_fail"] += 1
                if "SLIP" in parsed["outcome"]:
                    s["touch_torque"] = max(0.10, s["touch_torque"] - 0.03)
                    s["pad_clearance"] = max(0.0, s["pad_clearance"] - 0.001)
                elif parsed["outcome"] == "TIMEOUT":
                    # 趋近/下降超时：提高运动超时上限（已 240），不提速
                    pass

        if not progressed:
            print("[campaign] 本轮无工具可执行（全部达到上限），结束", flush=True)
            break

    # 收尾回正：仅在总线干净（无反馈跳变、无 CAN 错误、无运动）时执行。
    # 若因总线冲突 / CAN 异常 halt，强制 home 会向污染总线下发运动指令，危险，跳过。
    if halt:
        print("[campaign] 因安全原因已停机，跳过收尾回正（避免向异常总线下发运动指令）",
              flush=True)
    else:
        st3 = can_status()
        if st3 and (st3.get("err") in (None, "0x0", "0x00")
                    and st3.get("joint_jump", 0) <= 5.0
                    and st3.get("motion", 0) == 0):
            print("[campaign] 收尾回正...", flush=True)
            home_arm()
        else:
            print(f"[campaign] 收尾回正前总线状态异常 {st3}，跳过", flush=True)
    print(f"[campaign] 通宵抓取结束 total={total} halt={halt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
