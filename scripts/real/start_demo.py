#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""真机演示单一入口（只需双击/运行这一个）。

作用：
  1) 预检：清掉残留的 python 抓取类进程（防 CAN 被占）、检查 ESTOP 标志；
  2) 启动 dashboard 页面服务（HTTP:8899，页面内含可用急停按钮）；
  3) 启动真机抓取编排 night_campaign（多轮尝试、失败回正、关闭二次定位）；
  4) 自动打开浏览器页面（**只有页面可见**，不弹 Tk 小程序、不弹 PyBullet GUI）；
  5) 退出/中断时：强杀子进程树 -> 释放 CAN -> 回零。

用法：
    set PIPER_CAN_CHANNEL=002B004A4648570220393831:0
    python scripts/real/start_demo.py
可选环境变量：
    DEMO_MAX_ATTEMPTS   抓取总轮数（默认 6）
    DEMO_SPEED_DEG_S    真机速度（默认 6.0）
    DEMO_WS_PORT        广播端口（默认 8765）
    DEMO_HTTP_PORT      页面端口（默认 8899）
    DEMO_NO_BROWSER=1   不自动开浏览器
"""
import os
import platform
import subprocess
import sys
import time
import webbrowser

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
_IS_WIN = platform.system().lower().startswith("win")

WS_PORT = int(os.environ.get("DEMO_WS_PORT", "8765"))
HTTP_PORT = int(os.environ.get("DEMO_HTTP_PORT", "8899"))
MAX_ATTEMPTS = int(os.environ.get("DEMO_MAX_ATTEMPTS", "6"))
SPEED = os.environ.get("DEMO_SPEED_DEG_S", "6.0")

_MARKERS = ("demo_grasp.py", "night_campaign.py", "dashboard.py")


def _log(msg):
    print(f"[start_demo] {msg}", flush=True)


def _kill_tree(pid):
    if _IS_WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.kill(pid, 9)
        except Exception:
            pass


def _list_python_cmdlines():
    """返回 [(pid, cmdline)]；wmic 不可用（Win11 已移除）时用 PowerShell CIM 兜底。"""
    out = []
    if not _IS_WIN:
        return out
    try:
        r = subprocess.run(
            ["wmic", "process", "where", "name='python.exe'",
             "get", "processid,commandline", "/format:csv"],
            capture_output=True, text=True, timeout=15)
        for line in (r.stdout or "").splitlines():
            line = line.strip()
            if not line or "CommandLine" in line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            cmd = ",".join(parts[1:-1])
            pid = parts[-1].strip()
            if pid.isdigit():
                out.append((int(pid), cmd))
    except Exception:
        pass
    if out:
        return out
    try:
        ps = ("Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
              "ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=25)
        for line in (r.stdout or "").splitlines():
            if "|" not in line:
                continue
            pid, cmd = line.split("|", 1)
            if pid.strip().isdigit():
                out.append((int(pid.strip()), cmd))
    except Exception:
        pass
    return out


def preflight_cleanup():
    """清掉残留的抓取/页面进程，避免 002B CAN 适配器被占用。"""
    me = os.getpid()
    killed = 0
    for pid, cmd in _list_python_cmdlines():
        if pid == me:
            continue
        if any(m in cmd for m in _MARKERS):
            _log(f"清理残留进程 PID={pid} ({cmd[:80]})")
            _kill_tree(pid)
            killed += 1
    if killed:
        time.sleep(1.5)
    _log(f"预检完成：清理 {killed} 个残留进程")

    estop = os.path.join(_ROOT, "real_data", "ESTOP")
    if os.path.exists(estop):
        _log("⚠ 检测到 ESTOP 标志仍置位：请先在页面点「解除」，否则不会运动。")
    return True


def home_arm():
    """释放 CAN 后回零（finally 调用）。"""
    env = dict(os.environ)
    env["PIPER_HOME_YES"] = "1"
    env["PYTHONUTF8"] = "1"
    _log("回零中（释放 CAN 后）...")
    try:
        r = subprocess.run([PY, os.path.join(_ROOT, "scripts", "real", "piper_home.py")],
                           env=env, cwd=_ROOT, timeout=180)
        _log(f"回零结束 rc={r.returncode}")
        return r.returncode == 0
    except Exception as exc:
        _log(f"回零失败: {exc}")
        return False


def main():
    preflight_cleanup()

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["NIGHT_MAX_ATTEMPTS"] = str(MAX_ATTEMPTS)
    env["NIGHT_ARM_SPEED_DEG_S"] = SPEED
    env["REAL_ARM_SPEED_DEG_S"] = SPEED
    env["NIGHT_TAG"] = "demo_" + time.strftime("%H%M%S")
    env["BROADCAST_STATE"] = "1"
    env["PIPER_FOLLOW_ERR_DEG"] = env.get("PIPER_FOLLOW_ERR_DEG", "12.0")
    env["PIPER_FEEDBACK_JUMP_DEG"] = env.get("PIPER_FEEDBACK_JUMP_DEG", "10.0")
    env["PIPER_FEEDBACK_JUMP_MM"] = env.get("PIPER_FEEDBACK_JUMP_MM", "20.0")

    # 1) 页面服务（只做展示 + 急停，不占 CAN）
    _log(f"启动页面服务 http://127.0.0.1:{HTTP_PORT}/ ...")
    dash = subprocess.Popen([PY, os.path.join(_ROOT, "scripts", "real", "dashboard.py"),
                             "--port", str(HTTP_PORT), "--ws-port", str(WS_PORT)],
                            env=env, cwd=_ROOT)
    time.sleep(2.0)

    # 2) 打开浏览器（只有页面可见）
    url = f"http://127.0.0.1:{HTTP_PORT}/"
    if os.environ.get("DEMO_NO_BROWSER", "0") != "1":
        try:
            webbrowser.open(url)
            _log(f"已打开浏览器：{url}")
        except Exception:
            _log(f"请手动打开：{url}")

    # 3) 抓取编排（多轮、失败回正、无二次定位）
    _log(f"启动真机抓取编排（最多 {MAX_ATTEMPTS} 轮，速度 {SPEED}°/s）...")
    camp = subprocess.Popen([PY, os.path.join(_ROOT, "scripts", "real", "night_campaign.py")],
                            env=env, cwd=_ROOT)

    rc = 0
    try:
        # 任一子进程异常退出即收尾
        while True:
            if dash.poll() is not None:
                _log(f"页面服务退出 rc={dash.returncode}")
                rc = 1
                break
            if camp.poll() is not None:
                _log(f"抓取编排结束 rc={camp.returncode}")
                rc = camp.returncode or 0
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        _log("用户中断")
    finally:
        _log("收尾：强杀子进程树 ...")
        for p in (camp, dash):
            if p.poll() is None:
                _kill_tree(p.pid)
        time.sleep(1.5)
        home_arm()
    return rc


if __name__ == "__main__":
    sys.exit(main())
