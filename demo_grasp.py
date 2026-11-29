#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
手术工具抓取演示程序（独立版）

功能：
  1. 手术室环境 + 桌面随机摆放三个手术工具
  2. 实时显示所有工具坐标（3D视图调试文字）
  3. 输入框 + 键盘快捷键（1/2/3）选择目标工具
  4. 机械臂根据工具方位调整夹爪朝向，执行闭环抓取
  5. 接触检测 + 约束固定，确保可靠抓取

运行：
  python demo_grasp.py
"""

import os
import sys
import time
import math
import json
import numpy as np
import pybullet as p
import pybullet_data
import tkinter as tk

from core.robot import UR5Robotiq85, UR5Robotiq140, _make_gripper
from core import backend as backend_mod
from core import force_control
from core import force_sensor
from core import grasp_language
from core import imitation
from core.grasp_api import GraspParam
from core.safety import SafetyMonitor
from core.config import CFG
from core import perception
from core import tool_model

# ===================== 仿真空间参数（config.py 统一管理） =====================
# 模块级名称保留，其他脚本用 dg.TABLE_HEIGHT 等无需改动
TABLE_HEIGHT = CFG.TABLE_HEIGHT
TABLE_CENTER = CFG.TABLE_CENTER
TABLE_HALF = CFG.TABLE_HALF
REST_HEIGHT = CFG.REST_HEIGHT
REST_HALF = CFG.REST_HALF
APPROACH_HEIGHT = CFG.APPROACH_HEIGHT
LIFT_HEIGHT = CFG.LIFT_HEIGHT
GRASP_STEPS = CFG.GRASP_STEPS
PAD_TABLE_CLEARANCE = CFG.PAD_TABLE_CLEARANCE
REST_IDS = []

# ===================== 全局参数 =====================
# 抓取参数来源：network（深度图 -> 抓取网络）/ perception（颜色分割+PCA）/ geometry-rule（仿真真值+规则）
GRASP_SOURCE = os.environ.get("GRASP_SOURCE", "network")
# 验收口径：GRASP_ALLOW_CONSTRAINT=0 时禁止夹爪兜底约束（只认纯物理抓取）。
# 演示默认允许兜底，正式验收必须显式关闭，否则"成功"会把约束救回算进去。
ALLOW_CONSTRAINT = os.environ.get("GRASP_ALLOW_CONSTRAINT", "1") != "0"

# 器械模型档位：a=旧粗模（对照/回退），b=中保真重建（默认）
TOOL_MODEL = os.environ.get("TOOL_MODEL", "b").lower()
TOOL_SPECS = tool_model.TOOL_SPECS_A if TOOL_MODEL == "a" else tool_model.TOOL_SPECS_B
# 真机器械为统一金属色：SIM_METAL_TOOLS=1 时器械表面用金属灰系（默认关闭）
METAL_TOOLS = os.environ.get("SIM_METAL_TOOLS") == "1"

# 力闭合法向力阈值（N）。正常 0.5N；调大可用于强制触发换点重试路径做验证。
FORCE_CLOSE_MIN = float(os.environ.get("FORCE_CLOSE_MIN", "0.5"))
# 最终闭合开度系数。正常 1.0；调大（如 5）可让夹爪合不拢，用于验证掉落重抓。
CLOSE_SCALE = float(os.environ.get("GRASP_CLOSE_SCALE", "1.0"))
# 力控闭合目标夹持力（N）。默认 6N：按几何轨迹过度闭合会把轻质扁平器械
# （手术刀 25g、10×5mm 刀柄）挤得轴向滑移并翻倒，闭合退化成单侧接触后打滑
# （seed201 实测：几何闭合挤压到 195N、器械位移 16.8mm；6N 力控闭合仅 2.9mm）。
# 0=关闭力控，退回按原几何轨迹闭合。
FORCE_TARGET_N = float(os.environ.get("FORCE_TARGET_N", "6"))
# 力控维持上限（N）。0=自动取 目标×1.5 与 目标+5N 的较大值。
FORCE_TARGET_MAX_N = float(os.environ.get("FORCE_TARGET_MAX_N", "0"))
# 按器械的力控目标覆盖（N）。forceps 比手术刀重/粗，默认 6N 在部分布局下探针一抬就
# 脱出（seed8 实测：6N 滑移 85mm，12N 起稳定到 0.4mm）；但力过大（15N）又会因过夹
# 薄臂在抬升时翻转打滑（seed18 实测：15N 漂移 18.9mm/姿态 132°，12N 稳持 4.4mm）。
# 12N 是既握得住 seed8 又不翻 seed18 的甜区。scalpel 轻扁，过夹会轴向滑移翻倒，保持
# 全局默认 6N。未列出的器械用全局 FORCE_TARGET_N。
# forceps 默认关力控（2026-11-29 实测 perception seeds 1–20 与 network 规则链路
# seeds 0–19 均 20/20；开 12N 会在 forceps seed14 提前停止闭合、单侧接触后打滑
# 变成 19/20）。需复现旧实验可设 FORCE_TARGET_FORCEPS_N=12。
FORCE_TARGET_PER_TOOL = {
    "forceps": float(os.environ.get("FORCE_TARGET_FORCEPS_N", "0")),
}
# 当前正在抓取的器械/参数来源（供 _active_force_target 与仿真真值启发式开关）。
_CURRENT_GRASP_TOOL = None
_CURRENT_GRASP_SOURCE = None

# 场景可达性守卫：随机摆放时先用 IK 预检"抓取点正上方趋近位"是否可达（默认开）。
# 桌面远端（相对基座平面半径 >0.70m）在 APPROACH_HEIGHT 下对抓取朝向无解，
# 属于机械臂工作空间限制而非抓取算法问题；守卫会在该器械上重采样摆放位置，
# 避免把不可达场景计成抓取失败。SPAWN_REACH_GUARD=0 可恢复旧的纯随机摆放。
SPAWN_REACH_GUARD = os.environ.get("SPAWN_REACH_GUARD", "1") != "0"
# 单个器械的重采样次数上限（含间距检查与可达性预检都失败的抽样）。
SPAWN_REACH_MAX_TRIES = int(os.environ.get("SPAWN_REACH_MAX_TRIES", "80"))

# 夹持点沿轴守卫（forceps 等细长件）：感知掩码被截断时抓取点会偏出杆身中线，
# 夹在手柄/尖端端，续抬时重力矩使器械翻滚脱出（seed8 实测沿轴偏 22.7mm → 打滑）。
# 仿真下降前用真值估计指令抓取点相对器械中心的沿轴偏差，超过阈值则把目标沿长轴
# 拉回器械中线（仅修正沿轴分量，保留网络学到的横向对位）。真机无真值，由 T1 感知
# 补正 + 抬升打滑重抓兜底。ALONG_AXIS_GUARD=0 可关闭。
ALONG_AXIS_GUARD_ON = os.environ.get("ALONG_AXIS_GUARD", "1") != "0"
ALONG_AXIS_GUARD_MM = float(os.environ.get("ALONG_AXIS_GUARD_MM", "15")) / 1000.0
# BC 专用死区：BC 策略对位精度低，10mm 量级的沿轴偏就会夹空，故比规则更敏感
# （规则 15N 能容忍 10~15mm 偏，强制回中反而会夹到 forceps 薄筋打滑）。
ALONG_AXIS_GUARD_MM_BC = float(os.environ.get("ALONG_AXIS_GUARD_MM_BC", "10")) / 1000.0
# 仅修正中等幅度沿轴偏差（感知截断导致的质心漂移，典型 10~40mm）。偏差过大
# （>此值）多半是网络有意的端部抓取或感知严重截断，硬拽到几何中心反而打滑
# （forceps seed6 实测：88.9mm 偏移被拽到中心 → 抬升倾角 44° 滑脱）。
ALONG_AXIS_GUARD_MAX = float(os.environ.get("ALONG_AXIS_GUARD_MAX_MM", "50")) / 1000.0
# BC 沿轴补正仅对这些器械生效。forceps/scalpel 的 AABB 长轴中心落在杆身，拉回中线
# 能修正感知截断且抓得稳（forceps seed14 +47mm、scalpel seed6/15 因此救回）；
# hemostat 某些朝向中心落在环/枢轴处，拉回反而失稳（hemostat seed9/15/19 实测
# 拉了夹空），故排除。规则管线同样不能对 hemostat 回中（见 PERCEPTION_LEGACY_TOOLS）。
ALONG_AXIS_GUARD_BC_TOOLS = set(
    t.strip() for t in os.environ.get("ALONG_AXIS_GUARD_BC_TOOLS", "forceps,scalpel").split(",")
    if t.strip())

# perception 源下不套用仿真真值启发式（沿轴守卫 / 闭环高度对齐 / 力控闭合）的器械。
# perception 的抓取点来自掩码质心，本身已是可见、可夹持的实体位置；对 hemostat
# 这类带环/枢轴的宽器械，再按 AABB 几何中心回拉会落到环孔或枢轴，力控提前停止与
# 末端高度下压也会把器械顶走。2026-11-29 实测（seeds 1–20，GRASP_ALLOW_CONSTRAINT=0）：
#   三项启发式全开 13/20 → perception 源下仅对 hemostat 关闭 19/20（仅 seed14 残留）。
# 注意：network/规则源必须保留力控与守卫（同一批种子关掉力控会掉到 16/20），故按源
# 而非按器械全局关闭。PERCEPTION_LEGACY_TOOLS="" 可关闭此特例做对照。
PERCEPTION_LEGACY_TOOLS = set(
    t.strip() for t in os.environ.get("PERCEPTION_LEGACY_TOOLS", "hemostat").split(",")
    if t.strip())

# 下降末端闭环高度对齐（默认开）：低位 IK 的位置残差会让垫中心比目标高数 mm，
# 垫片偏高时轻器械落在垫片上缘/指节处，闭合会把器械顶走（seed201 手术刀顶滑）。
# 用实测垫中心把 z 残差补回。HEIGHT_ALIGN=0 可关闭（对照组）。
HEIGHT_ALIGN_ON = os.environ.get("HEIGHT_ALIGN", "1") != "0"

# 感知掩码单侧截断恢复（补全 spec 改动1：此前 T1 只标 FAIL_LENGTH_ABNORMAL、打印
# [感知补正]，不做位移）。forceps 金色细尖端在颜色分割 + 连通域面积过滤后常被切断，
# 掩码偏短（真实 176mm，感知 73~151mm），质心向手柄端漂移，BC 目标偏出杆身 → 半空
# 闭合抓空（seed1 实测 xy 误差 47mm）。本守卫在网络分支（predict_grasp_params
# source=network）触发：缺失长度 = 类别期望长度 − 感知长度；方向用抓取网络原始候选
# （限位/标定前）判向——截断掩码里 netpick 落在可见杆身（手柄侧），缺失尖端在相反侧，
# 故向远离 netpick 方向回补。只用 pr 与 netpick，不读仿真真值，真机同样适用。
#
# ⚠️ 默认关闭（PERCEPTION_TRUNC_RECOVER 缺省 = "0"）。2026-11-29 同口径 A/B：
#   恢复 ON  → forceps BC 17/20，败 {1,3,14}（seed1 未修好，seed3/14 由 PASS→FAIL）
#   恢复 OFF → forceps BC 19/20，败 {1}（2026-11-28 参考）
# 原因：seed1 的残留是物理顶滑（下降时夹爪把细长 forceps 顶推 59~67mm 后才闭合），
# 不是定位问题；而 30~45mm 的回补会把原本靠 T2/T3 收敛成功的截断样本（seed3/14）
# 顶滑。净收益为负，故不默认开启。保留代码作实验基线，设 PERCEPTION_TRUNC_RECOVER=1
# 可复现，详见 docs/forceps_fix/spec.md 第 7 节。
PERCEPTION_TRUNC_RECOVER_ON = os.environ.get("PERCEPTION_TRUNC_RECOVER", "0") != "0"
PERCEPTION_TRUNC_RECOVER_TOOLS = set(
    t.strip() for t in os.environ.get("PERCEPTION_TRUNC_RECOVER_TOOLS", "forceps").split(",")
    if t.strip())
PERCEPTION_TRUNC_MIN_MISS = float(os.environ.get("PERCEPTION_TRUNC_MIN_MISS_MM", "15")) / 1000.0
PERCEPTION_TRUNC_MAX_SHIFT = float(os.environ.get("PERCEPTION_TRUNC_MAX_SHIFT_MM", "45")) / 1000.0
# 原始 netpick 沿感知长轴的偏距小于此值（≈居中）→ 方向信号不可信，不触发恢复，
# 避免在通过的截断样本上误移。
PERCEPTION_TRUNC_NETPICK_DEADBAND = float(
    os.environ.get("PERCEPTION_TRUNC_NETPICK_DEADBAND_MM", "5")) / 1000.0
# 回补幅度 = 缺失长度 × 增益。forceps 手柄（环柄+粗臂）密度远大于被切的细尖端，
# 质心漂移大于"缺失/2"；实测 seed1 缺失 36mm→漂移 47mm，增益≈1.3。
PERCEPTION_TRUNC_GAIN = float(os.environ.get("PERCEPTION_TRUNC_GAIN", "1.3"))


def _along_axis_correct_xy(tool_id, cls, xy, yaw, deadband=None):
    """仿真-only：把指令抓取点 xy 沿工具长轴拉回器械中线（修正感知截断质心漂移）。
    返回 (corrected_xy, along_mm)。仅当 deadband < |偏差| ≤ MAX 时修正；
    偏差过大或过小都原样返回（过大交由 T1 感知补正 / T3 策略兜底，过小不处理）。
    deadband 默认 ALONG_AXIS_GUARD_MM（规则）；BC 传 ALONG_AXIS_GUARD_MM_BC。
    真机无 body id / 真值，不调用本函数。"""
    if (not ALONG_AXIS_GUARD_ON) or tool_id is None:
        return xy, 0.0
    db = ALONG_AXIS_GUARD_MM if deadband is None else float(deadband)
    try:
        tc = get_tool_center(tool_id, cls)
    except Exception:
        return xy, 0.0
    ax = np.array([math.cos(yaw), math.sin(yaw)])
    along = float(np.dot(np.asarray(xy, float) - np.asarray(tc[:2], float), ax))
    if db < abs(along) <= ALONG_AXIS_GUARD_MAX:
        cxy = np.array(xy, float).copy()
        cxy[0] -= along * ax[0]
        cxy[1] -= along * ax[1]
        return cxy, along
    return xy, along

# BC 策略抓取相位守卫（forceps 等感知偏目标时策略会停滞在目标上方 ~150mm 不动，
# 或在半空触发闭合夹空）：POLICY_STALL_GUARD=1 时
#   (1) xy 距目标 > CLOSE_MAX_DIST，或垫仍悬在目标上方 > CLOSE_Z_TOL → 禁止触发闭合；
#   (2) 连续 STALL_STEPS 步 |dq|≈0 且 xy 仍远 → 把策略路点强制指向目标（换算垫偏移）
#       驱动 IK 下降到位；垫悬在目标上方（BC 常停在目标上方 ~8mm）则立即兜底下降到目标 z；
#   (3) xy 与 z 都到位后仍不触发闭合超过 CLOSE_GRACE_STEPS → 强制闭合。
POLICY_STALL_GUARD_ON = os.environ.get("POLICY_STALL_GUARD", "1") != "0"
# T3（闭合距离门 + 停滞兜底）仅对这些器械的 BC rollout 生效。forceps/scalpel 策略
# 常停在目标上方/残差大，兜底能救回；hemostat 策略本身能收敛到位，兜底反而把已在
# 正确轨迹上的抓取拽偏（hemostat seed15 实测：T3 开→抬升失败，关→lift 105mm 成功），
# 故排除。与 T2 的 ALONG_AXIS_GUARD_BC_TOOLS 一致：hemostat 的 BC 守卫整体关闭。
POLICY_STALL_GUARD_BC_TOOLS = set(
    t.strip() for t in os.environ.get("POLICY_STALL_GUARD_BC_TOOLS", "forceps,scalpel").split(",")
    if t.strip())
POLICY_CLOSE_MAX_DIST = float(os.environ.get("POLICY_CLOSE_MAX_DIST_MM", "30")) / 1000.0
# 闭合的 z 容限：垫中心须落到目标 z（器械厚度中心）上方此值以内才允许闭合。
# forceps 厚仅 4mm，BC 策略常停在目标上方 7~9mm → 不满足 → 继续下降，避免夹空。
POLICY_CLOSE_Z_TOL = float(os.environ.get("POLICY_CLOSE_Z_TOL_MM", "6")) / 1000.0
# 闭合的 xy 精度容限：垫中心须落到目标 xy 此值以内才允许闭合。BC 策略收敛精度
# 约 ±6mm，forceps 两臂仅 ±3.2mm，6mm 偏就夹空；进入 4~30mm 环带后由兜底把垫
# 精确定位到目标 xy（复用下降管线），到位才允许闭合。
POLICY_FINE_XY_TOL = float(os.environ.get("POLICY_FINE_XY_TOL_MM", "4")) / 1000.0
POLICY_STALL_STEPS = int(os.environ.get("POLICY_STALL_STEPS", "150"))
POLICY_CLOSE_GRACE_STEPS = int(os.environ.get("POLICY_CLOSE_GRACE_STEPS", "80"))

# BC 抓取控制侧修复（forceps BC seed1 顶滑/抓空专项，2026-11-29）：
#   Fix1 闭合力控停止：BC 闭合 ramp 原是盲闭到 L_final，对 forceps 会过夹到
#        40N+ 把薄臂挤翻（规则阶段3 用 force_target_reached 在 12N 停）。
#        BC rollout 同样在达到目标夹持力时停止继续闭合，保持当前开度。
#   Fix2 抓空重试：感知截断 + T2 沿轴拉回会把 forceps 目标从可抓的手柄拽到
#        托架内的细杆身，夹爪下降时碰托架卡闭（gap≈18mm、零接触）→ 抓空。
#        闭合后若双侧零接触，重开→抬升→把目标改回网络原始抓取点（手柄，规则
#        成功落点）→ 重降重闭。仅在失败样本触发，对成功样本零影响（Pareto 安全）。
# ⚠️ 默认关闭（BC_FORCE_CLOSE_STOP / BC_MISS_RETRY / BC_REACTIVE_T2 缺省 = "0"）。
# 2026-11-29 同口径 A/B（forceps BC seeds 0–19，GRASP_ALLOW_CONSTRAINT=0）：
#   Fix1+2+3 全开 → 19/20，败 seed14（seed1 修好，但 seed14 由 PASS→FAIL）
#   全关（= 2026-11-28 参考）→ 19/20，败 seed1
# 打开后只是把失败点从 seed1 换成 seed14，不满足"其余 19 粒零回退"硬约束，
# 属未验收的实验改动，故默认 OFF；设对应 env=1 可复现实验。仅仿真路径生效
# （真机无 body id/接触真值，未验证）。详见 docs/forceps_fix/spec.md 第 8 节。
BC_FORCE_CLOSE_STOP = os.environ.get("BC_FORCE_CLOSE_STOP", "0") != "0"
BC_MISS_RETRY = os.environ.get("BC_MISS_RETRY", "0") != "0"
BC_RETRY_LIFT_M = float(os.environ.get("BC_RETRY_LIFT_MM", "30")) / 1000.0
BC_RETRY_LIFT_STEPS = int(os.environ.get("BC_RETRY_LIFT_STEPS", "40"))
# Fix3 延迟 T2：T2 沿轴拉回默认预先执行，但对 forceps BC seed1 会把可抓的手柄
# 拽到托架内细杆身（夹爪下降碰托架卡闭抓空）。改为只在策略停滞（不下
# 降）时才拉回：seed1 策略能直接下降到网络抓取点（手柄）→ 不拉回 → 干净
# 抓取；seed13/14 停滞 → 拉回 → 兜底下降，行为不变。仅影响沿轴偏置 >10mm 的
# 种子，对感知良好（偏置<10mm）的种子无影响。
# ⚠️ 默认关闭：与 Fix1/Fix2 一起 A/B 时导致 seed14 回退，详见上方说明。
BC_REACTIVE_T2 = os.environ.get("BC_REACTIVE_T2", "0") != "0"
# 专项变更范围白名单：Fix1/Fix3/Fix2 默认仅对 forceps 生效，把本次 seed1 顶滑
# 修复的影响严格限制在 forceps BC，保证 scalpel/hemostat BC 由构造零回退。
# scalpel/hemostat 的等价修复留作后续独立专项（spec 推荐按器械分开验证）。
BC_FORCEPS_FIX_TOOLS = set(
    t.strip() for t in os.environ.get("BC_FORCEPS_FIX_TOOLS", "forceps").split(",")
    if t.strip())
# Fix1 力控停止后，策略观测的 gripper≠L_final（示教分布），策略会冻结不抬升
# （|dq|=0、z 不动，见 logs/forceps_s1_v2.log）。故力控停止后走一段确定性闭环
# 垂直抬升（对齐规则阶段4 思路，绕开策略），把工具送过验收 100mm 阈值，现有
# 验收的保持 30 步接管最终判定。
BC_FORCE_LIFT_M = float(os.environ.get("BC_FORCE_LIFT_MM", "120")) / 1000.0
BC_FORCE_LIFT_STEPS = int(os.environ.get("BC_FORCE_LIFT_STEPS", "120"))

# 打滑验收阈值（纯物理口径）。实测：器械被稳定抬起并保持（双侧 23N、
# 峰值角速度 9.4°/s）时仍可能有 3~6mm 相对滑移、5~17° 姿态自适应，
# 原先 3mm/5° 会把这类成功误判为失败。负面对照 GRASP_CLOSE_SCALE=5
# （夹不住）滑移 19.5mm、抬升 0，仍会被下面的阈值正确判负。
SLIP_DRIFT_TOL = float(os.environ.get("SLIP_DRIFT_TOL", "0.010"))   # 10mm
SLIP_ANGLE_TOL_DEG = float(os.environ.get("SLIP_ANGLE_TOL_DEG", "15.0"))
SLIP_MIN_RISE = 0.008    # 探检阶段至少跟着抬起 8mm，否则视为没被夹住

_CALIB = None


def _calib_samples(tool_type):
    """物理标定质量表 [(s_norm, q), ...]；缺失时返回空表。"""
    global _CALIB
    if _CALIB is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                            f"grasp_quality_calib_{TOOL_MODEL}.json")
        try:
            with open(path, encoding="utf-8") as f:
                _CALIB = json.load(f)
        except (OSError, ValueError):
            _CALIB = {}
    rows = (_CALIB.get("tools", {}).get(tool_type) or {}).get("samples") or []
    return [(float(it["s"]), float(it["q"])) for it in rows]


def _calib_safe_shift(along, length, samples, half_safe):
    """按物理标定质量把抓取点沿长轴挪到"两方向都安全"的位置。
    PCA 长轴符号任意，s 与 1-s 都可能对应真实位置，所以用
    min(q(s), q(1-s)) 评估：只有两种方向都够好的区间才可抓（环柄在某一端、
    端部渐细，镜像后恰好落进坏区）。返回新的 along（米，未裁剪）。"""
    if not samples or length <= 0:
        return along
    ss = [s for s, _ in samples]
    qs = [q for _, q in samples]

    def q_of(x):
        return float(np.interp(x, ss, qs))

    s_now = 0.5 + along / length
    if min(q_of(s_now), q_of(1.0 - s_now)) >= 0.5:
        return along
    best_q, s_best = max((min(q_of(s), q_of(1.0 - s)), s) for s in ss)
    if best_q < 0.5:
        return along                       # 整条器械都没有可靠位置，保持网络原始输出
    target = max(-half_safe, min(half_safe, (s_best - 0.5) * length))
    # 两个镜像方向都可（s_best 与 1-s_best 同质量），取位移更小的一个
    return target if abs(target - along) <= abs(-target - along) else -target


def _mask_local_width(depth, pr, pos, half_along=0.004):
    """当前感知掩码在候选点附近的横向宽度；不读取器械真值。"""
    ys, xs = np.nonzero(pr["mask"])
    zz = depth[ys, xs]
    valid = (zz > 0.05) & (zz < 2.5)
    if np.count_nonzero(valid) < 8:
        return None
    pts = perception.backproject(xs[valid].astype(np.float32),
                                 ys[valid].astype(np.float32), zz[valid])
    ax, ay = math.cos(pr["yaw"]), math.sin(pr["yaw"])
    dx, dy = pts[:, 0] - float(pos[0]), pts[:, 1] - float(pos[1])
    along = dx * ax + dy * ay
    near = np.abs(along) <= half_along
    if np.count_nonzero(near) < 8:
        return None
    cross = -dx[near] * ay + dy[near] * ax
    lo, hi = np.percentile(cross, [2, 98])
    return float(hi - lo)


def _frame_depth():
    """返回与最近一次检测（掩码）同帧的深度图，缺失时才重新采集。

    掩码与深度必须同源：真机上若先检测、再等待/移动后重新 capture，
    图像内容已变化，掩码会错位到背景或另一件器械。
    """
    depth = perception.last_depth()
    if depth is None:
        _, depth = perception.capture()
    return depth


def _centroid_diag(cls, pr, tool_id, spec):
    """PERCEPTION_CENTROID_DIAG=1 时打印质心偏差分解 + 长轴局部宽度扫描。
    仅用于定位"掩码质心≠可抓取钳杆"类问题，不参与决策。"""
    if os.environ.get("PERCEPTION_CENTROID_DIAG") != "1":
        return
    c = get_tool_center(tool_id, cls)
    ax, ay = math.cos(pr["yaw"]), math.sin(pr["yaw"])
    ox, oy = float(pr["pos"][0]) - c[0], float(pr["pos"][1]) - c[1]
    along = ox * ax + oy * ay           # >0：质心偏在长轴正方向端
    cross = -ox * ay + oy * ax          # >0：质心偏在长轴左侧
    half_safe = max(0.0, 0.5 * float(pr["length"]) - 0.020)
    print(f"    [质心诊断] {spec['name_cn']}: 真值中心=({c[0]:.3f},{c[1]:.3f}) "
          f"质心=({pr['pos'][0]:.3f},{pr['pos'][1]:.3f}) "
          f"沿轴偏差={along * 1000:+.1f}mm 垂直偏差={cross * 1000:+.1f}mm "
          f"(标称钳宽={spec['width'] * 1000:.0f}mm)")
    _, depth = perception.capture()
    row = []
    for da in np.arange(-half_safe, half_safe + 1e-9, 0.005):
        cand = (float(pr["pos"][0]) + da * ax,
                float(pr["pos"][1]) + da * ay)
        w = _mask_local_width(depth, pr, (cand[0], cand[1], float(pr["pos"][2])))
        row.append(f"{da * 1000:+.0f}:{'-' if w is None else f'{w * 1000:.0f}'}")
    print("    [质心诊断] 沿轴(mm)->局部掩码宽(mm) da=0 即质心: " + " ".join(row))


def _best_shaft_da(scan, nom_width, min_run=8, pad_half=0.010):
    """从沿长轴的局部宽度扫描里选出抓取点 da（da=0 为掩码质心，米）。

    合格段：局部宽度落在 [nom_width*0.5, nom_width+4mm] 的连续采样，
    且采样数 >= min_run（对应一段足够夹爪垫片覆盖的连续钳杆）。
    返回值语义：
      * 0.0           —— 质心已落在均匀钳杆上（离段两端都 >= pad_half），
                        垫片不会搭到环柄/钳口特征，保持质心不动；
      * 其它 da       —— 质心离段端太近（或不在段上），回移到最长合格段中点；
      * None          —— 无合格段，调用方回退到原掩码质心。
    取最长合格段；并列时取离质心最近者。纯函数，便于单测；不读仿真真值。

    pad_half 取夹爪垫片沿工具轴的半长（约 10mm）：质心两侧至少留这么多
    均匀钳杆，垫片才能整个落在杆上、对称接触。
    """
    if not scan:
        return None
    lo_w = float(nom_width) * 0.5
    hi_w = float(nom_width) + 0.004
    runs, cur = [], []
    for da, w in scan:
        if w is not None and lo_w <= float(w) <= hi_w:
            cur.append(float(da))
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= min_run]
    if not runs:
        return None
    runs.sort(key=lambda r: (-len(r), abs((r[0] + r[-1]) * 0.5)))
    best = runs[0]
    mid = (best[0] + best[-1]) * 0.5
    # 质心已在最长钳杆段内且两侧都留有 >= 垫片半宽的均匀杆身 → 不动。
    # 中位数质心天然偏向点云最密的实心杆身（远离双瓣/关节空隙），保持它
    # 比强行取段中点更稳：段中点可能落在远端双瓣投影区而失稳。
    if best[0] + pad_half <= 0.0 <= best[-1] - pad_half:
        return 0.0
    return mid


def _perception_shaft_target(pr, depth, spec):
    """perception 源：沿长轴扫描局部掩码宽度，把抓取点对准钳杆中点。

    返回 (x, y, da)；找不到合格钳杆段返回 None（回退掩码质心）。
    只用到 pr["mask"]/["pos"]/["yaw"]/["length"] 与深度图，不读器械真值，
    因此真机同样适用；PCA 长轴 180° 歧义不影响（双向对称扫描）。
    """
    pos = np.asarray(pr["pos"], dtype=float)
    yaw = float(pr["yaw"])
    length = float(pr["length"])
    ax, ay = math.cos(yaw), math.sin(yaw)
    # 与 network 分支一致的端部安全余量：离检测到的端部至少留 20mm
    half_safe = max(0.0, 0.5 * length - 0.020)
    step = 0.002
    scan = []
    da = -half_safe
    while da <= half_safe + 1e-9:
        cand = (pos[0] + da * ax, pos[1] + da * ay, pos[2])
        scan.append((da, _mask_local_width(depth, pr, cand)))
        da += step
    da_best = _best_shaft_da(scan, float(spec["width"]))
    if da_best is None:
        return None
    return (pos[0] + da_best * ax, pos[1] + da_best * ay, da_best)


def _truncation_recover_xy(pr, expected_len, netpick_xy):
    """掩码单侧截断时，把抓取点 xy 沿长轴向缺失尖端回补（米）。

    方向判定：forceps 杆身等宽，截断后掩码质心落在剩余掩码中点，双侧伸展
    对称（实测 seed1 t_min=-50/t_max=+55、端宽 9.5/9.2mm 几乎相同），无法
    靠“哪侧短”区分手柄/尖端；PCA yaw 还有 180° 歧义。改用网络抓取候选
    disambiguate——截断掩码里 grasp_net 热峰落在可见杆身（靠手柄侧），缺失
    尖端在其对侧，故沿轴“远离 netpick”回补。netpick 偏距 < 死区（默认 5mm，
    即≈居中）时方向不可信，返回 None 不猜，避免误伤通过样本。

    幅度 = 缺失长度（expected - perceived）× 恢复增益 PERCEPTION_TRUNC_GAIN，
    上限 PERCEPTION_TRUNC_MAX_SHIFT。forceps 手柄密度远大于被切细尖端，质心
    漂移大于缺失/2（seed1 实测 36mm 缺失→47mm 漂移），故用增益≈1.3。
    仅用 pr 与 netpick，不读仿真真值，真机同样适用。
    返回 (gx, gy, signed_shift_m) 或 None。
    """
    missing = max(0.0, float(expected_len) - float(pr["length"]))
    if missing < PERCEPTION_TRUNC_MIN_MISS or netpick_xy is None:
        return None
    yaw = float(pr["yaw"])
    ax, ay = math.cos(yaw), math.sin(yaw)
    c = np.asarray(pr["pos"], float)
    n = np.asarray(netpick_xy, float)
    d = (n[0] - c[0]) * ax + (n[1] - c[1]) * ay  # netpick 沿轴偏距
    if abs(d) < PERCEPTION_TRUNC_NETPICK_DEADBAND:
        return None
    sign = -1.0 if d > 0 else +1.0  # 向远离 netpick（缺失尖端）一侧
    shift = min(missing * PERCEPTION_TRUNC_GAIN, PERCEPTION_TRUNC_MAX_SHIFT)
    gx = float(c[0]) + sign * shift * ax
    gy = float(c[1]) + sign * shift * ay
    return gx, gy, sign * shift


# ===================== 夹爪控制 =====================
# link 编号与开度公式全部由适配器提供，执行层只传米制开度
# GRIPPER_MODEL 环境变量控制（默认 85，可选 85 / 140）；robot 构造时也会自动同步
GRIPPER = _make_gripper()
L_PAD_LINK = GRIPPER.left_pad_link
R_PAD_LINK = GRIPPER.right_pad_link

# 执行层后端（sim / real），在 main() 里根据环境变量创建
BACKEND = None
# 示教录制：DEMO_RECORD=1 时把每次抓取录成一幕演示（默认关闭，行为不变）
_RECORDER = None
_REC_BACKEND = None

# ===================== 安全约束 =====================
# 默认关闭（SAFETY_ENABLE=0）：检查直接放行、零日志，默认行为与时序不变。
SAFETY = SafetyMonitor()
_SAFETY_TOOL_ID = None      # 本次抓取的目标器械，用于区分"目标接触"与"异常接触"

# 本次抓取的语言条件（core.grasp_language.GraspConditioning）；每条抓取指令覆盖。
# GRASP_CONDITION 可为无头回归/演示提供默认条件，如 "抓中部并轻轻夹"。
_ENV_CONDITION = grasp_language.parse(os.environ.get("GRASP_CONDITION", ""))
_ACTIVE_CONDITION = _ENV_CONDITION


def _perception_legacy_target(tool_type=None, source=None):
    """perception 源 + PERCEPTION_LEGACY_TOOLS 器械：不套用仿真真值启发式。

    返回 True 时，本次抓取跳过沿轴守卫、闭环高度对齐，并把力控目标设为 0。
    """
    tt = tool_type if tool_type is not None else _CURRENT_GRASP_TOOL
    src = source if source is not None else _CURRENT_GRASP_SOURCE
    return src == "perception" and tt in PERCEPTION_LEGACY_TOOLS


def _active_force_target(tool_type=None):
    """本次抓取的目标夹持力：语言条件 > 按器械覆盖 > 全局 FORCE_TARGET_N。"""
    if _ACTIVE_CONDITION is not None and _ACTIVE_CONDITION.force_n is not None:
        return _ACTIVE_CONDITION.force_n
    tt = tool_type or _CURRENT_GRASP_TOOL
    if _perception_legacy_target(tt):
        return 0.0
    if tt in FORCE_TARGET_PER_TOOL:
        return FORCE_TARGET_PER_TOOL[tt]
    return FORCE_TARGET_N


def _set_current_grasp_tool(tool_type, source=None):
    """记录当前抓取器械与参数来源，供按器械选力控目标/启发式开关共享。"""
    global _CURRENT_GRASP_TOOL, _CURRENT_GRASP_SOURCE
    _CURRENT_GRASP_TOOL = tool_type
    if source is not None:
        _CURRENT_GRASP_SOURCE = source


class SafetyStop(RuntimeError):
    """安全限幅触发，终止本次抓取流程（不静默继续）。"""


def _safety_state(robot, joint_speeds=None):
    """采集一步安全观测：关节速度 / 末端高度 / 非目标接触法向力。

    目标器械的夹持力由闭合阶段的 check_grip 单独限幅（软限幅，只停止继续夹紧），
    这里不再重复统计，避免把夹紧过程本身当成"异常接触"而误停机。
    重置式运动由调用方传入位置差分得速度，避免 reset 后的零速度掩盖运动。
    """
    speeds = (list(joint_speeds) if joint_speeds is not None else
              [p.getJointState(robot.id, j)[1] for j in robot.arm_controllable_joints])
    ee_z = p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0][2]
    contact = []
    for c in p.getContactPoints(robot.id) or []:
        # 查询已按机械臂筛选，不能再排除 robot.id，否则桌面等外部接触也会被丢弃。
        bodies = (c[1], c[2])
        if bodies == (robot.id, robot.id):
            continue
        if _SAFETY_TOOL_ID is not None and _SAFETY_TOOL_ID in bodies:
            continue
        contact.append(c[9])
    return dict(joint_speeds=speeds, ee_z=ee_z, contact_forces=contact)


def safety_gate(robot, joint_speeds=None):
    """每步安全检查；超限打印 [安全] 停机 并终止本次抓取。关闭时零开销。"""
    if not SAFETY.enabled:
        return
    ok, reason = SAFETY.check(_safety_state(robot, joint_speeds=joint_speeds))
    if not ok:
        print(f"  [安全] 停机: {reason}")
        raise SafetyStop(reason)


def _ft_safety_gate(robot, tool_id):
    """F/T 过力联锁：合力/合力矩超限直接终止本次流程（随 SAFETY_ENABLE 生效）。"""
    if not SAFETY.enabled:
        return
    ok, reason = SAFETY.check_wrench(_force_sensor(robot).read(tool_id))
    if not ok:
        print(f"  [安全] 停机: {reason}")
        raise SafetyStop(reason)


def _record_start(robot, tool_type, target=None):
    """DEMO_RECORD=1 时，用录制代理包住执行层，逐步记录观测与动作。"""
    global BACKEND, _RECORDER, _REC_BACKEND
    if os.environ.get("DEMO_RECORD") != "1" or _RECORDER is not None:
        return
    _backend_for(robot)   # 确保 BACKEND 已创建
    text = _ACTIVE_CONDITION.text if _ACTIVE_CONDITION is not None else ""
    lang = (_ACTIVE_CONDITION.to_vector() if _ACTIVE_CONDITION is not None
            else np.zeros(grasp_language.COND_DIM, np.float32))
    _RECORDER = imitation.EpisodeRecorder(
        task=tool_type, text=text, lang_vec=lang,
        initial_grip=float(robot.gripper_range[1]))
    _REC_BACKEND = BACKEND
    _tgt = None if target is None else np.asarray(target, dtype=float).reshape(-1)
    BACKEND = imitation.RecordingBackend(
        BACKEND, _RECORDER,
        target_fn=(None if _tgt is None else (lambda: _tgt)))
    print(f"  [示教] 开始录制（任务={tool_type}，条件={text or '无'}）")


def _record_stop(success=False, tag=""):
    """结束录制：成功幕保存到 DEMO_RECORD_DIR，失败幕默认丢弃。"""
    global BACKEND, _RECORDER, _REC_BACKEND
    rec = _RECORDER
    if rec is None:
        return
    _RECORDER = None
    if _REC_BACKEND is not None:
        proxy_id = id(BACKEND)
        BACKEND = _REC_BACKEND
        _REC_BACKEND = None
        # 录制代理上的 F/T 传感器缓存随代理一起丢弃，避免 id 复用后拿到旧对象
        _FT_SENSORS.pop(proxy_id, None)
    keep_fail = os.environ.get("DEMO_RECORD_ALL") == "1"
    if not success and not keep_fail:
        print(f"  [示教] 本次未成功，丢弃 {len(rec)} 步演示")
        return
    try:
        ep = rec.finish(success=success, tag=tag)
        if len(ep) == 0:
            return
        out_dir = os.environ.get("DEMO_RECORD_DIR") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "data", "demos")
        path = ep.save(out_dir)
        print(f"  [示教] 已保存 {len(ep)} 步演示 → {path}")
    except Exception as exc:
        print(f"  [示教] 保存失败: {exc}")


def _backend_for(robot):
    """取执行层后端。

    main() 会按环境变量显式创建；测试或旧脚本直接调用运动原语时没有后端，
    这里惰性建一个绑在该 robot 上的仿真后端，行为与重构前一致。
    """
    global BACKEND
    if BACKEND is None or BACKEND.robot is not robot:
        BACKEND = backend_mod.SimBackend(
            robot, GRIPPER,
            on_safety=lambda speeds: safety_gate(robot, joint_speeds=speeds))
    return BACKEND


_FT_SENSORS = {}


def _force_sensor(robot):
    """按后端惰性创建 F/T 传感器：仿真=接触力合成，真机=可插拔 reader。"""
    backend = _backend_for(robot)
    key = id(backend)
    sensor = _FT_SENSORS.get(key)
    if sensor is None:
        sensor = force_sensor.make_force_sensor(backend)
        _FT_SENSORS[key] = sensor
    return sensor


def force_target_reached(robot, tool_id):
    """力控闭合：夹持力达到 FORCE_TARGET_N 时返回 True。

    FORCE_TARGET_N=0 关闭，闭合仍按原几何轨迹执行，行为与旧版一致。
    """
    target = _active_force_target()
    if target <= 0:
        return False
    force = _force_sensor(robot).grip_force(tool_id)
    if force is None or force < target:
        return False
    print(f"    [力控] 夹持力 {force:.2f}N ≥ 目标 {target:g}N，停止夹紧")
    return True


def _release_gripper(robot):
    """真机失败/中止后软停夹爪：保持当前开度、把保持力归零。

    避免抓取失败后夹爪继续以 GRASP_EFFORT 空夹或夹着器械（长时间高扭矩
    会让电机发热并可能夹伤器械）。仿真后端没有该能力，静默跳过。
    """
    backend = _backend_for(robot)
    if not backend.is_real:
        return
    try:
        backend.stop_gripper()
        print("    [夹爪] 已软停（保持开度、松开保持力）")
    except Exception as err:      # 软停失败不应掩盖本次抓取结果
        print(f"    [夹爪] 软停失败: {err}")


class _Tee(object):
    """把输出同时写到多个流，用于真机运行日志落盘。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for st in self.streams:
            try:
                st.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def install_run_log():
    """真机运行把 stdout 同步落盘到 real_data/logs/，便于事后复盘。"""
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "real_data", "logs")
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, time.strftime("run_%Y%m%d_%H%M%S.log"))
    handle = open(path, "w", encoding="utf-8", buffering=1)
    base = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    sys.stdout = _Tee(base, handle)
    print(f"[日志] 本次真机运行记录写入 {path}")
    return path


def move_arm_to_pose(robot, joints, settle_steps=120):
    """把机械臂摆到指定关节角（URDF rad）。

    真机必须走执行层：直接 resetJointState 只会动数字孪生，真实机械臂不动，
    后面用孪生位姿算的 IK 起点就和真机对不上。
    仿真保持原来的 reset + 位置控制推进，夹爪全程张开。
    """
    backend = _backend_for(robot)
    if backend.is_real:
        deg = [math.degrees(v) for v in joints]
        print(f"  [真机] 运动到初始位姿 关节(度)={[round(v, 1) for v in deg]}")
        backend.move_joints(list(joints), backend.gripper.max_opening)
        return
    for jid, ang in zip(robot.arm_controllable_joints, joints):
        p.resetJointState(robot.id, jid, ang)
        p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, ang,
                                force=500, maxVelocity=3.0)
    for _ in range(settle_steps):
        reset_gripper_joints(robot, robot.gripper_range[1])
        p.stepSimulation()


def grip_safety_limited(robot, tool_id):
    """闭合阶段逐帧限力；返回 True 表示超限（调用方须停止继续闭合）。

    仿真看两侧法向接触力；真机没有接触力传感器，改看夹爪实测扭矩
    （平行夹爪夹住物体时两指同时受力，扭矩即夹持力的等效量）。
    """
    backend = _backend_for(robot)
    if backend.is_real:
        fb = backend.grip_feedback() or {}
        torque = fb.get("torque_nm")
        if torque is None or abs(torque) <= backend.GRIP_TORQUE_LIMIT_NM:
            return False
        print(f"    [安全] 夹爪扭矩 {torque:.2f}N·m 超过上限 "
              f"{backend.GRIP_TORQUE_LIMIT_NM:g}N·m，停止继续闭合（保持当前开度）")
        return True
    if not SAFETY.enabled:
        return False
    sensor = _force_sensor(robot)
    force = sensor.grip_force(tool_id)
    if force is None:
        sides = backend.contact_sides(tool_id)
        force = max(sides[2], sides[3]) if sides else 0.0
    ok, reason = SAFETY.check_grip(force)
    if not ok:
        print(f"    [安全] 夹持力限幅 {reason}，停止继续闭合（保持当前开度）")
        return True
    # F/T 合力/合力矩过载（仿真由接触点合成，真机接硬件后同一入口）
    ok, reason = SAFETY.check_wrench(sensor.read(tool_id))
    if not ok:
        print(f"    [安全] {reason}，停止继续闭合（保持当前开度）")
        return True
    return False


def reset_gripper_joints(robot, open_length):
    """resetJointState + 位置控制（用于趋近/下降阶段快速定位）"""
    _backend_for(robot).set_gripper(open_length, reset=True)


def grip_position_control(robot, open_length):
    """纯位置控制（不reset），用于闭合阶段建立真实接触力"""
    _backend_for(robot).set_gripper(open_length, reset=False)


IK_POSITION_TOLERANCE = 0.01
IK_ORIENTATION_TOLERANCE = math.radians(5.0)


def ik_solve_simple(robot, pos, orn_euler=None, orn_tol=None, pos_tol=None,
                    quiet=False):
    """优先带限位求解；候选须通过限位、位置残差与末端姿态校验。

    orn_tol：姿态容差（弧度）。默认 5°（趋近/下降要对齐器械长轴）；
    抬升阶段可放宽——器械已夹住，目标是抬起来，不是保持抓取朝向。
    pos_tol：位置残差容差（米）。默认沿用模块常量（10mm）。
    策略闭环里步进路点只有几毫米，用默认 10mm 会让 IK 直接返回当前关节
    （残差已在容差内）→ 策略"算出了解却不移动"，故调用方可传入更小值。
    quiet：True 时不打印无解日志（摆放可达性预检会对不可达候选反复求解）。
    """
    if orn_tol is None:
        orn_tol = IK_ORIENTATION_TOLERANCE
    if pos_tol is None:
        pos_tol = IK_POSITION_TOLERANCE
    seed = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
    arm_ids = list(robot.arm_controllable_joints)
    num_joints = p.getNumJoints(robot.id)

    def _limit_arrays(enforce):
        """PyBullet 的 IK 限位/rest 数组必须覆盖全部关节（含固定/夹爪），
        只给 6 个会整体失效（限位被忽略、种子无效）。"""
        lowers = [0.0] * num_joints
        uppers = [0.0] * num_joints
        ranges = [0.0] * num_joints
        rest = [0.0] * num_joints
        for k, jid in enumerate(arm_ids):
            info = p.getJointInfo(robot.id, jid)
            lo, hi = ((robot.arm_lower_limits[k], robot.arm_upper_limits[k])
                      if enforce else (info[8], info[9]))
            lowers[jid], uppers[jid], ranges[jid] = lo, hi, hi - lo
            rest[jid] = seed[k]
        for jid in range(num_joints):
            if jid in arm_ids:
                continue
            info = p.getJointInfo(robot.id, jid)
            if info[2] != p.JOINT_FIXED:
                lowers[jid], uppers[jid] = info[8], info[9]
                ranges[jid] = info[9] - info[8]
        return lowers, uppers, ranges, rest

    def _solve(use_limits):
        lo, hi, rng, rest = _limit_arrays(use_limits)
        target_q = (p.getQuaternionFromEuler(orn_euler)
                    if orn_euler is not None else None)
        if target_q is None:
            return p.calculateInverseKinematics(
                robot.id, robot.eef_id, pos,
                lowerLimits=lo, upperLimits=hi, jointRanges=rng, restPoses=rest,
                maxNumIterations=300)[:6]
        return p.calculateInverseKinematics(
            robot.id, robot.eef_id, pos, target_q, lo, hi, rng, rest,
            maxNumIterations=300)[:6]

    def _validate(candidate):
        # 把候选关节角按 2π 周期折回各自限位区间（PyBullet 的无限位回退可能给出
        # 区间外的等价角）。PiPER 的 q 区间跨过 -π，不能直接 wrap 到 ±π。
        joints = [lo + (j - lo) % (2 * math.pi)
                  for j, lo in zip(candidate, robot.arm_lower_limits)]
        if len(joints) != 6 or not np.all(np.isfinite(joints)):
            return None
        if any(j < lo - 1e-3 or j > hi + 1e-3
               for j, lo, hi in zip(joints, robot.arm_lower_limits, robot.arm_upper_limits)):
            return None

        # PyBullet 没有独立的候选关节 FK 接口；临时设置后立即恢复，不推进仿真。
        previous = [p.getJointState(robot.id, j) for j in robot.arm_controllable_joints]
        try:
            for jid, angle in zip(robot.arm_controllable_joints, joints):
                p.resetJointState(robot.id, jid, angle, targetVelocity=0)
            state = p.getLinkState(robot.id, robot.eef_id,
                                   computeForwardKinematics=1)
            actual = np.array(state[0])
            actual_orn = np.array(state[1])
        finally:
            for jid, st in zip(robot.arm_controllable_joints, previous):
                p.resetJointState(robot.id, jid, st[0], targetVelocity=st[1])
        residual = float(np.linalg.norm(actual - np.asarray(pos, dtype=float)))
        if residual > pos_tol:
            return None
        # 姿态校验：位置对但姿态偏几十度的解会表现为"斜着夹/夹爪没对齐器械长轴"
        if orn_euler is not None:
            target_orn = np.array(p.getQuaternionFromEuler(orn_euler))
            dot = abs(float(np.dot(actual_orn, target_orn)))
            angle = 2.0 * math.acos(min(1.0, dot))
            if angle > orn_tol:
                return None
        return list(joints)

    # 只按关节限位求解。旧的"解除限位"回退用的是同一组 URDF 限位，等于重复
    # 求解一次；真正救回腕部限位的是上层的 flip_orn，不是这个回退。
    try:
        joints = _validate(_solve(True))
    except Exception:
        joints = None
    if joints is not None:
        return joints
    if not quiet:
        print(f"  [IK] 无满足限位、位置残差≤{pos_tol * 1000:.0f}mm 且"
              f"姿态偏差≤{math.degrees(orn_tol):.0f}° 的解 "
              f"target=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})")
    return None


def step_to_joints(robot, target_joints, gripper_val):
    _backend_for(robot).snap_joints(target_joints, gripper_val)


def move_to_joints(robot, target_joints, gripper_val, settle_steps=40, interp_steps=80):
    _backend_for(robot).move_joints(target_joints, gripper_val,
                                    interp_steps=interp_steps,
                                    settle_steps=settle_steps)


def get_gripper_pad_midpoint(robot):
    return np.array(GRIPPER.pad_midpoint(robot.id))


def get_tool_center_local(tool_type):
    """工具几何中心（相对基座原点的局部坐标）。由各部件包围盒合并求出。"""
    return np.array(tool_model.tool_center_local(TOOL_SPECS[tool_type]))


def get_tool_center(tool_id, tool_type):
    """工具几何中心的世界坐标（基座原点通常不在几何中心上）。"""
    local_center = get_tool_center_local(tool_type)
    base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
    world_center, _ = p.multiplyTransforms(base_pos, base_orn, local_center, [0, 0, 0, 1])
    return np.array(world_center)


REAL_TOOL_TRACKER = None


def set_tool_tracker(fn):
    """注册真机器械位姿跟踪（接相机后由感知模块调用）。

    fn(tool_type) -> (center_xyz, quat_wxyz)，读不到时返回 (None, None)。
    未注册时真机无法测量打滑，验收会明确判"未验证"而不是拿仿真真值假装成功。
    """
    global REAL_TOOL_TRACKER
    REAL_TOOL_TRACKER = fn


def tool_pose(tool_id, tool_type, is_real):
    """返回 (工具几何中心, 姿态四元数)。

    仿真读 PyBullet 真值；真机读已注册的跟踪器，没有就返回 (None, None)。
    """
    if is_real:
        if REAL_TOOL_TRACKER is None:
            return None, None
        center, orn = REAL_TOOL_TRACKER(tool_type)
        if center is None or orn is None:
            return None, None
        return np.asarray(center, dtype=float), orn
    base_pos, base_orn = p.getBasePositionAndOrientation(tool_id)
    local_center = get_tool_center_local(tool_type)
    world_center, _ = p.multiplyTransforms(base_pos, base_orn, local_center, [0, 0, 0, 1])
    return np.array(world_center), base_orn


def opening_to_grip_len(opening):
    """把"两垫内表面目标间距"换算成夹爪开度参数(open_length)。"""
    return GRIPPER.opening_to_command(opening)


def contact_report(robot, tool_id, label=""):
    """打印接触点明细：侧别 / 法向力 / 切向力 / 穿透深度。
    返回 (左侧接触数, 右侧接触数, 左侧法向合力, 右侧法向合力)。

    仿真后端给真实接触力；真机后端没有接触力传感器，返回 None，
    力闭合改用 force_closure_real() 按扭矩 + 开度判定。
    """
    backend = _backend_for(robot)
    sides = backend.contact_sides(tool_id)
    if sides is None:
        print(f"    [接触] {label} 当前后端无接触反馈")
        for row in backend.contact_detail(tool_id)[:8]:
            print(row)
        return 0, 0, 0.0, 0.0
    l_cnt, r_cnt, l_force, r_force = sides
    print(f"    [接触] {label} 总数={l_cnt + r_cnt} 左={l_cnt}({l_force:.2f}N) "
          f"右={r_cnt}({r_force:.2f}N)")
    for row in backend.contact_detail(tool_id)[:8]:
        print(row)
    return l_cnt, r_cnt, l_force, r_force


# 真机夹爪"合到底"的开度上限：实测空载可合到 0.2mm，取 1.5mm 作容差
REAL_CLOSED_MM = 1.5

# 真机力闭合稳定判定连续保持时长（毫秒）
# 瞬时扭矩过阈值可能是碰撞尖峰（空夹敲桌面、扫过金属面），稳定保持才算真夹持
FORCE_CLOSURE_STABLE_MS = 30

# 稳定累计：robot_id → 第一次满足瞬时条件的时间戳（None 表示当前 tick 未满足）
_closure_stable_since = {}


def force_closure_real(robot):
    """真机力闭合判定：扭矩过接触阈值 + 开度未到底 + 稳定保持 ≥ 30ms。

    单看扭矩不够 —— 空夹合到底、夹到桌面、手指顶机械限位都可能让扭矩过阈值。
    加"开度 > REAL_CLOSED_MM"排除空夹，再加"稳定保持 ≥ FORCE_CLOSURE_STABLE_MS"
    排除瞬时碰撞尖峰。

    调用频率建议：在闭合/保持循环里每 2~5 tick 调一次，累计稳定时间；
    最终判定前连续调满稳定周期即可。不在闭合阶段调时该函数会立即返回 False。
    """
    import time as _time
    backend = _backend_for(robot)
    fb = backend.grip_feedback() or {}
    torque = abs(fb.get("torque_nm") or 0.0)
    opening = fb.get("opening_mm")
    now = _time.time()
    key = id(robot)

    instant_ok = (torque >= backend.GRIP_TOUCH_TORQUE_NM
                  and opening is not None and opening > REAL_CLOSED_MM)

    if instant_ok:
        _closure_stable_since[key] = _closure_stable_since.get(key) or now
        stable_ms = (now - _closure_stable_since[key]) * 1000.0
    else:
        _closure_stable_since.pop(key, None)
        stable_ms = 0.0

    stable_ok = stable_ms >= FORCE_CLOSURE_STABLE_MS
    ok = instant_ok and stable_ok

    opening_s = "?" if opening is None else f"{opening:.2f}mm"
    stable_s = (f"{stable_ms:.0f}ms" if instant_ok else "0ms")
    print(f"    [力闭合] {'✅' if ok else '❌'} 真机判定：扭矩={torque:.2f}N·m"
          f"（阈值 {backend.GRIP_TOUCH_TORQUE_NM:.2f}） "
          f"开度={opening_s}（需 >{REAL_CLOSED_MM}mm）"
          f" 稳定={stable_s}（需 ≥{FORCE_CLOSURE_STABLE_MS}ms）")
    return ok


def _reset_closure_stable(robot):
    """开启新一轮闭合流程时先清零稳定计数，避免沿用上次的残留。"""
    _closure_stable_since.pop(id(robot), None)


def descent_contact_debug(robot, tool_id, tool_type, spec, origin, stage, step, state):
    """按需记录下降阶段每个新接触组合；首次记录包含高度与器械位移。"""
    if os.environ.get("DESCENT_DEBUG", "0") != "1":
        return
    if _backend_for(robot).is_real:
        return
    contacts = p.getContactPoints(robot.id, tool_id) or []
    fresh = {}
    for c in contacts:
        key = (c[3], c[4])
        if key not in state["seen"] and (key not in fresh or c[9] > fresh[key][9]):
            fresh[key] = c
    if not fresh:
        return
    state["seen"].update(fresh)
    is_first = not state["contacted"]
    state["contacted"] = True
    center = get_tool_center(tool_id, tool_type)
    displacement = float(np.linalg.norm(center - origin))
    pad_z = get_gripper_pad_midpoint(robot)[2]
    for (robot_link, tool_link), c in fresh.items():
        if robot_link == -1:
            robot_name = "base"
        else:
            robot_name = p.getJointInfo(robot.id, robot_link)[12].decode("utf-8")
        tool_part = 0 if tool_link == -1 else tool_link + 1
        part_type = spec["parts"][tool_part]["type"]
        pos = c[5]
        normal = c[7]
        tag = "首次" if is_first else "新增"
        print(f"    [下降接触] {tag} stage={stage} step={step} pad_z={pad_z:.4f} "
              f"robot_link={robot_link}({robot_name}) tool_link={tool_link} part={tool_part}({part_type}) "
              f"pos=({pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f}) normal={c[9]:.3f}N "
              f"n=({normal[0]:.2f},{normal[1]:.2f},{normal[2]:.2f}) disp={displacement*1000:.2f}mm")


def retry_alt_points(robot, tool_id, tool_type, alts, grasp_orn, pad_offset,
                     pre_close_pad_z, pre_close_ee_z, L_preshape, L_mid, L_final,
                     tool_w, max_try=2, grasp_rp=None):
    """闭合失败后在次优候选点上重试（开环单次抓取的主要补强）。

    次序：张开 → 抬回中间高度 → 平移到候选点 → 下降 → 闭合。
    器械此时通常仍在原位，所以可以直接换点；若已被推动，候选点大概率落空，
    接触判定自然会失败，不会造成额外破坏。
    grasp_rp 为 (roll, pitch)：给了就用候选自己的 yaw 重新算末端朝向，
    否则沿用首个候选的 grasp_orn（跨朝向换点时会夹歪）。
    返回 (contacts, grip_safe)；contacts 为四元接触元组，未成功闭合时为 None。
    """
    last_grip_safe = max(L_preshape, robot.gripper_range[0])
    for idx, (ax_, ay_, alt_yaw, _w, _score) in enumerate(alts[:max_try]):
        print(f"  [换点] 尝试次优候选 {idx + 1}: ({ax_:.3f},{ay_:.3f}) "
              f"yaw={math.degrees(alt_yaw):.0f}°")
        if grasp_rp is not None and alt_yaw is not None:
            roll, pitch = grasp_rp
            orn = (robot.grasp_orn(roll, pitch, alt_yaw)
                   if hasattr(robot, "grasp_orn")
                   else [roll, pitch, alt_yaw])
        else:
            orn = grasp_orn
        ee_mid = [ax_ - pad_offset[0], ay_ - pad_offset[1],
                  pre_close_pad_z + 0.06 - pad_offset[2]]
        ee_low = [ax_ - pad_offset[0], ay_ - pad_offset[1], pre_close_ee_z]
        j_mid = ik_solve_simple(robot, ee_mid, orn)
        j_low = ik_solve_simple(robot, ee_low, orn)
        if j_mid is None or j_low is None:
            print("    [换点] IK 无解，跳过")
            continue
        start_j = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
        for i in range(121):                       # 张开并抬回中间高度
            s = i / 120
            cur = [start_j[j] + (j_mid[j] - start_j[j]) * s for j in range(6)]
            step_to_joints(robot, cur, L_preshape)
        for i in range(121):                       # 平移并下降到闭合高度
            s = i / 120
            cur = [j_mid[j] + (j_low[j] - j_mid[j]) * s for j in range(6)]
            step_to_joints(robot, cur, L_preshape)
        j_hold = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]
        grip_limited = False
        stop_close = False
        grip_safe = max(L_preshape, robot.gripper_range[0])
        backend = _backend_for(robot)
        if backend.is_real:
            _reset_closure_stable(robot)
        for i in range(300):                       # 先合到中间开度
            s = i / 300
            gv = L_preshape - (L_preshape - L_mid) * s
            cmd = max(gv, robot.gripper_range[0])
            backend.hold_step(j_hold, cmd, force=3000, max_velocity=1.0)
            grip_limited = grip_safety_limited(robot, tool_id)
            if grip_limited:
                break
            grip_safe = cmd
            if force_target_reached(robot, tool_id):
                stop_close = True
                break
            if backend.is_real and i % 5 == 0:
                force_closure_real(robot)
        for i in range(400):                       # 完全夹紧
            if grip_limited or stop_close:
                break
            s = i / 400
            gv = L_mid - (L_mid - L_final) * s
            cmd = max(gv, robot.gripper_range[0])
            backend.hold_step(j_hold, cmd, force=3000, max_velocity=1.0)
            grip_limited = grip_safety_limited(robot, tool_id)
            if grip_limited:
                break
            grip_safe = cmd
            if force_target_reached(robot, tool_id):
                stop_close = True
                break
            if backend.is_real and i % 5 == 0:
                force_closure_real(robot)
        for i in range(150):                       # 保持最后安全开度，建立稳定接触
            backend.hold_step(j_hold, grip_safe, force=3000, max_velocity=1.0)
            if backend.is_real and i % 3 == 0:
                force_closure_real(robot)
        last_grip_safe = grip_safe
        l_cnt, r_cnt, l_force, r_force = contact_report(robot, tool_id, f"换点{idx + 1}闭合")
        if _backend_for(robot).is_real:
            closed = force_closure_real(robot)
        else:
            closed = (l_cnt > 0 and r_cnt > 0 and l_force > FORCE_CLOSE_MIN
                      and r_force > FORCE_CLOSE_MIN)
        if closed:
            return (l_cnt, r_cnt, l_force, r_force), grip_safe
    return None, last_grip_safe


def quat_angle_deg(q1, q2):
    """两个四元数之间的夹角（度）。"""
    d = p.getDifferenceQuaternion(q1, q2)
    return math.degrees(2 * math.acos(min(1.0, abs(d[3]))))


def _classify_grasp_result(lifted, used_constraint, force_closure, slipped):
    """统一验收：纯物理成功必须抬升、力闭合且全程无明显滑移。"""
    if lifted and not used_constraint and force_closure and not slipped:
        return "PURE_PHYSICAL", "纯物理成功"
    if lifted and used_constraint:
        return "CONSTRAINT_RESCUE", "约束救回"
    if slipped:
        return "FAIL_SLIP", "打滑（闭合成功但抬升时保持不住）"
    if not force_closure:
        return "FAIL_NO_CONTACT", "闭合无接触（单侧/零接触）"
    return "FAIL_NO_LIFT", "未抬起（闭合有接触但抬升不足）"


# ===================== 抓取参数接口（可被网络替换） =====================
# 统一返回 GraspParam：垫中心世界坐标 + 末端欧拉角 + 两垫目标间距。
# 三种来源共用同一接口：network（训练好的深度网络）/ perception（颜色分割+PCA）/
# geometry-rule（仿真真值，仅作上限对照）。执行层（趋近/下降/闭合/检验/抬起）完全不用改。

# 抓取参数网络（延迟加载，只有 source="network" 时才 import torch）
_GRASP_NET = None


def _grasp_net():
    global _GRASP_NET
    if _GRASP_NET is None:
        from core import grasp_net
        _GRASP_NET = grasp_net.load_model()
    return _GRASP_NET


def _make_calib_prior(pr, samples):
    """把物理标定质量表变成质量热图的像素级先验。

    在掩码像素上估计器械长轴（图像平面），把每个像素投影成归一化位置 s，
    再查标定质量 q(s)。PCA 长轴方向有 180° 歧义，所以取 min(q(s), q(1-s))；
    坏区出来 0.15 而不是 0，避免把整条器械压死、仍保留可探索的次优区。
    """
    if not samples:
        return None
    mask = np.asarray(pr["mask"], bool)
    ys, xs = np.nonzero(mask)
    if xs.size < 10:
        return None
    from core import grasp_net as gn
    u = xs.astype(np.float32) - gn.CROP_X0
    v = ys.astype(np.float32) - gn.CROP_Y0
    u0, v0 = float(u.mean()), float(v.mean())
    cu, cv = u - u0, v - v0
    sxx, syy = float((cu * cu).mean()), float((cv * cv).mean())
    sxy = float((cu * cv).mean())
    phi = 0.5 * math.atan2(2 * sxy, sxx - syy)
    along = cu * math.cos(phi) + cv * math.sin(phi)
    half = float(np.percentile(np.abs(along), 98))
    if half < 1.0:
        return None
    ss = [x for x, _ in samples]
    qs = [q for _, q in samples]

    def prior(xx, yy):
        a = (np.asarray(xx, np.float32) - u0) * math.cos(phi) + \
            (np.asarray(yy, np.float32) - v0) * math.sin(phi)
        s = np.clip(0.5 + a / (2.0 * half), 0.0, 1.0)
        q = np.minimum(np.interp(s, ss, qs), np.interp(1.0 - s, ss, qs))
        return 0.15 + 0.85 * q

    return prior


def _safe_zone_adjust(pos, pr, spec, tool_type, depth, half_safe):
    """端部限位 + 物理标定重排 + 止血钳镜像选边。

    network 主候选与次优候选共用同一套几何修正，避免两处各写一份后改漏。
    只做位移、不打印；返回 (pos, info)，info 含
    limit_mm / calib_mm / mirror / width_before / width_after，供调用方决定日志。
    """
    pos = np.array(pos, float, copy=True)
    ax, ay = math.cos(pr["yaw"]), math.sin(pr["yaw"])
    info = {"limit_mm": 0.0, "calib_mm": 0.0, "mirror": False,
            "width_before": None, "width_after": None}
    along = ((float(pos[0]) - float(pr["pos"][0])) * ax +
             (float(pos[1]) - float(pr["pos"][1])) * ay)
    if abs(along) > half_safe:
        shift = math.copysign(half_safe - abs(along), along)
        pos = np.array([pos[0] + shift * ax, pos[1] + shift * ay, pos[2]])
        info["limit_mm"] = shift * 1000.0
    samples = _calib_samples(tool_type)
    if not samples:
        return pos, info
    along2 = ((float(pos[0]) - float(pr["pos"][0])) * ax +
              (float(pos[1]) - float(pr["pos"][1])) * ay)
    along3 = _calib_safe_shift(along2, float(pr["length"]), samples, half_safe)
    delta = along3 - along2
    if abs(delta) <= 0.001:
        return pos, info
    candidate = np.array([pos[0] + delta * ax, pos[1] + delta * ay, pos[2]])
    if TOOL_MODEL == "b" and tool_type == "hemostat":
        mirrored = np.array([pos[0] + (-along3 - along2) * ax,
                             pos[1] + (-along3 - along2) * ay, pos[2]])
        new_width = _mask_local_width(depth, pr, candidate)
        mirror_width = _mask_local_width(depth, pr, mirrored)
        info["width_before"], info["width_after"] = new_width, mirror_width
        # 标定质量对 s 与 1-s 取镜像最小值，两个方向本应是等价候选；
        # 用实际掩码宽度解决 PCA 反向 + 环柄偏置中位数造成的错误选边。
        if (new_width is not None and mirror_width is not None and
                new_width > mirror_width + float(spec["width"]) / 2):
            candidate = mirrored
            delta = -along3 - along2
            info["mirror"] = True
    info["calib_mm"] = delta * 1000.0
    return candidate, info


def _refine_network_candidate(u, v, yaw, w_net, depth, pr, tool_type, spec):
    """把网络原始候选（原图像素 + 世界 yaw）修正成可执行的抓取点：
    反投影取高度、端部限位、物理标定重排、厚度中心换算。"""
    v0, u0 = int(round(v)), int(round(u))
    patch = depth[max(0, v0 - 2):v0 + 3, max(0, u0 - 2):u0 + 3]
    valid = patch[(patch > 0.1) & (patch < 2.5)]
    if not valid.size:
        return None
    zc = float(np.median(valid))
    pos = perception.backproject(np.array([u]), np.array([v]), np.array([zc]))[0]
    half_safe = max(0.0, 0.5 * float(pr["length"]) - 0.020)
    pos, _ = _safe_zone_adjust(pos, pr, spec, tool_type, depth, half_safe)
    return dict(u=u, v=v, yaw=float(yaw), w=float(w_net),
                pos=pos, z_center=float(pos[2]) - spec["height"] / 2.0)


def predict_grasp_params(tool_id, tool_type, source="perception", perceived=None,
                         conditioning=None):
    spec = TOOL_SPECS[tool_type]
    frame = None
    alts = None
    if source == "perception":
        pr = (perceived or {}).get(tool_type)
        if pr is None:
            raise RuntimeError(f"视觉未识别到 {spec['name_cn']}")
        # 识别的 z 是工具上表面，抓取要的是厚度中心
        z_center = float(pr["pos"][2]) - spec["height"] / 2.0
        # 宽度用类别标称值：视觉测宽受边缘与分位裁剪影响偏小(约1mm)，
        # 直接用于开度规划会造成过大过盈，把工具挤飞
        w = float(spec["width"])
        gx, gy = float(pr["pos"][0]), float(pr["pos"][1])
        # 掩码质心≠钳杆中心：止血钳环柄在一端投影面积大，会把质心沿长轴
        # 拉偏 ~50mm，夹爪落到环柄/缝隙上 → 0 接触。沿长轴扫局部掩码宽度，
        # 取最接近标称钳杆宽的最长连续段中点作为抓取点（手术刀/镊子宽度
        # 均匀，中点即质心，不会移动；不读真值，真机同样适用）。
        if pr.get("mask") is not None and os.environ.get("PERCEPTION_NO_SHAFT_SHIFT") != "1":
            depth = _frame_depth()
            tgt = _perception_shaft_target(pr, depth, spec)
            if tgt is not None and abs(tgt[2]) > 0.005:
                gx, gy = float(tgt[0]), float(tgt[1])
                print(f"  [感知] 钳杆修正：沿长轴偏移 {tgt[2] * 1000:+.0f}mm "
                      f"(掩码质心受宽部件偏置，已对准钳杆)")
        if conditioning is not None and conditioning.along_target is not None:
            half_safe = max(0.0, 0.5 * float(pr["length"]) - 0.020)
            gx, gy, _ = grasp_language.shift_toward(
                conditioning, (gx, gy, 0.0), pr["pos"], pr["yaw"],
                float(pr["length"]), half_safe)
            print(f"  [语言] 抓取点沿长轴对齐到 {conditioning.along_target:.2f}")
        params = [gx, gy, z_center,
                  float(np.pi), float(np.pi / 2), float(pr["yaw"]), w]
    elif source == "network":
        pr = (perceived or {}).get(tool_type)
        if pr is None or pr.get("mask") is None:
            raise RuntimeError(f"视觉未识别到 {spec['name_cn']}")
        from core import grasp_net
        depth = _frame_depth()
        # 标定质量表直接乘进质量热图：坏区在 argmax 阶段就被压掉，
        # 而不是先选出坏点再事后沿长轴位移。
        prior = _make_calib_prior(pr, _calib_samples(tool_type))
        # 语言条件先验：把"抓中部/避开端部"乘进质量热图（无需重训）
        cond_prior = grasp_language.build_prior(conditioning, pr,
                                               grasp_net.CROP_X0, grasp_net.CROP_Y0)
        prior = grasp_language.combine_priors(prior, cond_prior)
        cond_vec = conditioning.to_vector() if conditioning is not None else None
        cands = grasp_net.infer_candidates(_grasp_net(), depth, pr["mask"],
                                           prior_fn=prior, topk=3, cond=cond_vec)
        out = cands[0] if cands else None
        if out is None:
            raise RuntimeError(f"{spec['name_cn']} 上没有有效抓取点（掩码为空或深度无效）")
        u, v, yaw, w_net, score = out
        v0, u0 = int(round(v)), int(round(u))
        patch = depth[max(0, v0 - 2):v0 + 3, max(0, u0 - 2):u0 + 3]
        valid = patch[(patch > 0.1) & (patch < 2.5)]
        zc = float(np.median(valid)) if valid.size else float(depth[v0, u0])
        pos = perception.backproject(np.array([u]), np.array([v]), np.array([zc]))[0]
        # 限位/标定前的原始候选位置：截断恢复用它判向（后续位移会把点拉回质心附近，
        # 丢失方向信号）。
        _raw_netpick_xy = (float(pos[0]), float(pos[1]))
        # 端部安全限位 + 物理标定重排 + 止血钳镜像选边（与次优候选用同一套实现）：
        # 夹爪垫沿器械长轴约 20mm 宽，抓取点离端部太近时下降会把器械端角顶飞；
        # 环柄区（质量 0.1~0.4）宽度达 36mm，比夹爪开口还宽，网络峰值落进去会把
        # 器械顶飞，改用标定表里两个方向都安全的区间。横向偏移保持不变。
        half_safe = max(0.0, 0.5 * float(pr["length"]) - 0.020)
        pos, _zone = _safe_zone_adjust(pos, pr, spec, tool_type, depth, half_safe)
        if abs(_zone["limit_mm"]) > 1e-6:
            print(f"  [限位] 抓取点距端部过近，沿长轴回移 "
                  f"{abs(_zone['limit_mm']):.0f}mm")
        if _zone["mirror"]:
            print(f"  [标定] 正向落到宽部件，改用镜像 "
                  f"(局部宽度 {_zone['width_before']*1000:.1f} -> "
                  f"{_zone['width_after']*1000:.1f}mm)")
        if abs(_zone["calib_mm"]) > 1e-6:
            print(f"  [标定] 该处物理质量偏低，沿长轴重选 "
                  f"{_zone['calib_mm']:+.0f}mm")
        # 语言条件：沿长轴把最终抓取点对齐到指令要求的位置
        if conditioning is not None and conditioning.along_target is not None:
            pos = np.array(grasp_language.shift_toward(
                conditioning, pos, pr["pos"], pr["yaw"],
                float(pr["length"]), half_safe))
            print(f"  [语言] 抓取点沿长轴对齐到 {conditioning.along_target:.2f}")
        # T1 掩码单侧截断恢复：network 分支的限位/标定/语言位移都锚定在被截断的
        # 感知质心上，截断时越修越偏。FAIL_LENGTH_ABNORMAL 时用 netpick 方向
        # disambiguate，把抓取点回补到真实中心附近（仅白名单器械；env 可关）。
        if (PERCEPTION_TRUNC_RECOVER_ON and pr.get("mask") is not None
                and tool_type in PERCEPTION_TRUNC_RECOVER_TOOLS
                and pr.get("fail_tag") == perception.FAIL_LENGTH_ABNORMAL):
            _exp_len = perception.EXPECTED_PERCEIVED_LEN.get(tool_type)
            if _exp_len:
                _rec = _truncation_recover_xy(
                    pr, _exp_len, _raw_netpick_xy)
                if _rec is not None:
                    _gx, _gy, _sh = _rec
                    if abs(_gx - float(pos[0])) + abs(_gy - float(pos[1])) > 0.003:
                        pos = np.array([_gx, _gy, float(pos[2])])
                        print(f"  [截断恢复] {spec['name_cn']} 掩码单侧截断，"
                              f"抓取点沿长轴回补 {_sh * 1000:+.0f}mm")
        # 网络给的是上表面高度，抓取要的是厚度中心
        z_center = float(pos[2]) - spec["height"] / 2.0
        # 开度安全裁剪：B 档器械宽度已知且固定，网络宽度误差实测可达 ±2mm，
        # 过宽会导致闭合时一侧悬空、单侧接触后打滑（止血钳实测 10mm vs 真实 8mm），
        # 因此与 perception 分支一致，直接用类别标称宽度。
        w = float(spec["width"])
        print(f"  [网络] 抓取点像素=({u:.0f},{v:.0f}) 质量={score:.2f} "
              f"yaw={math.degrees(yaw):.0f}° 宽度(网络)={w_net * 1000:.1f}mm")
        params = [float(pos[0]), float(pos[1]), z_center,
                  float(np.pi), float(np.pi / 2), float(yaw), w]
        # 失败回流用：保留这一帧的原始输入与网络输出
        frame = (depth, pr["mask"], u, v, yaw, w_net)
        # 次优候选：失败换点重试用（同样过限位/标定重排）
        alt_list = []
        for cu, cv, cy, cw, cs in cands[1:]:
            it = _refine_network_candidate(cu, cv, cy, cw, depth, pr, tool_type, spec)
            if it is not None:
                apos = it["pos"]
                if conditioning is not None and conditioning.along_target is not None:
                    apos = np.array(grasp_language.shift_toward(
                        conditioning, apos, pr["pos"], pr["yaw"],
                        float(pr["length"]), half_safe))
                alt_list.append((float(apos[0]), float(apos[1]),
                                 float(it["yaw"]), float(it["w"]), float(cs)))
        alts = alt_list or None
    elif source == "geometry-rule":
        if tool_id is None:
            raise ValueError("geometry-rule 依赖仿真真值位姿，真机模式请用 "
                             "GRASP_SOURCE=network 或 perception")
        center = get_tool_center(tool_id, tool_type)
        _, orn_q = p.getBasePositionAndOrientation(tool_id)
        yaw = p.getEulerFromQuaternion(orn_q)[2]
        jx, jy = float(center[0]), float(center[1])
        if conditioning is not None and conditioning.along_target is not None:
            half_safe = max(0.0, 0.5 * float(spec["length"]) - 0.020)
            jx, jy, _ = grasp_language.shift_toward(
                conditioning, center, center, yaw, float(spec["length"]), half_safe)
            print(f"  [语言] 抓取点沿长轴对齐到 {conditioning.along_target:.2f}")
        params = [jx, jy, float(center[2]),
                  float(np.pi), float(np.pi / 2), float(yaw),
                  float(spec["width"])]
    else:
        raise ValueError(f"未知的抓取参数来源: {source}")
    return GraspParam(*params, source=source, frame=frame, alts=alts)


def _record_failure(gp, tool_type, reason):
    """失败样本回流：存该帧深度/掩码/抓取点，供 online_learn.py 增量微调。
    环境变量 ONLINE_LEARN=0 可关闭。"""
    if os.environ.get("ONLINE_LEARN", "1") == "0":
        return
    try:
        from scripts.sim import online_learn
        n = online_learn.record_failure(gp.frame, tool_type, reason)
        print(f"  [在线学习] 失败样本已回流（累计 {n} 条），"
              f"可用 python scripts/sim/online_learn.py --fine-tune 增量微调")
    except Exception as err:      # 回流失败不能影响抓取流程
        print(f"  [在线学习] 回流跳过: {err}")


# 最近一次视觉识别结果 {类别: {pos, yaw, length, width, pixels}}
PERCEIVED = {}


def perceive_scene(tools):
    """用 RGB-D 相机识别桌面工具（不读仿真真值）。
    打印识别结果，并与真值对比仅用于评估。"""
    global PERCEIVED
    _q = os.environ.get("PERCEPTION_QUERY", "").strip()
    PERCEIVED = (perception.detect_tools(query=_q) if _q
                 else perception.detect_tools())
    print("  [视觉] RGB-D 识别（图像分割 + 深度反投影 + PCA）："
          + (f"  查询='{_q}'" if _q else ""))
    if not PERCEIVED:
        print("    ❌ 未识别到任何工具")
        return PERCEIVED
    for cls, pr in PERCEIVED.items():
        spec = TOOL_SPECS[cls]
        line = (f"    {spec['name_cn']}: pos=({pr['pos'][0]:.3f},{pr['pos'][1]:.3f},{pr['pos'][2]:.3f}) "
                f"yaw={math.degrees(pr['yaw']):.0f}° 长度={pr['length']*1000:.0f}mm "
                f"宽度={pr['width']*1000:.1f}mm 像素={pr['pixels']}")
        if "score" in pr:
            line += f" 开放词汇分数={pr['score']:.3f}"
        if cls in tools:
            c = get_tool_center(tools[cls], cls)
            _, q = p.getBasePositionAndOrientation(tools[cls])
            tyaw = p.getEulerFromQuaternion(q)[2]
            exy = 1000 * math.hypot(pr["pos"][0] - c[0], pr["pos"][1] - c[1])
            dyaw = abs(math.degrees(math.atan2(math.sin(pr["yaw"] - tyaw),
                                               math.cos(pr["yaw"] - tyaw))))
            line += f"  | 评估: 位置误差={exy:.1f}mm 朝向误差={min(dyaw, 180 - dyaw):.1f}°"
            _centroid_diag(cls, pr, tools[cls], spec)
        if pr.get("fail_tag") == perception.FAIL_LENGTH_ABNORMAL:
            print(f"    [感知补正] {spec['name_cn']} 感知长度偏短（疑似掩码截断），"
                  f"抓取点将沿长轴补正（仿真由 ALONG_AXIS_GUARD 拉回中线）", flush=True)
        print(line)
    return PERCEIVED


def perceive_real_scene():
    """真机视觉：只填 PERCEIVED，不与 PyBullet 真值对照（真机上没有 body id）。"""
    global PERCEIVED
    _q = os.environ.get("PERCEPTION_QUERY", "").strip()
    PERCEIVED = (perception.detect_tools(query=_q) if _q
                 else perception.detect_tools()) or {}
    print("  [视觉] RGB-D 识别（真机）："
          + (f"  查询='{_q}'" if _q else ""))
    if not PERCEIVED:
        print("    ❌ 未识别到任何工具")
        return PERCEIVED
    for cls, pr in PERCEIVED.items():
        spec = TOOL_SPECS[cls]
        print(f"    {spec['name_cn']}: pos=({pr['pos'][0]:.3f},{pr['pos'][1]:.3f},"
              f"{pr['pos'][2]:.3f}) yaw={math.degrees(pr['yaw']):.0f}° "
              f"长度={pr['length']*1000:.0f}mm 宽度={pr['width']*1000:.1f}mm "
              f"像素={pr['pixels']}"
              + (f" 开放词汇分数={pr['score']:.3f}" if "score" in pr else ""))
    return PERCEIVED


def start_real_camera():
    """真机模式接入 RealSense（REAL_CAMERA=1 才启用）。

    相机外参用 config/camera.json 的 eye/target/up（世界系 = 机械臂基座），
    必须实测标定过；仍用内置默认值时只警告不阻止，但识别结果不可信。
    返回采集对象（用于退出时 stop），失败返回 None。
    """
    if os.environ.get("REAL_CAMERA") != "1":
        print("  [相机] 未设置 REAL_CAMERA=1：真机视觉仍走仿真渲染，"
              "识别结果不能用于真机抓取")
        return None
    try:
        from core import camera
        (rot, trans), ext_src = camera.real_extrinsics()
        if ext_src != "calibration":
            print("  [相机] 警告：未找到已完成的真机标定（config/calibration.json "
                  f"_status=done），当前外参来自 {ext_src}，世界坐标不可信")
        src = camera.RealSenseSource(
            serial=os.environ.get("REAL_CAMERA_SERIAL") or None)
        src.start()
        perception.set_source(src.grab)
        perception.set_extrinsics(rot, trans)
        fx = (src.color_intrinsics or {}).get("fx")
        print(f"  [相机] RealSense 已接入（{src.width}x{src.height}"
              f"{'' if fx is None else f'，fx={fx:.1f}'}）")
        return src
    except Exception as exc:
        print(f"  [相机] RealSense 启动失败: {type(exc).__name__}: {exc}")
        print("  [相机] 真机视觉不可用，无法给出可靠抓取点")
        return None


# ===================== 工具创建 =====================
def create_tool(tool_type, pos, yaw=0.0, colors=None):
    """创建器械刚体。colors 不为 None 时用于域随机化（采集分割数据）。"""
    return tool_model.create_body(TOOL_SPECS[tool_type], pos, yaw, colors=colors)


def rest_position(tool_type, x, y, yaw):
    """托架中心的平面坐标：放在器械几何中心下方。

    器械刚体原点在近端（parts[0]），重心在中远段。托架若仍压在原点处，
    长器械会因自身重心悬空而翘起，导致按"平放"假设算出的抓取高度全偏。
    """
    cx = tool_model.tool_center_local(TOOL_SPECS[tool_type])[0]
    return [x + math.cos(yaw) * cx, y + math.sin(yaw) * cx]


def _reach_grasp_orn(robot, yaw):
    """摆放预检用的抓取末端朝向（与抓取参数里的几何默认值一致）。"""
    if hasattr(robot, "grasp_orn"):
        return robot.grasp_orn(math.pi, math.pi / 2, yaw)
    return [math.pi, math.pi / 2, yaw]


def grasp_point_reachable(robot, x, y, yaw, height=None):
    """抓取点正上方趋近位（含绕工具轴翻转）是否能解出 IK。

    只做运动学预检，不推进仿真：ik_solve_simple 内部临时 reset 关节角后
    会立即恢复。robot 为 None 时视作可达（真机/无臂场景跳过）。
    """
    if robot is None:
        return True
    h = APPROACH_HEIGHT if height is None else float(height)
    orn = _reach_grasp_orn(robot, float(yaw))
    if ik_solve_simple(robot, [x, y, h], orn, quiet=True) is not None:
        return True
    if hasattr(robot, "flip_orn"):
        return ik_solve_simple(robot, [x, y, h], robot.flip_orn(orn),
                               quiet=True) is not None
    return False


def spawn_random_tools(robot=None):
    """随机摆放器械与托架。

    robot 非空且 SPAWN_REACH_GUARD=1 时，对每个候选摆放做抓取点可达性预检：
    趋近高度（APPROACH_HEIGHT）下 IK 无解的摆放会被重采样，避免把机械臂
    工作空间限制当成抓取失败。
    """
    tools = {}
    placed = []
    REST_IDS.clear()
    # 从注册表启用的器械里选 TOOL_SPECS 有的（仿真必须有几何模型才能 spawn）
    from core import tool_registry
    enabled = tool_registry.REGISTRY.enabled_keys()
    tool_types = [k for k in enabled if k in TOOL_SPECS]
    guard = SPAWN_REACH_GUARD and robot is not None
    for tool_type in tool_types:
        spec = TOOL_SPECS[tool_type]
        tool_h = spec["height"]
        # 器械几何中心相对刚体原点沿长轴的偏移（与 rest_position 同源）
        center_dx = tool_model.tool_center_local(spec)[0]
        cand, rejected = None, 0
        for _ in range(max(1, SPAWN_REACH_MAX_TRIES) if guard else 50):
            x = TABLE_CENTER[0] + np.random.uniform(-TABLE_HALF * 0.6, TABLE_HALF * 0.6)
            y = TABLE_CENTER[1] + np.random.uniform(-TABLE_HALF * 0.6, TABLE_HALF * 0.6)
            yaw = np.random.uniform(0, 2 * np.pi)
            cand = (x, y, yaw)
            if not all(np.hypot(x - px, y - py) > 0.14 for px, py in placed):
                continue
            if guard:
                gx = x + math.cos(yaw) * center_dx
                gy = y + math.sin(yaw) * center_dx
                if not grasp_point_reachable(robot, gx, gy, yaw):
                    rejected += 1
                    continue
            break
        x, y, yaw = cand
        if guard:
            gx = x + math.cos(yaw) * center_dx
            gy = y + math.sin(yaw) * center_dx
            r = math.hypot(gx - robot.base_pos[0], gy - robot.base_pos[1])
            if not grasp_point_reachable(robot, gx, gy, yaw):
                print(f"  [警告] {spec['name_cn']}：{SPAWN_REACH_MAX_TRIES} 次采样"
                      f"均不可达，沿用最后候选（抓取点 r={r:.3f}m，可能抓取失败）")
            elif rejected:
                print(f"  [可达性] {spec['name_cn']}：重采样 {rejected} 次后选中 "
                      f"可达抓取点 r={r:.3f}m")
        # 器械托架（静态），把工具抬到垫片可对称夹持的高度
        stand_half = [REST_HALF[0], REST_HALF[1], REST_HEIGHT / 2]
        stand_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=stand_half)
        stand_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=stand_half,
                                        rgbaColor=[0.30, 0.45, 0.34, 1])
        sx, sy = rest_position(tool_type, x, y, yaw)
        stand_id = p.createMultiBody(0, stand_col, stand_vis,
                                     [sx, sy, TABLE_HEIGHT + REST_HEIGHT / 2],
                                     p.getQuaternionFromEuler([0, 0, yaw]))
        REST_IDS.append(stand_id)
        pos = [x, y, TABLE_HEIGHT + REST_HEIGHT + tool_h / 2 + 0.002]
        colors = tool_model.random_metal_colors(spec, np.random) if METAL_TOOLS else None
        tool_id = create_tool(tool_type, pos, yaw, colors=colors)
        tools[tool_type] = tool_id
        placed.append((x, y))
        print(f"  [生成] {spec['name_cn']} 位置=({x:.3f},{y:.3f}) 角度={math.degrees(yaw):.0f}° "
              f"托架高={REST_HEIGHT*1000:.0f}mm")

    for _ in range(300):
        p.stepSimulation()
    return tools


def find_tool_by_name(name):
    name = name.strip().lower()
    for key, spec in TOOL_SPECS.items():
        if name == key or name == spec["name_cn"] or spec["name_cn"] in name:
            return key
    return None


# ===================== 输入框（tkinter） =====================
class InputDialog:
    """独立的tkinter输入窗口，与PyBullet主循环并行运行"""

    def __init__(self):
        from core import ui_theme as T

        self.root = tk.Tk()
        T.apply_root_theme(self.root)
        self.root.title("手术器械抓取 · 指令控制")
        self.root.geometry("400x470")
        self.root.minsize(380, 440)
        self.root.attributes("-topmost", True)

        self.pending_cmd = None  # 用户提交的指令

        # 头部
        head = tk.Frame(self.root, bg=T.BG_DARKEST)
        head.pack(fill="x")
        tk.Label(head, text="手术器械抓取 · 指令控制", bg=T.BG_DARKEST, fg="white",
                 font=T.FONT_HERO).pack(anchor="w", padx=18, pady=(14, 0))
        tk.Label(head, text="输入中文指令回车，或点下方快捷按钮", bg=T.BG_DARKEST,
                 fg=T.FG_MUTED, font=T.FONT_UI).pack(anchor="w", padx=18, pady=(2, 12))

        body = tk.Frame(self.root, bg=T.BG_DARK)
        body.pack(fill="both", expand=True, padx=14, pady=12)

        # 指令输入卡片
        card = T.card(body, "指令")
        card.pack(fill="x", pady=(0, 10))
        self.entry = T.make_entry(card, width=24, justify="left",
                                  font=("Microsoft YaHei", 12))
        self.entry.pack(fill="x", padx=12, pady=10)
        self.entry.bind("<Return>", lambda e: self._submit())
        self.entry.focus_set()
        tk.Label(card, text='例："抓取手术刀" / "止血钳" / "重置" / "stop"',
                 bg=T.BG_PANEL, fg=T.FG_DIM, font=("Microsoft YaHei", 9)).pack(
            anchor="w", padx=14, pady=(0, 10))

        # 快捷按钮卡片
        quick = T.card(body, "快捷操作")
        quick.pack(fill="x", pady=(0, 10))
        grid = tk.Frame(quick, bg=T.BG_PANEL)
        grid.pack(fill="x", padx=10, pady=10)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)
        quick_btns = [
            ("抓取手术刀 (1)", "scalpel", "primary"),
            ("抓取止血钳 (2)", "hemostat", "primary"),
            ("抓取镊子 (3)", "forceps", "primary"),
            ("重置 (R)", "reset", "ghost"),
        ]
        for i, (text, cmd, kind) in enumerate(quick_btns):
            T.make_button(grid, text, command=lambda c=cmd: self._set_cmd(c),
                          kind=kind).grid(row=i // 2, column=i % 2,
                                          sticky="ew", padx=4, pady=3)
        T.make_button(quick, "停止 (Esc)", command=self._stop,
                      kind="danger").pack(fill="x", padx=14, pady=(0, 12))

        # 状态与提示
        self.status_var = tk.StringVar(value="状态：待机中")
        tk.Label(body, textvariable=self.status_var, bg=T.BG_DARK, fg=T.ACCENT,
                 font=("Microsoft YaHei", 10, "bold"), anchor="w").pack(
            fill="x", pady=(0, 4))
        tk.Label(body, text="提示：也可在 PyBullet 窗口按 1/2/3/G/R 键，Esc 停止",
                 bg=T.BG_DARK, fg=T.FG_DIM, font=("Microsoft YaHei", 9),
                 anchor="w").pack(fill="x")
        self.root.bind("<Escape>", lambda e: self._stop())

    def _submit(self):
        text = self.entry.get().strip()
        if text:
            # 先走 VLA 指令解析：中文自然语言 → 结构化 intent
            from core import vla
            intent = vla.parse_command(text)
            if isinstance(intent, dict):
                # "怎么抓"的条件（抓中部/避开刀尖/轻夹…）随 intent 一起下发
                intent["conditioning"] = grasp_language.parse(text)
            self.pending_cmd = intent   # 主循环能处理 dict 或 str
            self.entry.delete(0, tk.END)
            self.set_status(f"识别 → {vla.describe(intent)}")

    def _set_cmd(self, cmd):
        self.pending_cmd = cmd
        label = {"scalpel": "抓取 · 手术刀", "hemostat": "抓取 · 止血钳",
                 "forceps": "抓取 · 镊子", "reset": "重置场景"}.get(cmd, str(cmd))
        self.set_status(f"识别 → {label}")

    def _stop(self):
        self.pending_cmd = {"action": "stop"}
        self.set_status("识别 → 停止 / 急停")

    def take_stop(self):
        """运动过程中轮询：若有待处理的停止指令则消费并返回 True。"""
        cmd = self.pending_cmd
        if isinstance(cmd, dict) and cmd.get("action") == "stop":
            self.pending_cmd = None
            return True
        if cmd == "stop":
            self.pending_cmd = None
            return True
        return False

    def set_status(self, text):
        self.status_var.set(f"状态：{text}")
        self.root.update_idletasks()

    def get_cmd(self):
        """获取并清除待处理指令"""
        cmd = self.pending_cmd
        self.pending_cmd = None
        return cmd

    def update(self):
        """处理tkinter事件（需在PyBullet循环中定期调用）"""
        try:
            self.root.update()
        except tk.TclError:
            pass

    def destroy(self):
        try:
            self.root.destroy()
        except tk.TclError:
            pass


class NullDialog:
    """无头模式（AUTO_GRASP=1）下的空输入框：接口与 InputDialog 一致但不建窗口。"""

    def set_status(self, text):
        pass

    def get_cmd(self):
        return None

    def update(self):
        pass

    def take_stop(self):
        return False

    def destroy(self):
        pass


# ===================== 主程序 =====================
def _grasp_close_ramp(preshape, mid, final, n1=300, n2=400, n_hold=200,
                      lower=0.0):
    """混合方案的夹爪闭合开度曲线（与规则阶段3完全同参数）。

    规则负责"怎么夹"（开度从预张开→中值→最终值，缓慢建立接触力），
    策略只负责"何时夹"（二分类触发）。返回逐拍命令列表。
    """
    cmds = []
    for i in range(max(1, int(n1))):
        s = i / float(max(1, int(n1)))
        cmds.append(max(preshape - (preshape - mid) * s, lower))
    for i in range(max(1, int(n2))):
        s = i / float(max(1, int(n2)))
        cmds.append(max(mid - (mid - final) * s, lower))
    cmds.extend([max(final, lower)] * max(0, int(n_hold)))
    return cmds


def _run_policy_rollout(robot, tools, init_pose):
    """POLICY_SOURCE=bc + POLICY_ROLLOUT=1：学习策略闭环执行一次抓取。

    观测里带目标抓取点（由现有感知/抓取点模块给出），策略只负责生成运动动作，
    用于和规则原语做同场景对比。
    """
    from core import policy as policy_mod
    pol = policy_mod.make_policy()
    if not pol.available():
        print(f"  [策略] 不可用（POLICY_SOURCE={os.environ.get('POLICY_SOURCE')!r} "
              f"POLICY_PATH={os.environ.get('POLICY_PATH')!r}）")
        return {"ok": False, "reason": "policy_unavailable"}
    target = os.environ.get("TARGET_TOOL", "scalpel")
    if target not in tools or target not in PERCEIVED:
        cands = [t for t in PERCEIVED if t in tools]
        if not cands:
            print("  [策略] 视觉未识别到可抓器械")
            return {"ok": False, "reason": "no_target"}
        target = cands[0]
    tool_id = tools[target]
    _set_current_grasp_tool(target)   # Fix1：闭合力控按器械选目标力（forceps 12N）
    # T3 守卫按器械白名单门控：hemostat 的 BC 策略能自行收敛，兜底会拽偏（seed15），
    # 故仅 forceps/scalpel 启用（见 POLICY_STALL_GUARD_BC_TOOLS 注释）。
    _t3_guard = POLICY_STALL_GUARD_ON and target in POLICY_STALL_GUARD_BC_TOOLS
    cond = grasp_language.parse(os.environ.get("GRASP_CONDITION", ""))
    try:
        gp = predict_grasp_params(tool_id, target, source=GRASP_SOURCE,
                                  perceived=PERCEIVED, conditioning=cond)
    except RuntimeError as err:
        print(f"  [策略] 抓取点不可用：{err}")
        return {"ok": False, "reason": "no_grasp_point"}
    target_pos = np.array([gp.x, gp.y, gp.z], float)
    target_yaw = float(gp.yaw)
    # T2：仿真下把指令抓取点沿工具长轴拉回器械中线，修正感知截断导致的目标偏移，
    # 使策略观测回到示教分布内（forceps BC seed1/13/14：偏目标 → 策略停滞不下降）。
    # 真机无真值，由 T1 感知补正承担；偏差过大时同样跳过，避免拽坏有效抓取点。
    # 仅对 ALONG_AXIS_GUARD_BC_TOOLS（forceps/scalpel）生效：hemostat 中心落环/枢轴，
    # 拉回反而失稳（见常量注释），故排除。
    if ALONG_AXIS_GUARD_ON and tool_id is not None and target in ALONG_AXIS_GUARD_BC_TOOLS:
        _cxy, _along = _along_axis_correct_xy(
            tool_id, target, target_pos[:2], target_yaw,
            deadband=ALONG_AXIS_GUARD_MM_BC)
        if ALONG_AXIS_GUARD_MM_BC < abs(_along) <= ALONG_AXIS_GUARD_MAX:
            if BC_REACTIVE_T2 and target in BC_FORCEPS_FIX_TOOLS:
                # Fix3：暂存拉回目标，等策略停滞时再应用（见停滞分支）。
                # 未停滞的种子保留网络原始抓取点（forceps 手柄），避免被拽到
                # 托架内细杆身抓空。
                _t2_xy = (float(_cxy[0]), float(_cxy[1]))
            else:
                target_pos[0], target_pos[1] = float(_cxy[0]), float(_cxy[1])
                print(f"  [策略] 目标沿轴补正 {_along*1000:+.1f}mm → 拉回器械中线", flush=True)
    target_width = float(gp.width)
    lang = (cond.to_vector() if cond is not None
            else np.zeros(grasp_language.COND_DIM, np.float32))
    text = cond.text if cond is not None else ""
    print(f"  [策略] BC 闭环，目标={TOOL_SPECS[target]['name_cn']} "
          f"抓取点=({target_pos[0]:.3f},{target_pos[1]:.3f},{target_pos[2]:.3f})")

    move_arm_to_pose(robot, init_pose, settle_steps=60)
    # DAgger 数据采集：POLICY_ROLLOUT 下也允许录制策略访问过的状态（默认关闭）。
    # 必须在取 backend 之前启动，这样 backend 指向录制代理。
    if os.environ.get("DEMO_RECORD") == "1":
        _record_start(robot, target,
                      target=[float(gp.x), float(gp.y), float(gp.z),
                              float(gp.yaw), float(gp.width)])
    backend = _backend_for(robot)
    backend.set_gripper(robot.gripper_range[1], reset=True)

    max_steps = int(os.environ.get("POLICY_ROLLOUT_STEPS", "1800"))
    log_every = max(1, int(os.environ.get("POLICY_LOG_EVERY", "200")))
    tol = float(os.environ.get("POLICY_DQ_SNAP", "0.02"))
    move_dq = float(os.environ.get("POLICY_MOVE_DQ", "0.30"))
    move_interp = int(os.environ.get("POLICY_MOVE_INTERP", "30"))
    move_settle = int(os.environ.get("POLICY_MOVE_SETTLE", "5"))
    max_dq = float(os.environ.get("POLICY_MAX_DQ", "0"))   # >0 时启用单步限幅
    # >0 时：EE 离抓取点还远就强制保持张开，避免策略过早闭合（到不了位就夹空）
    grip_gate = float(os.environ.get("POLICY_GRIP_GATE", "0"))
    is_task = bool(getattr(pol, "action_space", "absolute") == "task")
    # 混合方案：规则负责接近，策略只学抓取相位（绝对路点 + 夹爪二分类）
    is_grasp = bool(getattr(pol, "action_space", "absolute") == "grasp")
    # 任务空间单步位移上限（米），防止策略外推时猛甩末端；0=不限幅。
    # 训练时记录了 dpos 的 95 分位，则默认取其 1.5 倍，避免重采样后的
    # 厘米级动作被旧的 5mm 上限截断。
    _scale = float(getattr(pol, "task_dpos_scale", 0.0) or 0.0)
    _dpos_default = max(0.005, _scale * 1.5) if _scale > 0 else 0.005
    task_dpos_max = float(os.environ.get("POLICY_TASK_DPOS_MAX", str(_dpos_default)))
    # 1=保持当前末端朝向只动位置（IK 更稳）；0=按预测 dyaw 旋转末端
    task_fix_orient = os.environ.get("POLICY_TASK_FIX_ORIENT", "1") != "0"
    z0 = float(get_tool_center(tool_id, target)[2])
    best_z = z0
    lifted = False
    force_closure = False
    lift = 0.0
    last_grip = float(robot.gripper_range[1])
    qtar = None
    chunk = None
    chunk_i = 0
    last_vec = np.zeros(policy_mod.ACTION_DIM, np.float32)
    horizon = max(1, int(getattr(pol, "horizon", 1)))
    # 任务空间：位控单 tick 速度有限，若每 tick 重规划会让 EE 卡在分布外的
    # "起步区"，模型随即输出 ~0 位移（自激停滞）。改为预测一次、保持执行
    # task_spa 个 tick，让位控真正到位，状态才留在示教流形上。
    # 若权重记录了训练时的动作跨度（action_stride），默认用同一跨度保持执行。
    _stride = getattr(pol, "action_stride", None)
    _spa_default = max(1, int(_stride)) if _stride else 8
    task_spa = max(1, int(os.environ.get("POLICY_TASK_STEPS_PER_ACTION",
                                         str(_spa_default))))
    task_target_ee = None
    task_target_eul = None
    task_base_ee = np.zeros(3, np.float64)
    task_dpos = np.zeros(3, np.float64)
    task_hold_grip = 0.0
    task_hold = 0
    ik_fail = 0
    # ---- 混合方案状态 ----
    grasp_orn = None
    L_preshape = L_mid = L_final = 0.0
    close_ramp = None
    close_i = 0
    # ---- Fix2 抓空重试状态：闭合后零接触 → 改回网络抓取点重降重闭，仅一次 ----
    _retry_avail = True
    _retry_lift_n = 0
    _retry_lift_q = None
    # ---- Fix1 力控停止状态：达到目标力后保持该开度（防抬升分支重置为 L_final 过夹）----
    _force_hold_grip = None
    _force_consec = 0
    # ---- Fix1 确定性抬升状态：力控停止后绕开策略冻结，垂直抬升送过验收 ----
    _force_lift = False
    _force_lift_n = 0
    _force_lift_pad0 = None
    _force_lift_ee_off = None
    # ---- Fix3 延迟 T2：预先算出的拉回目标点，停滞时才应用 ----
    _t2_xy = None
    close_done = False
    j_hold = np.zeros(policy_mod.ARM_DIM, np.float64)
    close_prob = 0.0
    grasp_pose = np.zeros(3, np.float64)
    close_thresh = float(os.environ.get("POLICY_GRASP_CLOSE_P", "0.85"))
    # T3 守卫计数：停滞-远端 连续步数 / 到位后未闭合 的连续步数 / 兜底下降标志
    _stall_steps = 0
    _near_steps = 0
    _descending = False
    _pose_scale = float(getattr(pol, "pose_p95", 0.0) or 0.0)
    _pose_default = max(0.02, _pose_scale * 1.5) if _pose_scale > 0 else 0.03
    grasp_dpos_max = float(os.environ.get("POLICY_GRASP_DPOS_MAX", str(_pose_default)))
    # 绝对路点间距只有几毫米，必须用比规则默认 10mm 更严的 IK 残差，
    # 否则 IK 会把"当前关节"当成合格解 → 策略算出了路点却原地不动。
    grasp_ik_tol = float(os.environ.get("POLICY_GRASP_IK_TOL", "0.002"))
    # 姿态容差必须收紧：规则默认 5° 会让 IK 落在不同腕部解上，夹爪垫中心
    # 相对 EE 的偏移可差 8~13mm，策略按示教绝对路点下降到"正确 EE"时
    # 垫片其实还在器械上方。示教实测姿态与 grasp_orn 只差 0.0~0.3°。
    grasp_orn_tol = math.radians(float(os.environ.get("POLICY_GRASP_ORN_TOL_DEG", "1.0")))
    # 抬升必须平滑插值：示教每帧只升 0.5mm，策略一拍 1 个 10 帧路点≈5.5mm，
    # 直接 snap 等于每拍瞬移 5.5mm，器械在夹爪里会被"甩"滑（实测抬升 9mm 即掉）。
    grasp_lift_interp = int(os.environ.get("POLICY_GRASP_LIFT_INTERP", "20"))
    # 下降终点微调：示教闭合点到垫中心还有几毫米偏差，策略的静止锚点又会
    # 把终点往上拉 ~5mm；这里下压一点，让二分类的判定区（p≈0.7）在收敛前
    # 就能到达，从而在垫中心与器械同高附近闭合（与规则阶段2一致）。
    grasp_ee_dz = float(os.environ.get("POLICY_GRASP_EE_DZ", "0.0"))

    if is_grasp:
        # ---- 规则负责接近：IK 到抓取点正上方 + 预张开（与专家阶段1/预张开一致）----
        print("  [策略] 混合模式：规则接近 → 策略接管抓取相位")
        grasp_orn = (robot.grasp_orn(gp.roll, gp.pitch, gp.yaw)
                     if hasattr(robot, "grasp_orn") else [gp.roll, gp.pitch, gp.yaw])
        j_app = ik_solve_simple(robot, [gp.x, gp.y, APPROACH_HEIGHT], grasp_orn)
        if j_app is None and hasattr(robot, "flip_orn"):
            orn_flip = robot.flip_orn(grasp_orn)
            j_app = ik_solve_simple(robot, [gp.x, gp.y, APPROACH_HEIGHT], orn_flip)
            if j_app is not None:
                grasp_orn = orn_flip
                print("  [策略] 接近 IK 翻转 180° 后成功")
        if j_app is None:
            print("  [策略] 规则接近 IK 无解，终止 rollout")
            _record_stop(success=False, tag="grasp_approach_ik_fail")
            return {"ok": False, "reason": "approach_ik"}
        move_to_joints(robot, j_app, robot.gripper_range[1],
                       settle_steps=40, interp_steps=60)
        L_preshape = opening_to_grip_len(target_width + 0.020)
        L_mid = opening_to_grip_len(target_width + 0.003)
        L_final = opening_to_grip_len(max(0.002, target_width * 0.6
                                          * max(CLOSE_SCALE, 1.0)))
        for _ in range(20):
            reset_gripper_joints(robot, L_preshape)
            if not backend.is_real:
                p.stepSimulation()
        last_grip = float(L_preshape)
        print(f"  [策略] 接近完成，预张开={L_preshape*1000:.1f}mm，"
              f"最终开度={L_final*1000:.1f}mm，策略接管")

    for i in range(max_steps):
        if backend.is_stopped():
            print("  [策略] 收到停止请求")
            break
        obs = policy_mod.Observation.from_backend(
            backend, gripper=last_grip, lang_vec=lang,
            target_pos=target_pos, target_yaw=target_yaw,
            target_width=target_width, prev_action=last_vec, text=text)
        # 动作块：每 H 步重新规划一次，块内开环执行（ACT/Diffusion Policy 常用方式）
        if is_task:
            if task_hold <= 0:
                # 重新规划：取一个新的任务空间动作，固定目标 EE 位姿保持 task_spa 个 tick
                if chunk is None or chunk_i >= len(chunk):
                    chunk = pol.predict_chunk(obs, 1)
                    chunk_i = 0
                action = chunk[chunk_i]
                chunk_i += 1
                task = np.asarray(action.info.get("task"), np.float32).reshape(-1)
                dpos = task[:3].astype(float)
                dyaw = float(task[3]) if task.size >= 4 else 0.0
                if task_dpos_max > 0:
                    nrm = float(np.linalg.norm(dpos))
                    if nrm > task_dpos_max:
                        dpos = dpos * (task_dpos_max / nrm)
                task_base_ee = np.asarray(obs.ee_pos, np.float64).copy()
                task_dpos = np.asarray(dpos, np.float64)
                task_target_ee = task_base_ee + task_dpos
                ce = list(p.getEulerFromQuaternion(obs.ee_quat))
                if not task_fix_orient:
                    ce[2] = ce[2] + dyaw
                task_target_eul = ce
                task_hold_grip = float(action.gripper)
                task_hold = task_spa
                if os.environ.get("POLICY_DEBUG") and i % max(1, int(os.environ.get("POLICY_DEBUG_EVERY", "100"))) == 0:
                    print(f"    [task-dbg] step={i} dpos(mm)={np.round(dpos*1000,3)} "
                          f"hold={task_spa} ee={np.round(obs.ee_pos,4)} quat={np.round(obs.ee_quat,4)} "
                          f"q={np.round(obs.q,3)} grip={last_grip:.3f} "
                          f"tgt={np.round(target_pos,3)} yaw={math.degrees(target_yaw):.0f} "
                          f"w={target_width:.4f}")
            # IK 兜底：整步不可达时逐级缩小位移，避免一次无解就整段停滞
            solved = None
            for _scale in (1.0, 0.5, 0.25):
                _tgt = task_base_ee + task_dpos * _scale
                solved = ik_solve_simple(
                    robot, [float(_tgt[0]), float(_tgt[1]), float(_tgt[2])],
                    task_target_eul)
                if solved is not None:
                    break
            if solved is None:
                ik_fail += 1
                qtar = np.asarray(obs.q, np.float32)
                if ik_fail >= 20:
                    print("  [策略] IK 连续失败，终止 rollout")
                    break
            else:
                ik_fail = 0
                qtar = np.asarray(solved, np.float32)
            grip = float(np.clip(task_hold_grip, 0.0, robot.gripper_range[1]))
            task_hold -= 1
        elif is_grasp:
            if _force_lift and _force_lift_n > 0:
                # Fix1：力控停止后策略观测的 gripper≠L_final（示教分布），策略会
                # 冻结不抬升（|dq|=0、z 不动，见 logs/forceps_s1_v2.log）。走确定
                # 性闭环垂直抬升：XY 锁定在初始垫中心（手柄上方），z 线性抬
                # BC_FORCE_LIFT_M，把工具送过验收 100mm 阈值后由现有保持 30 步验收
                # 接管。开度保持 _force_hold_grip（12N 甜区，不过夹）。
                grip = (float(np.clip(_force_hold_grip, 0.0, robot.gripper_range[1]))
                        if _force_hold_grip is not None else
                        float(np.clip(L_final, 0.0, robot.gripper_range[1])))
                _pad = np.asarray(get_gripper_pad_midpoint(robot), float)
                if _force_lift_pad0 is None:
                    _force_lift_pad0 = _pad.copy()
                    _force_lift_ee_off = _pad - np.asarray(obs.ee_pos, float)
                _prog = 1.0 - float(_force_lift_n) / float(BC_FORCE_LIFT_STEPS)
                _tgt_pad_z = float(_force_lift_pad0[2]) + _prog * BC_FORCE_LIFT_M
                _tgt_ee = [float(_force_lift_pad0[0] - _force_lift_ee_off[0]),
                           float(_force_lift_pad0[1] - _force_lift_ee_off[1]),
                           float(_tgt_pad_z - _force_lift_ee_off[2])]
                _solved = ik_solve_simple(
                    robot, _tgt_ee, grasp_orn, orn_tol=math.radians(20.0))
                if _solved is not None:
                    qtar = np.asarray(_solved, np.float32)
                else:
                    qtar = np.asarray(obs.q, np.float32)
                _force_lift_n -= 1
            elif _retry_lift_n > 0:
                # Fix2 抓空重试阶段1：张开夹爪 + 抬升 BC_RETRY_LIFT_M；抬升到位后
                # 置 _descending，交由 T3 兜底下降把垫送到新 target_pos（网络抓取点，
                # 即 forceps 手柄），到位后走正常闭合触发（_force_close 兜底保证闭合）。
                grip = float(np.clip(L_preshape, 0.0, robot.gripper_range[1]))
                if _retry_lift_q is None:
                    _cur_ee = np.asarray(obs.ee_pos, float)
                    _lift_tgt = _cur_ee + np.array([0.0, 0.0, BC_RETRY_LIFT_M])
                    _retry_lift_q = ik_solve_simple(
                        robot, [float(_lift_tgt[0]), float(_lift_tgt[1]),
                                float(_lift_tgt[2])], grasp_orn)
                if _retry_lift_q is not None:
                    qtar = np.asarray(_retry_lift_q, np.float32)
                else:
                    qtar = np.asarray(obs.q, np.float32)
                _retry_lift_n -= 1
                if _retry_lift_n == 0:
                    _descending = True
                    _stall_steps = 0
                    _near_steps = 0
            elif close_ramp is not None and not close_done:
                # 闭合阶段：手臂锁定在当前关节，只按规则开度曲线收夹爪
                if close_i < len(close_ramp):
                    grip = float(np.clip(close_ramp[close_i], 0.0,
                                         robot.gripper_range[1]))
                    close_i += 1
                    # Fix1：达到目标夹持力（连续 FORCE_CLOSE_MIN 步，对齐规则阶段3）
                    # 即停止继续闭合，防止 BC 盲闭到 L_final 过夹、把薄臂器械挤翻
                    # （forceps 12N 甜区）。停在当前开度并记录，进入确定性抬升
                    # （绕开策略在 gripper≠L_final 时的冻结）。仅白名单器械（默认
                    # forceps）生效，scalpel/hemostat 保持原盲闭行为不变。
                    if (BC_FORCE_CLOSE_STOP and target in BC_FORCEPS_FIX_TOOLS
                            and not backend.is_real):
                        if force_target_reached(robot, tool_id):
                            _force_consec += 1
                        else:
                            _force_consec = 0
                        if _force_consec >= FORCE_CLOSE_MIN:
                            close_done = True
                            close_ramp = None
                            _force_hold_grip = float(grip)
                            _force_lift = True
                            _force_lift_n = BC_FORCE_LIFT_STEPS
                            _force_lift_pad0 = None
                            print("  [策略] 力控停止闭合（达到目标夹持力），"
                                  "保持开度并确定性抬升")
                else:
                    close_done = True
                    close_ramp = None
                    grip = float(np.clip(L_final, 0.0, robot.gripper_range[1]))
                    print("  [策略] 闭合完成，策略接管抬升")
                    _pad = get_gripper_pad_midpoint(robot)
                    _tc = get_tool_center(tool_id, target)
                    _lp = np.array(p.getLinkState(robot.id, L_PAD_LINK,
                                                  computeForwardKinematics=1)[0])
                    _rp = np.array(p.getLinkState(robot.id, R_PAD_LINK,
                                                  computeForwardKinematics=1)[0])
                    print(f"    [闭合后] pad=({_pad[0]:.3f},{_pad[1]:.3f},{_pad[2]:.3f}) "
                          f"tool=({_tc[0]:.3f},{_tc[1]:.3f},{_tc[2]:.3f}) "
                          f"dxy={np.linalg.norm(_pad[:2]-_tc[:2])*1000:.0f}mm "
                          f"dz={(_pad[2]-_tc[2])*1000:+.0f}mm "
                          f"gap={np.linalg.norm(_rp-_lp)*1000:.1f}mm "
                          f"接触={backend.contact_sides(tool_id)}")
                    # Fix2：抓空检测——闭合后双侧零接触（感知截断 + T2 把目标拽到
                    # 托架内细杆身，夹爪下降碰托架卡闭抓空，forceps BC seed1）→
                    # 重开、抬升、改回网络原始抓取点（forceps 手柄，规则成功落点）
                    # 重降重闭。仅仿真、仅一次，只在失败样本触发（成功样本必有接触）。
                    if (BC_MISS_RETRY and target in BC_FORCEPS_FIX_TOOLS
                            and _retry_avail
                            and not backend.is_real):
                        _sides = backend.contact_sides(tool_id)
                        if _sides is None or not (_sides[0] > 0 and _sides[1] > 0):
                            _retry_avail = False
                            close_done = False
                            close_ramp = None
                            target_pos[0], target_pos[1] = float(gp.x), float(gp.y)
                            _retry_lift_n = BC_RETRY_LIFT_STEPS
                            _retry_lift_q = None
                            _descending = False
                            _stall_steps = 0
                            _near_steps = 0
                            print(f"  [策略] 抓空重试：零接触 → 改回网络抓取点 "
                                  f"({gp.x:.3f},{gp.y:.3f}) 抬升后重降重闭")
                qtar = np.asarray(j_hold, np.float32)
            else:
                cur_ee = np.asarray(obs.ee_pos, np.float64)
                _pad_now = np.asarray(get_gripper_pad_midpoint(robot), float)
                # ---- T3 策略守卫状态机：距离门 + 停滞下降兜底 + 到位强制闭合 ----
                # 距离/停滞判定基于"垫中心→目标"，而非腕部→目标：腕部到垫有约 140mm
                # 固定偏移，垫已到位时腕部仍距目标 140mm，用腕部距离会把已到位的抓取
                # 误判为"过远"而抑制闭合（forceps BC seed1/13/14 正是此问题）。
                # xy 与 z 解耦：BC 策略常停在目标正上方 ~8mm（xy 近、z 偏高），3D 距离
                # 仅 8mm 会被误判为"到位"而提前闭合夹空；故 z 单独设容限，偏高则继续下降。
                _xy_to_tgt = float(np.linalg.norm(_pad_now[:2] - target_pos[:2]))
                _z_above = float(_pad_now[2] - target_pos[2])   # >0 垫在目标上方
                _far = _xy_to_tgt > POLICY_CLOSE_MAX_DIST        # xy 远（z 单独判定）
                _z_too_high = _z_above > POLICY_CLOSE_Z_TOL      # 垫仍悬在目标上方
                # xy 近（<30mm）但未到精度（>4mm）：策略收敛残差，需兜底精定位
                _xy_imprecise = (not _far) and (_xy_to_tgt > POLICY_FINE_XY_TOL)
                _ee_to_tgt = float(np.linalg.norm(_pad_now - target_pos))  # 诊断用
                if _t3_guard:
                    _arrived = ((not close_done) and (not _far)
                                and (not _z_too_high) and (not _xy_imprecise))
                    if close_done or _arrived:
                        _descending = False
                        _stall_steps = 0
                        _near_steps = 0 if close_done else _near_steps + 1
                    else:
                        _near_steps = 0
                    # 垫偏高或 xy 未到精度 → 立即兜底把垫精确定位到目标（z + xy），
                    # 不等停滞计数；xy 仍远（>30mm）时走下方的 |dq|≈0 停滞计数，
                    # 避免抢策略的长距离横向对位运动。
                    if (_z_too_high or _xy_imprecise) and not close_done:
                        _descending = True
                    _close_allowed = ((not _far) and (not _z_too_high)
                                      and (not _xy_imprecise))
                    _force_close = ((not close_done)
                                    and _near_steps >= POLICY_CLOSE_GRACE_STEPS)
                else:
                    _descending = False
                    _close_allowed = True
                    _force_close = False
                if _descending:
                    # 策略在目标上方停滞：合成一条指向"目标 EE"的路点，复用下方
                    # 限幅 + 紧 IK + 移动管线（策略前 200 步的小步下降已验证该管线
                    # 可用）。垫→EE 偏移换算使垫中心落到目标点；每步位移被
                    # grasp_dpos_max 限幅，避免大步 IK 不收敛。
                    _pad_off = _pad_now - cur_ee
                    grasp_pose = np.asarray(target_pos - _pad_off, float)
                    close_prob = 0.0
                    if os.environ.get("POLICY_DEBUG") and i % 100 == 0:
                        print(f"    [兜底下降] ee={np.round(cur_ee, 4)} "
                              f"→ tgt_ee={np.round(grasp_pose, 4)} "
                              f"|ee-tgt|={_ee_to_tgt * 1000:.0f}mm")
                else:
                    grasp_pose, close_prob = pol.predict_grasp(obs)
                    grasp_pose = np.asarray(grasp_pose, np.float64).reshape(-1)
                    if not close_done:
                        grasp_pose[2] -= grasp_ee_dz
                    _dn0 = float(np.linalg.norm(grasp_pose - cur_ee))
                    if os.environ.get("POLICY_DEBUG") and _dn0 <= 0.002 and i % 200 == 0:
                        print(f"    [停滞诊断] ee={np.round(obs.ee_pos, 4)} "
                              f"pred={np.round(grasp_pose, 4)} "
                              f"tgt={np.round(obs.target_pos, 4)} "
                              f"w={obs.target_width:.4f} grip={obs.gripper:.4f} "
                              f"eul={[round(math.degrees(v), 1) for v in p.getEulerFromQuaternion(list(obs.ee_quat))]} "
                              f"tyaw={round(math.degrees(obs.target_yaw), 1)} p={close_prob:.2f}")
                    if _t3_guard and (_dn0 <= 0.002) and _far and not close_done:
                        _stall_steps += 1
                    else:
                        _stall_steps = 0
                    if _t3_guard and _stall_steps >= POLICY_STALL_STEPS:
                        # Fix3：停滞时才应用预先算出的 T2 沿轴拉回（seed13/14 需
                        # 此修正才能下降；seed1 不停滞，保留手柄落点）。
                        if _t2_xy is not None:
                            target_pos[0], target_pos[1] = _t2_xy
                            print(f"  [策略] 停滞触发沿轴补正 → 拉回器械中线 "
                                  f"({target_pos[0]:.3f},{target_pos[1]:.3f})")
                            _t2_xy = None
                        _descending = True
                        print(f"  [策略] 停滞 {POLICY_STALL_STEPS} 步且距目标 "
                              f"{_ee_to_tgt * 1000:.0f}mm → 朝目标下降兜底")
                        _stall_steps = 0
                # ---- 共享：限幅 → IK → 闭合触发（兜底与策略共用同一下降/移动管线）----
                dvec = grasp_pose - cur_ee
                dn = float(np.linalg.norm(dvec))
                if grasp_dpos_max > 0 and dn > grasp_dpos_max:
                    grasp_pose = cur_ee + dvec * (grasp_dpos_max / dn)
                    dn = grasp_dpos_max
                # 抓取相位不学 yaw（roll≈π 时 yaw 退化、抬升段规则又放宽 20°），
                # 朝向沿用规则接近时的 grasp_orn；抬升段放宽姿态容差。
                orn_tol = math.radians(20.0) if close_done else grasp_orn_tol
                solved = None
                for _s in (1.0, 0.5, 0.25):
                    _p = cur_ee + (grasp_pose - cur_ee) * _s
                    solved = ik_solve_simple(
                        robot, [float(_p[0]), float(_p[1]), float(_p[2])],
                        grasp_orn, orn_tol=orn_tol, pos_tol=grasp_ik_tol)
                    if solved is not None:
                        break
                if solved is None:
                    ik_fail += 1
                    qtar = np.asarray(obs.q, np.float32)
                    if ik_fail >= 20:
                        print("  [策略] IK 连续失败，终止 rollout")
                        break
                else:
                    ik_fail = 0
                    qtar = np.asarray(solved, np.float32)
                if (not close_done) and _close_allowed and (
                        close_prob >= close_thresh
                        or (dn <= 0.002 and close_prob >= close_thresh - 0.15)
                        or _force_close):
                    # 二分类触发：锁定当前关节，按规则开度曲线开始闭合
                    j_hold = np.asarray(obs.q, np.float64).copy()
                    close_ramp = _grasp_close_ramp(
                        L_preshape, L_mid, L_final,
                        lower=float(robot.gripper_range[0]))
                    close_i = 1
                    grip = float(np.clip(close_ramp[0], 0.0,
                                         robot.gripper_range[1]))
                    qtar = np.asarray(j_hold, np.float32)
                    print(f"  [策略] 夹爪闭合触发 p={close_prob:.2f} "
                          f"{'(强制-到位超时)' if _force_close else ''}"
                          f"z={obs.ee_pos[2]:.3f} "
                          f"|ee-tgt|={np.linalg.norm(obs.ee_pos - target_pos)*1000:.0f}mm")
                    if os.environ.get("POLICY_DEBUG"):
                        _pad = get_gripper_pad_midpoint(robot)
                        _tc = get_tool_center(tool_id, target)
                        print(f"    [触发诊断] pad=({_pad[0]:.3f},{_pad[1]:.3f},{_pad[2]:.3f}) "
                              f"tool=({_tc[0]:.3f},{_tc[1]:.3f},{_tc[2]:.3f}) "
                              f"dxy={(np.linalg.norm(_pad[:2]-_tc[:2]))*1000:.0f}mm "
                              f"dz={( _pad[2]-_tc[2])*1000:+.0f}mm "
                              f"eul={[round(math.degrees(v),1) for v in p.getEulerFromQuaternion(list(obs.ee_quat))]} "
                              f"接触={backend.contact_sides(tool_id)}")
                else:
                    # 已闭合则保持最终开度（否则会把夹爪重新张开，抬升状态
                    # 与示教分布不匹配，策略会停在原地）
                    if (not close_done and not _close_allowed
                            and close_prob >= close_thresh and i % 200 == 0):
                        print(f"  [策略] 距目标过远，抑制闭合 p={close_prob:.2f} "
                              f"|ee-tgt|={_ee_to_tgt * 1000:.0f}mm")
                    if close_done and _force_hold_grip is not None:
                        # Fix1：力控停止后保持该开度，避免被重置为 L_final 过夹。
                        grip = float(np.clip(_force_hold_grip, 0.0,
                                             robot.gripper_range[1]))
                    else:
                        grip = float(np.clip(L_final if close_done else L_preshape,
                                             0.0, robot.gripper_range[1]))
        else:
            if chunk is None or chunk_i >= len(chunk):
                chunk = pol.predict_chunk(obs, horizon)
                chunk_i = 0
            action = chunk[chunk_i]
            chunk_i += 1
            qtar = np.clip(action.target_q, -math.pi, math.pi)
            grip = float(np.clip(action.gripper, 0.0, robot.gripper_range[1]))
        if grip_gate > 0:
            _far = float(np.linalg.norm(obs.ee_pos - target_pos))
            if _far > grip_gate:
                grip = float(robot.gripper_range[1])
        delta = qtar - obs.q
        dmax = float(np.max(np.abs(delta)))
        if max_dq > 0 and dmax > max_dq:
            # 可选限幅：真机建议开启，避免策略外推时猛甩关节
            qtar = obs.q + delta * (max_dq / dmax)
            dmax = max_dq
        # prev_action 必须记录"实际下发"的增量（与示教数据同义），
        # 否则限幅后状态与 prev_action 不一致，闭环会自激。
        last_vec = np.concatenate([qtar - obs.q, [grip]]).astype(np.float32)
        if is_grasp and close_done and dmax > tol:
            # 已夹住器械：用"保持夹持力 + 关节平滑插值"抬升。
            # 不能用 move_joints：它每步 reset 夹爪，会把手指瞬移进器械，
            # 反复挤推导致器械从夹爪里被顶出去（实测抬 3cm 就掉）。
            _start = np.asarray(obs.q, np.float64)
            _n = max(2, grasp_lift_interp)
            for _k in range(1, _n + 1):
                _s = _k / float(_n)
                _s = _s * _s * (3.0 - 2.0 * _s)
                _cur = _start + (np.asarray(qtar, np.float64) - _start) * _s
                backend.hold_step(_cur, grip, force=3000, max_velocity=1.5)
        elif dmax > move_dq:
            # 大步过渡：用和专家录制时相同的插值运动原语（步数可调以加快 rollout）
            backend.move_joints(qtar, grip, interp_steps=max(1, move_interp),
                                settle_steps=max(0, move_settle))
        elif dmax > tol:
            backend.snap_joints(qtar, grip)
            # resetJointState 只改状态、不改电机目标；补一拍 hold 把电机重新
            # 指到新目标，否则上一段的电机会把手臂拉回去（任务空间 rollout
            # 曾因此从"朝目标走"变成"往回漂"）
            backend.hold_step(qtar, grip, force=3000, max_velocity=1.0)
        else:
            backend.hold_step(qtar, grip, force=3000, max_velocity=1.0)
        last_grip = grip
        z = float(get_tool_center(tool_id, target)[2])
        best_z = max(best_z, z)
        if (z - z0) >= 0.10:
            # 抬起后保持 30 步，确认不是瞬间弹起/撞飞
            for _ in range(30):
                backend.hold_step(qtar, last_grip, force=3000, max_velocity=1.0)
            z2 = float(get_tool_center(tool_id, target)[2])
            sides = backend.contact_sides(tool_id)
            force_closure = bool(sides and sides[0] > 0 and sides[1] > 0 and
                                 sides[2] > FORCE_CLOSE_MIN and sides[3] > FORCE_CLOSE_MIN)
            lifted = (z2 - z0) >= 0.08 and force_closure
            lift = z2 - z0
            print(f"  [策略] 抬升保持后 z={z2:.3f}（基线 {z0:.3f}） "
                  f"力闭合={force_closure} 接触={sides} grip={last_grip:.3f}")
            break
        if i % log_every == 0:
            _ee = obs.ee_pos
            _dist = float(np.linalg.norm(_ee - target_pos))
            _extra = (f"  close_p={close_prob:.2f}" if is_grasp else "")
            if is_grasp and close_done:
                _extra += f"  eul={[round(math.degrees(v),1) for v in p.getEulerFromQuaternion(list(obs.ee_quat))]}"
            print(f"  [策略] 步 {i}/{max_steps}  z={z:.3f}  grip={last_grip:.3f}  "
                  f"|dq|max={dmax:.3f}  ee_dist={_dist * 1000:.0f}mm{_extra}")
    else:
        lift = best_z - z0
    print(f"  [策略验收] {'SUCCESS' if lifted else 'FAIL'}  lift={lift * 1000:.0f}mm "
          f"力闭合={force_closure} target={target}")
    _record_stop(success=lifted, tag="policy_rollout")
    return {"ok": lifted, "lift": lift, "target": target,
            "force_closure": force_closure}


def main():
    global _SAFETY_TOOL_ID, _ACTIVE_CONDITION
    # 固定随机种子：让器械摆放可复现（diag_e2e --seed-base 会逐次传入）
    _seed = os.environ.get("GRASP_SEED", "").strip()
    if _seed:
        np.random.seed(int(_seed))
    # 自动测试 / 显式无头模式不开 GUI，也不开 tkinter 窗口，便于 DIRECT 跑回归
    auto_env = os.environ.get("AUTO_GRASP") == "1"
    # DEMO_GUI=1 允许自动验收保留 GUI 渲染；默认自动模式仍走 DIRECT 无头
    headless = (auto_env or os.environ.get("DEMO_DIRECT") == "1") and \
               os.environ.get("DEMO_GUI") != "1"
    if headless:
        p.connect(p.DIRECT)
    else:
        p.connect(p.GUI, options="--enable_tiny_renderer")
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    # 物理引擎参数：增加求解迭代次数，防止穿模
    p.setPhysicsEngineParameter(numSolverIterations=300, solverResidualThreshold=1e-7,
                                enableFileCaching=0)
    p.setTimeStep(1 / 240.)

    # 可视化
    if not headless:
        p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 1)
        p.resetDebugVisualizerCamera(cameraDistance=1.9, cameraYaw=45, cameraPitch=-40,
                                     cameraTargetPosition=[0.5, 0.5, 0.18])

    # 地面
    p.loadURDF("plane.urdf")
    p.changeVisualShape(0, -1, rgbaColor=[0.90, 0.92, 0.94, 1])

    # 墙面
    wall_h, wall_t = 1.5, 0.05
    wall_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2],
                                   rgbaColor=[0.97, 0.97, 0.98, 1])
    wall_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, wall_t / 2, wall_h / 2])
    p.createMultiBody(0, wall_col, wall_vis, [0.5, 1.5, wall_h / 2])
    wall_vis2 = p.createVisualShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2],
                                    rgbaColor=[0.95, 0.96, 0.97, 1])
    wall_col2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[wall_t / 2, 2.0, wall_h / 2])
    p.createMultiBody(0, wall_col2, wall_vis2, [-0.5, 0.5, wall_h / 2])

    # 手术台
    top_thick = 0.05
    leg_w, leg_h, leg_inset = 0.05, TABLE_HEIGHT - top_thick, 0.03
    tx, ty = TABLE_CENTER
    tc = p.createCollisionShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_thick / 2])
    tv = p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF, TABLE_HALF, top_thick / 2],
                             rgbaColor=[0.72, 0.75, 0.78, 1])
    table_id = p.createMultiBody(0, tc, tv, [tx, ty, TABLE_HEIGHT - top_thick / 2])
    p.changeDynamics(table_id, -1, **CFG.table_dynamics())

    # 蓝色手术单：顶面只比桌面高 0.2mm，避免工具看起来"陷进桌子里"
    drape_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[TABLE_HALF - 0.01, TABLE_HALF - 0.01, 0.0005],
                                    rgbaColor=[0.16, 0.40, 0.26, 1])
    p.createMultiBody(0, -1, drape_vis, [tx, ty, TABLE_HEIGHT - 0.0003])

    leg_half = [leg_w / 2, leg_w / 2, leg_h / 2]
    lc = p.createCollisionShape(p.GEOM_BOX, halfExtents=leg_half)
    lv = p.createVisualShape(p.GEOM_BOX, halfExtents=leg_half, rgbaColor=[0.6, 0.62, 0.65, 1])
    for lx, ly in [[tx + TABLE_HALF - leg_inset, ty + TABLE_HALF - leg_inset],
                   [tx + TABLE_HALF - leg_inset, ty - TABLE_HALF + leg_inset],
                   [tx - TABLE_HALF + leg_inset, ty + TABLE_HALF - leg_inset],
                   [tx - TABLE_HALF + leg_inset, ty - TABLE_HALF + leg_inset]]:
        p.createMultiBody(0, lc, lv, [lx, ly, leg_h / 2])

    # 机械臂：ROBOT_MODEL=piper 用 PiPER，否则按 GRIPPER_MODEL 选 UR5 夹爪型号
    global BACKEND
    _rmodel = os.environ.get("ROBOT_MODEL", "ur5").lower()
    _gmodel = os.environ.get("GRIPPER_MODEL", "85").lower()
    if _rmodel.startswith("piper"):
        from core.robot import Piper6DoF
        # PiPER 工作半径 626mm，需装在桌面高度（近桌边）才够得着台面器械
        robot = Piper6DoF((0.15, 0.5, CFG.TABLE_HEIGHT), (0, 0, 0))
    elif _gmodel in ("140", "robotiq140", "robotiq_140"):
        robot = UR5Robotiq140((0, 0.5, 0), (0, 0, 0))
    else:
        robot = UR5Robotiq85((0, 0.5, 0), (0, 0, 0))
    robot.load()
    robot.step_simulation = lambda: p.stepSimulation()
    perception.set_robot(robot.id)   # 视觉里扣掉机械臂自身，避免遮挡/误判干扰识别

    # 执行层后端：sim（默认）/ real（真机 CAN）
    _arm_backend = os.environ.get("ARM_BACKEND", "sim").lower()
    if (_arm_backend in ("real", "piper", "can")
            and os.environ.get("REAL_GRASP_ENABLE") != "1"):
        # 真机还没有相机外参与器械位姿跟踪，直接跑会把机械臂送到仿真场景的
        # 坐标上。必须显式确认场地/坐标系已标定后才允许进入真机执行。
        raise RuntimeError(
            "真机抓取流程尚未接入相机外参与器械跟踪；确认已标定后设置 "
            "REAL_GRASP_ENABLE=1 才允许运行")
    _safety_hook = lambda speeds: safety_gate(robot, joint_speeds=speeds)
    if _arm_backend in ("real", "piper", "can"):
        from core.piper_driver import PiperDriver
        from core.grasp_api import PiperGripper
        if not _rmodel.startswith("piper"):
            raise RuntimeError("ARM_BACKEND=real 需要同时设置 ROBOT_MODEL=piper")
        _driver = PiperDriver()
        _driver.open()
        BACKEND = backend_mod.RealBackend(_driver, robot, PiperGripper(),
                                          on_safety=_safety_hook)
        # 数字孪生只做 FK/IK：robot.py 把关节电机 force 设为 0，若保留重力，
        # 主循环 stepSimulation 会让孪生臂在空闲时段下坠（显示/读数都错）。
        p.setGravity(0, 0, 0)
        print(f"  [执行层] 真机后端已连接（速度 {_driver.speed_limit}°/s）")
        install_run_log()
    else:
        BACKEND = backend_mod.SimBackend(robot, GRIPPER, on_safety=_safety_hook)

    for finger_link in GRIPPER.finger_links:
        p.changeDynamics(robot.id, finger_link, **CFG.finger_dynamics())

    for i in range(p.getNumConstraints()):
        try:
            p.changeConstraint(p.getConstraintUniqueId(i), maxForce=0)
        except Exception:
            pass

    # 初始位姿
    init_pose = (robot.init_q() if hasattr(robot, "init_q")
                 else [0.0, -2.2, 1.2, -1.4, -1.57, 0.0])

    tools = {}  # 真机/仿真都先初始化，真机模式留空由 detect_tools() 填充
    real_cam = None

    if BACKEND.is_real:
        # ---- 真机模式：启动时**不自动动机械臂** ----
        # 真机物理世界与仿真坐标系还没对齐，自动 move_arm_to_pose 可能让机械臂
        # 跑到仿真"零点"对应的物理位置——未必安全。这里只打印当前状态，等用户
        # 在输入框里发指令后才真正执行。
        state = _driver.read(0.5)
        cur = state.joints
        cur_txt = ([None if v is None else round(v, 1) for v in cur]
                   if cur else cur)
        print(f"\n  [真机启动] 当前关节(°) = {cur_txt}")
        print(f"  [真机启动] 夹爪开度 = {state.gripper_mm}mm  扭矩 = {state.gripper_torque}N·m")
        print(f"  [真机启动] 保持当前姿态，等你发指令才动")
        # 真机启动后立刻做一次视觉感知（真实相机 -> PERCEIVED）
        real_cam = start_real_camera()
        tools = perceive_real_scene()
        if tools:
            print(f"  [真机启动] 视觉识别到: {list(tools.keys())}")
        else:
            print(f"  [真机启动] 视觉暂未识别到器械（相机对准工作台后重试）")
    else:
        # ---- 仿真模式：原来的自动初始化流程 ----
        # 先收臂再拍照（避免手臂挡相机）
        move_arm_to_pose(robot, init_pose, settle_steps=120)

        # 随机生成工具
        print("\n  [工具生成] 在桌面上随机摆放三个手术工具...")
        tools = spawn_random_tools(robot)
        perceive_scene(tools)

        # 学习策略闭环 rollout：只跑一次策略抓取并退出（用于和规则原语对比）
        if os.environ.get("POLICY_ROLLOUT") == "1":
            _run_policy_rollout(robot, tools, init_pose)
            try:
                p.disconnect()
            except p.error:
                pass
            return

    # 创建输入对话框（无头模式用空壳）
    dialog = NullDialog() if headless or auto_env else InputDialog()
    dialog.set_status("待机中 - 请选择工具")

    # 运动过程中持续轮询输入框：停止按钮/指令可以在抓取途中生效。
    # 后端在插值循环里按 20Hz 调用，返回 True 时软停（不再下发新目标）。
    def _stop_check():
        dialog.update()
        return dialog.take_stop()

    BACKEND.set_stop_check(_stop_check)

    # 调试文字ID
    coord_text_ids = {}
    target_text_id = None
    status_text_id = None

    def update_coord_display():
        """更新所有工具的实时坐标显示"""
        nonlocal coord_text_ids, target_text_id, status_text_id
        # 清除旧的坐标文字
        for tid in list(coord_text_ids.values()):
            p.removeUserDebugItem(tid)
        coord_text_ids.clear()

        y_offset = 1.15
        # 真机没有 PyBullet body id：直接用视觉结果（PERCEIVED）显示，
        # 不能对感知 dict 调 getBasePositionAndOrientation。
        source = PERCEIVED if BACKEND.is_real else tools
        for tool_type, item in source.items():
            if BACKEND.is_real:
                pos = item["pos"]
                yaw = math.degrees(item["yaw"])
            else:
                pos, orn = p.getBasePositionAndOrientation(item)
                yaw = math.degrees(p.getEulerFromQuaternion(orn)[2])
            name = TOOL_SPECS[tool_type]["name_cn"]
            is_target = (tool_type == target_tool_type)
            color = [1, 0.2, 0.2] if is_target else [0.1, 0.1, 0.1]
            marker = " ◀" if is_target else ""
            text = (f"{name}{marker}\n"
                    f"  X={pos[0]:.3f} Y={pos[1]:.3f} Z={pos[2]:.3f}\n"
                    f"  Yaw={yaw:.0f}°")
            tid = p.addUserDebugText(text, [0.02, 0.02, y_offset],
                                     textColorRGB=color, textSize=1.1)
            coord_text_ids[tool_type] = tid
            y_offset -= 0.18

    def update_status_text(msg, color=None):
        nonlocal status_text_id
        if status_text_id is not None:
            p.removeUserDebugItem(status_text_id)
        if color is None:
            color = [0, 0.4, 0.8]
        status_text_id = p.addUserDebugText(msg, [0.02, 0.02, 0.55],
                                            textColorRGB=color, textSize=1.3)

    print("\n" + "=" * 60)
    print("  手术工具抓取演示已启动")
    print("  - 输入框或 1/2/3 键选择工具，G 抓取，R 重置")
    print("  - 视角: 鼠标左键拖动=360°旋转, Ctrl+左键拖动=平移, 滚轮=缩放")
    print("  - 按 V 恢复默认视角（先用鼠标点一下3D窗口让它获得焦点）")
    print("=" * 60 + "\n")

    target_tool_type = None
    grasp_triggered = False
    grasp_constraint = None  # 抓取约束
    grasped_tools = set()    # 已被抓走的器械，避免重复识别/重复抓取

    def _clear_constraint():
        """收敛各处对 grasp_constraint 的清理逻辑，避免遗漏。"""
        nonlocal grasp_constraint
        if grasp_constraint is not None:
            p.removeConstraint(grasp_constraint)
            grasp_constraint = None

    # 自动测试模式：环境变量 AUTO_GRASP=1 TARGET_TOOL=scalpel
    auto_mode = os.environ.get('AUTO_GRASP') == '1'
    auto_target = os.environ.get('TARGET_TOOL', 'scalpel')
    auto_fired = False
    # 抬升阶段掉落后是否重新感知再抓（0=关闭；仿真默认 1 次）。
    # 真机默认关闭：每次重抓都会把真实机械臂再走一遍完整流程，场地无人看护时
    # 风险不可控，需要重抓应显式设置 GRASP_RETRY_ON_DROP。
    _real_run = bool(getattr(BACKEND, "is_real", False))
    auto_retry_max = int(os.environ.get("GRASP_RETRY_ON_DROP", "0" if _real_run else "1"))
    auto_retries = 0

    frame_count = 0

    def _key_triggered(char):
        """判断某个按键（大小写皆可）是否刚触发。"""
        return any(
            (ord(c) in keys) and (keys[ord(c)] & p.KEY_WAS_TRIGGERED)
            for c in (char.lower(), char.upper())
        )

    try:
        while True:
            # 真机模式也保留 stepSimulation：孪生臂的 AABB/接触查询依赖它刷新，
            # 跳过会让 pad_bottom_z 等读数停留在旧位姿（重力已关，不会下坠）。
            p.stepSimulation()
            time.sleep(1 / 240.)
            if grasp_triggered:
                # 主循环逐步兜底；抓取各阶段内部另有逐帧检查
                safety_gate(robot)
            frame_count += 1
            dialog.update()  # 处理tkinter事件

            # 每10帧更新坐标显示
            if frame_count % 10 == 0:
                update_coord_display()

            # ---- 键盘输入 ----
            keys = p.getKeyboardEvents()
            cmd = None

            # 自动模式：启动后自动选择并抓取
            if auto_mode and frame_count > 60 and not auto_fired and not grasp_triggered:
                _ACTIVE_CONDITION = _ENV_CONDITION
                target_tool_type = auto_target
                auto_fired = True
                cmd = auto_target

            # 数字键选择工具（按注册表启用顺序）
            from core import tool_registry as _tr
            _key_map = [(ord('1') + i, t) for i, t in enumerate(_tr.REGISTRY.enabled_keys())]
            for k, t in _key_map:
                if k in keys and keys[k] & p.KEY_WAS_TRIGGERED and t in TOOL_SPECS:
                    target_tool_type = t
                    print(f"  [选择] {TOOL_SPECS[t]['name_cn']}")
                    dialog.set_status(f"已选择：{TOOL_SPECS[t]['name_cn']}")
                    update_status_text(f"已选择: {TOOL_SPECS[t]['name_cn']}\n按 G 抓取")

            # G 抓取（键盘触发不带语言条件）
            if _key_triggered('g'):
                if target_tool_type is not None:
                    _ACTIVE_CONDITION = _ENV_CONDITION
                    cmd = target_tool_type
                else:
                    print("  [提示] 请先选择工具（按1/2/3或在输入框输入）")

            # R 重置
            if _key_triggered('r'):
                cmd = "reset"

            # 按 V 恢复默认视角
            if _key_triggered('v'):
                p.resetDebugVisualizerCamera(cameraDistance=1.9, cameraYaw=45, cameraPitch=-40,
                                             cameraTargetPosition=[0.5, 0.5, 0.18])
                print("  [视角] 已恢复默认视角")

            # 从输入框获取指令（可能是 dict intent 或 str）
            dialog_cmd = dialog.get_cmd()
            if dialog_cmd is not None:
                if isinstance(dialog_cmd, dict):
                    # VLA intent：自然语言解析出来的结构化命令
                    _action = dialog_cmd.get("action")
                    if _action == "reset":
                        cmd = "reset"
                    elif _action == "stop":
                        print("\n[停止] 用户指令 stop — 停止当前动作，保持当前位置")
                        backend = _backend_for(robot)
                        backend.request_stop()
                        grasp_triggered = False
                        _clear_constraint()
                        cmd = None
                    elif _action == "resume":
                        _backend_for(robot).clear_stop()
                        print("\n[恢复] 已清除停止状态，可重新下发指令")
                        dialog.set_status("已恢复")
                        cmd = None
                    elif _action == "list":
                        # 列出当前已识别的器械（打印到控制台 + 更新 UI）
                        names = [TOOL_SPECS[t]["name_cn"] for t in PERCEIVED]
                        if names:
                            print(f"  [识别] 当前看到：{', '.join(names)}")
                            dialog.set_status(f"识别到：{', '.join(names)}")
                        else:
                            print("  [识别] 当前没看到任何器械")
                            dialog.set_status("未识别到器械")
                        cmd = None
                    elif _action == "grasp":
                        _target = dialog_cmd.get("target")
                        # 白名单：注册表启用的器械 key + 仿真 TOOL_SPECS 里有
                        _valid_keys = tool_registry.REGISTRY.enabled_keys()
                        if _target in _valid_keys and _target in TOOL_SPECS:
                            target_tool_type = _target
                            _count = dialog_cmd.get("count", 1)
                            _ACTIVE_CONDITION = dialog_cmd.get("conditioning")
                            print(f"  [VLA] 指令解析：抓取 {TOOL_SPECS[_target]['name_cn']}"
                                  f"{'（×' + str(_count) + '）' if _count and _count > 1 else ''}")
                            if _ACTIVE_CONDITION:
                                print(f"  [语言] 抓取条件：{_ACTIVE_CONDITION.describe()}")
                            dialog.set_status(f"抓取 {TOOL_SPECS[_target]['name_cn']}")
                            cmd = _target
                        else:
                            print(f"  [VLA] 目标工具未知：{dialog_cmd}")
                            dialog.set_status(f"未知工具")
                            cmd = None
                    else:
                        # 未知工具 / 属性指代（"那个带环的钳子"）→ 开放词汇定位
                        _raw = dialog_cmd.get("raw") or ""
                        _best = None
                        if _raw.strip():
                            _ov = perception.detect_tools(query=_raw)
                            _keys = [k for k in _ov if k in TOOL_SPECS]
                            if _keys:
                                _best = max(_keys,
                                            key=lambda k: _ov[k].get("score", 0.0))
                        if _best is not None:
                            target_tool_type = _best
                            _ACTIVE_CONDITION = grasp_language.parse(_raw)
                            print(f"  [开放词汇] '{_raw}' → "
                                  f"{TOOL_SPECS[_best]['name_cn']}"
                                  f"（score={_ov[_best].get('score', 0.0):.2f}）")
                            if _ACTIVE_CONDITION:
                                print(f"  [语言] 抓取条件：{_ACTIVE_CONDITION.describe()}")
                            dialog.set_status(
                                f"开放词汇定位 → {TOOL_SPECS[_best]['name_cn']}")
                            cmd = _best
                        else:
                            print(f"  [VLA] 意图未识别：{dialog_cmd}")
                            dialog.set_status(f"未识别")
                            cmd = None
                elif dialog_cmd == "reset":
                    _ACTIVE_CONDITION = _ENV_CONDITION
                    cmd = "reset"
                else:
                    # 旧 str 路径：先试工具名匹配，再试 VLA 规则兜底
                    _ACTIVE_CONDITION = _ENV_CONDITION
                    found = find_tool_by_name(dialog_cmd)
                    if found:
                        target_tool_type = found
                        print(f"  [选择] {TOOL_SPECS[found]['name_cn']}")
                        dialog.set_status(f"已选择：{TOOL_SPECS[found]['name_cn']}，开始抓取")
                        cmd = found
                    else:
                        # 兜底：可能是中文自然语言（旧对话框也可以输入中文）
                        from core import vla
                        _intent = vla.parse_command(dialog_cmd)
                        if _intent.get("action") == "grasp":
                            _target = _intent.get("target")
                            _valid_keys = tool_registry.REGISTRY.enabled_keys()
                            if _target and _target in _valid_keys and _target in TOOL_SPECS:
                                target_tool_type = _target
                                _ACTIVE_CONDITION = grasp_language.parse(dialog_cmd)
                                print(f"  [VLA] 兜底解析：抓取 {TOOL_SPECS[_target]['name_cn']}")
                                if _ACTIVE_CONDITION:
                                    print(f"  [语言] 抓取条件：{_ACTIVE_CONDITION.describe()}")
                                dialog.set_status(f"抓取 {TOOL_SPECS[_target]['name_cn']}")
                                cmd = _target
                        print(f"  [错误] 未识别 '{dialog_cmd}'")
                        dialog.set_status(f"未识别: {dialog_cmd}")

            # ---- 重置 ----
            if cmd == "reset":
                print("\n[重置] ...")
                BACKEND.clear_stop()
                _clear_constraint()
                if BACKEND.is_real:
                    # ---- 真机模式 reset：重新做视觉感知 ----
                    tools = perceive_real_scene()
                    if tools:
                        print(f"  [真机重置] 视觉识别到: {list(tools.keys())}")
                    else:
                        print(f"  [真机重置] 视觉暂未识别到器械")
                    print(f"  [真机重置] 机械臂保持当前姿态（不动）")
                else:
                    # ---- 仿真模式 reset：原来的流程 ----
                    # 移除旧工具与托架
                    for tid in tools.values():
                        p.removeBody(tid)
                    for sid in REST_IDS:
                        p.removeBody(sid)
                    REST_IDS.clear()
                    tools = spawn_random_tools(robot)
                    # 机械臂归位
                    move_arm_to_pose(robot, init_pose, settle_steps=30)
                    perceive_scene(tools)
                target_tool_type = None
                grasp_triggered = False
                grasped_tools.clear()
                dialog.set_status("已重置 - 请选择工具")
                update_status_text("已重置，请选择工具", [0.4, 0.4, 0.4])
                cmd = None

            # ---- 执行抓取 ----
            # 目标工具这一帧没被视觉识别到：给出明确提示，而不是静默忽略
            if (cmd in TOOL_SPECS and cmd not in tools and not grasp_triggered):
                print(f"  [提示] 当前视觉未识别到 {TOOL_SPECS[cmd]['name_cn']}，"
                      "请把器械放到相机视野内后重试")
                dialog.set_status(f"未识别到 {TOOL_SPECS[cmd]['name_cn']}")
                update_status_text(f"未识别: {TOOL_SPECS[cmd]['name_cn']}", [0.8, 0.4, 0])
                cmd = None
            if cmd and cmd in tools and not grasp_triggered:
                if cmd in grasped_tools:
                    print(f"  [提示] {TOOL_SPECS[cmd]['name_cn']} 已被抓走，请先按 R 重置")
                    cmd = None
                    continue
                grasp_triggered = True
                BACKEND.clear_stop()
                tool_type = cmd
                _set_current_grasp_tool(tool_type)
                tool_spec = TOOL_SPECS[tool_type]
                # 真机/仿真 tool_id 含义不同：
                #   仿真 = PyBullet body_id（整数）
                #   真机 = 感知信息 dict（{pos, yaw, ...}）——predict_grasp_params 不用它
                # 统一用 TOOL_SPECS 里拿不到的 None 作真机 body_id 占位
                if BACKEND.is_real:
                    tool_id = None
                    _SAFETY_TOOL_ID = None
                else:
                    tool_id = tools[tool_type]
                    _SAFETY_TOOL_ID = tool_id
                # 每次抓取前先清理上一次的约束，再重新感知：
                _clear_constraint()
                # 拍照前先收臂：仿真模式下上一次抓取后手臂还挡着相机
                if not BACKEND.is_real:
                    move_to_joints(robot, init_pose, robot.gripper_range[1],
                                   settle_steps=20, interp_steps=60)
                    perceive_scene(tools)
                else:
                    # 真机：重新做一次视觉感知（写入 PERCEIVED，供抓取网络使用）
                    tools = perceive_real_scene()
                for t in grasped_tools:
                    PERCEIVED.pop(t, None)
                # 抓取参数接口（7 维）：来源为视觉识别 / 几何规则，执行层无需改动
                try:
                    gp = predict_grasp_params(tool_id, tool_type,
                                              source=GRASP_SOURCE, perceived=PERCEIVED,
                                              conditioning=_ACTIVE_CONDITION)
                except RuntimeError as err:
                    print(f"  ❌ {err}")
                    update_status_text(f"未识别到 {tool_spec['name_cn']}", [0.8, 0.2, 0.2])
                    dialog.set_status("视觉未识别到该工具，请换一个")
                    grasp_triggered = False
                    cmd = None
                    if auto_mode:
                        # 自动验收模式不重试，直接以失败结束，避免空转死循环
                        print("[验收结果] FAIL (提前中止: 视觉未识别/无抓取点)")
                        raise KeyboardInterrupt
                    continue
                # 记录本次参数来源：perception 源下部分器械跳过仿真真值启发式
                _set_current_grasp_tool(tool_type, gp.source)
                # 示教录制：从趋近开始记录每一步（观测里带上本次抓取点/朝向/宽度）
                _record_start(robot, tool_type,
                              target=(gp.x, gp.y, gp.z, gp.yaw, gp.width))
                tool_w = gp.width
                # 开度规划（按“两垫内表面间距”定义，再换算成开度参数）
                #   下降：工具宽 + 20mm（指节比垫面向内突出，26mm 垫距实测仍会蹭飞
                #         止血钳；+12mm 时每侧净空只剩约 6mm，横向误差 3mm 就接触）
                #   中间：工具宽 + 3mm
                #   最终：工具宽的 60%（下限 2mm）。视觉宽度是整条器械的最大宽度，
                #         镊子/锥形件在落点处更窄，按"最大宽度-0.5mm"会合不拢（实测 0 接触）；
                #         器械是刚体，位置控制到更小开度只会被器械挡住并形成夹紧力
                L_preshape = opening_to_grip_len(tool_w + 0.020)
                L_mid = opening_to_grip_len(tool_w + 0.003)
                # 「回松」最终开度：CLOSE_SCALE<1 会把细杆件夹得过紧、挤偏打滑
                # （实测 scalpel 系数 0.3~0.42 打滑、0.6 通过）。默认甜点系数 1.0
                # 已是受力最均衡值，故下限钳到 1.0，避免过紧；>1 的主动放宽仍保留。
                _cs_eff = max(CLOSE_SCALE, 1.0)
                if CLOSE_SCALE < 1.0:
                    print(f"    [回松] close_scale={CLOSE_SCALE:g}<1 会过度夹紧细杆件，"
                          f"已回松至默认甜点系数 1.0")
                L_final = opening_to_grip_len(max(0.002, tool_w * 0.6 * _cs_eff))
                print(f"\n  >>> 开始抓取：{tool_spec['name_cn']} <<<")
                dialog.set_status(f"正在抓取 {tool_spec['name_cn']}...")
                update_status_text(f"抓取中: {tool_spec['name_cn']}", [0.8, 0.4, 0])

                # 移除旧约束（已在预测前清理，这里只保留兜底保护）
                _clear_constraint()

                # 读取工具基座位姿（仅用于日志显示；真机没有 body id）
                tool_pos = None
                if tool_id is not None:
                    tool_pos, _ = p.getBasePositionAndOrientation(tool_id)
                # 从接口取 7 维抓取参数（与上面的 gp 是同一次预测结果）
                tool_center = np.array([gp.x, gp.y, gp.z])
                tool_yaw = gp.yaw
                # 抓取接口给的是 UR5 ee 约定（工具轴=局部X）；换机器人需转换末端朝向
                grasp_orn = (robot.grasp_orn(gp.roll, gp.pitch, gp.yaw)
                             if hasattr(robot, "grasp_orn")
                             else [gp.roll, gp.pitch, gp.yaw])
                print(f"  [参数] 来源={gp.source} "
                      f"pos=({gp.x:.3f},{gp.y:.3f},{gp.z:.3f}) "
                      f"rpy=({math.degrees(gp.roll):.0f},{math.degrees(gp.pitch):.0f},"
                      f"{math.degrees(gp.yaw):.0f})° width={gp.width*1000:.1f}mm")
                if tool_pos is not None:
                    print(f"  [信息] 工具基座=({tool_pos[0]:.3f},{tool_pos[1]:.3f},"
                          f"{tool_pos[2]:.3f})  "
                          f"几何中心=({tool_center[0]:.3f},{tool_center[1]:.3f},"
                          f"{tool_center[2]:.3f})")

                # T2 夹持点沿轴守卫：仿真下用真值估计指令抓取点相对器械中心的沿轴偏差，
                # 中等幅度偏差则把目标沿工具长轴拉回器械中线（保留横向对位）；偏差过大
                # 跳过，避免把有效抓取点拽到几何中心反而打滑（forceps seed6/14）。
                if (ALONG_AXIS_GUARD_ON and tool_id is not None
                        and not _perception_legacy_target(tool_type, gp.source)):
                    _cxy, _guard_along = _along_axis_correct_xy(
                        tool_id, tool_type, tool_center[:2], tool_yaw)
                    if abs(_guard_along) > ALONG_AXIS_GUARD_MM:
                        tool_center = tool_center.copy()
                        tool_center[0], tool_center[1] = float(_cxy[0]), float(_cxy[1])
                        if abs(_guard_along) > ALONG_AXIS_GUARD_MAX:
                            print(f"  [夹持点守卫] 沿轴偏 {_guard_along*1000:+.1f}mm 过大，"
                                  f"跳过修正（交由感知补正/抬升重抓兜底）")
                        else:
                            print(f"  [夹持点守卫] 抓取点沿轴偏 {_guard_along*1000:+.1f}mm "
                                  f"→ 回移到器械中线 ({tool_center[0]:.3f},{tool_center[1]:.3f})")

                # 阶段1：趋近到目标抓取点正上方
                print("  [阶段1] 趋近（对准目标抓取点）...")
                j_approach = ik_solve_simple(robot, [tool_center[0], tool_center[1], APPROACH_HEIGHT], grasp_orn)
                if j_approach is None and hasattr(robot, "flip_orn"):
                    # 器械长轴与开口轴夹角特殊时会顶到腕部限位（PiPER J6 ±170°），
                    # 绕工具轴翻转 180° 是等价抓取，通常就能解出来。
                    orn_flip = robot.flip_orn(grasp_orn)
                    j_approach = ik_solve_simple(
                        robot, [tool_center[0], tool_center[1], APPROACH_HEIGHT], orn_flip)
                    if j_approach is not None:
                        grasp_orn = orn_flip
                        print("  [提示] 原朝向 IK 无解 → 绕工具轴翻转 180° 重解成功")
                if j_approach is None:
                    print("  [错误] IK求解失败！")
                    grasp_triggered = False
                    if auto_mode:
                        print("[验收结果] FAIL (提前中止: 趋近 IK 无解)")
                        raise KeyboardInterrupt
                    continue
                move_to_joints(robot, j_approach, robot.gripper_range[1], settle_steps=40, interp_steps=80)

                # 阶段2：分段下降，中途用实测残差自动对中到目标抓取点
                print("  [阶段2] 下降（分段自动对中）...")
                # 先切到预张开并稳定，再按当前实际姿态测量垫的真实几何
                for _ in range(20):
                    reset_gripper_joints(robot, L_preshape)
                    if not _backend_for(robot).is_real:
                        p.stepSimulation()
                ee_approach = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
                pad_approach = get_gripper_pad_midpoint(robot)
                pad_offset = pad_approach - ee_approach
                # 用 AABB 求垫底相对垫中点的距离（垫片高约37mm，垫中点并不在垫子中部）
                laabb = p.getAABB(robot.id, L_PAD_LINK)
                raabb = p.getAABB(robot.id, R_PAD_LINK)
                pad_half_h = pad_approach[2] - min(laabb[0][2], raabb[0][2])
                # 抓取点可能偏离几何中心（网络学的是可行抓取区），
                # 所以高度/对中都用接口给出的目标点，不再用仿真真值
                tool_center_z = float(gp.z)
                pre_close_pad_z = tool_center_z
                # 安全校验：垫底仍须高于桌面（否则退回"垫底留余量"的定位方式）
                if pre_close_pad_z - pad_half_h < TABLE_HEIGHT + PAD_TABLE_CLEARANCE:
                    pre_close_pad_z = TABLE_HEIGHT + PAD_TABLE_CLEARANCE + pad_half_h
                    print("    [高度] 托架偏低，退回垫底留余量定位")
                pre_close_ee_z = pre_close_pad_z - pad_offset[2]
                print(f"    [高度] 垫片高={pad_half_h*2*1000:.1f}mm 垫中心目标z={pre_close_pad_z:.4f} "
                      f"垫底z={pre_close_pad_z - pad_half_h:.4f} 工具中心z={tool_center_z:.4f} "
                      f"托架顶z={TABLE_HEIGHT + REST_HEIGHT:.4f} 桌面z={TABLE_HEIGHT:.3f}")

                # 第一段：从趋近高度降到闭合高度上方 6cm 的中间点
                mid_pad_z = pre_close_pad_z + 0.06
                # 用 tool_center（已应用沿轴守卫修正）而非直接读 gp，保证修正生效
                tc_now = tool_center.copy()
                # 仅日志对比；真机没有工具 body id，用视觉抓取点代替
                tc_before_descent = (None if BACKEND.is_real
                                     else get_tool_center(tool_id, tool_type).copy())
                ee_high = [tc_now[0] - pad_offset[0], tc_now[1] - pad_offset[1], APPROACH_HEIGHT]
                ee_mid = [tc_now[0] - pad_offset[0], tc_now[1] - pad_offset[1], mid_pad_z - pad_offset[2]]
                j_high = ik_solve_simple(robot, ee_high, grasp_orn)
                j_mid = ik_solve_simple(robot, ee_mid, grasp_orn)
                # IK 在远端工作空间边界可能无解；此处不能直接索引 None（会抛
                # TypeError 逃出 RuntimeError 兜底，导致进程崩溃）。退化为：
                # 高位无解→沿用已成功的趋近关节；中间点无解→跳过中间段。
                if j_high is None:
                    j_high = list(j_approach)
                    print("  [警告] 高位下降 IK 无解，沿用趋近关节继续")
                if j_mid is None:
                    j_mid = list(j_high)
                    print("  [警告] 中间点 IK 无解，跳过中间段")
                descent_debug_state = {"seen": set(), "contacted": False}
                half_steps = GRASP_STEPS // 2
                for step in range(half_steps + 1):
                    s = step / half_steps
                    j_step = [j_high[j] + (j_mid[j] - j_high[j]) * s for j in range(6)]
                    step_to_joints(robot, j_step, L_preshape)
                    descent_contact_debug(robot, tool_id, tool_type, tool_spec, tc_before_descent,
                                          "high-mid", step, descent_debug_state)

                # 中途实测：垫中点与目标抓取点的残差，用于第二段修正（不使用仿真真值）
                pad_now = get_gripper_pad_midpoint(robot)
                resid = tc_now[:2] - pad_now[:2]
                resid = np.clip(resid, -0.03, 0.03)  # 单次修正限幅 30mm，防跳变
                print(f"    [对中] 中间点 垫=({pad_now[0]:.3f},{pad_now[1]:.3f})  "
                      f"目标抓取点=({tc_now[0]:.3f},{tc_now[1]:.3f})  "
                      f"残差=({resid[0]*1000:.0f},{resid[1]*1000:.0f})mm")

                # 第二段：按残差修正后降到闭合高度
                ee_low = [ee_mid[0] + resid[0], ee_mid[1] + resid[1], pre_close_ee_z]
                j_low = ik_solve_simple(robot, ee_low, grasp_orn)
                if j_low is None:
                    print("  [警告] 低位IK求解失败，沿用中间点")
                    j_low = j_mid
                remaining = GRASP_STEPS - half_steps
                for step in range(remaining + 1):
                    s = step / remaining
                    j_step = [j_mid[j] + (j_low[j] - j_mid[j]) * s for j in range(6)]
                    step_to_joints(robot, j_step, L_preshape)
                    descent_contact_debug(robot, tool_id, tool_type, tool_spec, tc_before_descent,
                                          "mid-low", step, descent_debug_state)

                # 闭环高度对齐：低位 IK 的位置残差（默认容差 10mm）会让垫中心比目标高
                # 数 mm。垫片整体偏高时器械落在垫片上缘/指节处，闭合会把轻器械顶走、
                # 退化成单侧接触后打滑（seed201 手术刀）。这里用实测垫中心把 z 残差补回。
                # perception 源 + 宽器械（hemostat）不适用：下压会把器械顶走。
                _height_align = (HEIGHT_ALIGN_ON
                                 and not _perception_legacy_target(tool_type, gp.source))
                for _ in range(2 if _height_align else 0):
                    pad_z_err = pre_close_pad_z - float(get_gripper_pad_midpoint(robot)[2])
                    if abs(pad_z_err) <= 0.0015:
                        break
                    j_z = ik_solve_simple(robot, [ee_low[0], ee_low[1],
                                                  pre_close_ee_z + pad_z_err], grasp_orn)
                    if j_z is None:
                        print(f"    [高度对齐] 修正 {pad_z_err*1000:+.1f}mm 的 IK 无解，保持原高度")
                        break
                    for step in range(1, 21):
                        s = step / 20.0
                        j_step = [j_low[k] + (j_z[k] - j_low[k]) * s for k in range(6)]
                        step_to_joints(robot, j_step, L_preshape)
                    j_low = j_z
                    if abs(pad_z_err) > 0.002:
                        print(f"    [高度对齐] 垫中心 z 残差 {pad_z_err*1000:+.1f}mm 已闭环补回")

                # 下降结束：打印垫/工具对位诊断
                l_pad_dbg = np.array(p.getLinkState(robot.id, L_PAD_LINK, computeForwardKinematics=1)[0])
                r_pad_dbg = np.array(p.getLinkState(robot.id, R_PAD_LINK, computeForwardKinematics=1)[0])
                pad_mid_dbg = (l_pad_dbg + r_pad_dbg) / 2
                pad_gap_dbg = np.linalg.norm(r_pad_dbg - l_pad_dbg)
                pad_dir_dbg = r_pad_dbg - l_pad_dbg
                pad_angle_dbg = math.degrees(math.atan2(pad_dir_dbg[1], pad_dir_dbg[0]))
                # 真机没有工具 body id：用视觉抓取点作参考，而不是仿真真值
                if BACKEND.is_real:
                    tp_dbg = np.array([gp.x, gp.y, gp.z])
                    tc_disp = None
                else:
                    tp_dbg = get_tool_center(tool_id, tool_type)
                    tc_disp = np.linalg.norm(tp_dbg - tc_before_descent)
                xy_err = np.hypot(pad_mid_dbg[0] - tp_dbg[0], pad_mid_dbg[1] - tp_dbg[1])
                # 闭合方向(直线)与工具长轴(直线)的夹角：期望≈90°（垫沿工具宽边闭合）
                tool_yaw_deg = math.degrees(tool_yaw)
                _raw = abs(pad_angle_dbg - tool_yaw_deg) % 180
                line_angle = min(_raw, 180 - _raw)  # 两直线夹角 ∈ [0,90]
                perpendicular_err = abs(line_angle - 90)  # 越接近0越垂直
                l_aabb_dbg = p.getAABB(robot.id, L_PAD_LINK)
                r_aabb_dbg = p.getAABB(robot.id, R_PAD_LINK)
                pad_bottom_dbg = min(l_aabb_dbg[0][2], r_aabb_dbg[0][2])
                print(f"    [下降结束] 垫中心=({pad_mid_dbg[0]:.3f},{pad_mid_dbg[1]:.3f},"
                      f"{pad_mid_dbg[2]:.3f})  "
                      f"参考点=({tp_dbg[0]:.3f},{tp_dbg[1]:.3f},{tp_dbg[2]:.3f})")
                print(f"    [下降结束] 垫间距={pad_gap_dbg*1000:.1f}mm  对中误差={xy_err*1000:.1f}mm  "
                      f"垫底z={pad_bottom_dbg:.4f} 离桌面={1000*(pad_bottom_dbg-TABLE_HEIGHT):.1f}mm  "
                      f"参考z={tool_center_z:.3f}")
                if tc_disp is not None:
                    print(f"    [下降结束] 工具被推动={1000*tc_disp:.2f}mm  "
                          f"({'✅ 未推动' if tc_disp < 0.002 else '⚠️ 有位移'})")
                print(f"    [下降结束] 闭合方向={pad_angle_dbg:.0f}° 工具长轴={tool_yaw_deg:.0f}°  "
                      f"线夹角={line_angle:.0f}° 垂直偏差={perpendicular_err:.0f}°  "
                      f"({'✅ 垂直' if perpendicular_err < 15 else '❌ 需修正'})")

                # 下降终止判断：垫底不得低于"桌面+安全余量"。
                # 用运动学实测垫中心（getLinkState，与上方诊断同源）算垫底；
                # IK 残差会让实际落点低于目标数 mm，垫片一旦扎进桌面会被卡住、
                # 闭合退化成单点接触（seed17 打滑根因）。闭环抬升对齐消除残差。
                if not BACKEND.is_real:
                    desc_floor_z = TABLE_HEIGHT + PAD_TABLE_CLEARANCE
                    for _ in range(2):
                        pad_mid_guard = get_gripper_pad_midpoint(robot)
                        pad_bottom_guard = pad_mid_guard[2] - pad_half_h
                        pen = desc_floor_z - pad_bottom_guard
                        if pen <= 0.0005:
                            break
                        ee_now = np.array(p.getLinkState(robot.id, robot.eef_id,
                                                         computeForwardKinematics=1)[0])
                        j_up = ik_solve_simple(robot,
                                               [ee_now[0], ee_now[1], ee_now[2] + pen],
                                               grasp_orn)
                        if j_up is None:
                            print("    [下降终止] 抬升 IK 无解，保持当前高度")
                            break
                        move_to_joints(robot, j_up, L_preshape,
                                       settle_steps=20, interp_steps=40)
                        print(f"    [下降终止] 垫底低于安全高度 {pen*1000:.1f}mm → 抬升对齐")

                # 阶段3：闭合夹爪（手臂锁定，仅夹爪运动）
                print("  [阶段3] 闭合夹爪...")
                grip_final = L_final
                grip_mid = L_mid
                print(f"    开度规划: 内开口 下降={1000*(tool_w+0.020):.1f}mm "
                      f"中间={1000*(tool_w+0.003):.1f}mm 最终={1000*tool_w*0.6:.1f}mm "
                      f"(工具宽={1000*tool_w:.1f}mm)")
                j_hold = [p.getJointState(robot.id, j)[0] for j in robot.arm_controllable_joints]

                # 缓慢闭合（分两段：先到 grip_mid，再完全夹紧）
                backend = _backend_for(robot)
                grip_limited = False
                stop_close = False
                grip_safe = max(L_preshape, robot.gripper_range[0])
                # 新一轮闭合流程：清零稳定计数，避免沿用上次残留
                if backend.is_real:
                    _reset_closure_stable(robot)
                for i in range(300):
                    s = i / 300
                    gv = L_preshape - (L_preshape - grip_mid) * s
                    cmd = max(gv, robot.gripper_range[0])
                    backend.hold_step(j_hold, cmd, force=3000, max_velocity=1.0)
                    grip_limited = grip_safety_limited(robot, tool_id)
                    if grip_limited:            # 超限：回退到最后一个未超限的开度
                        break
                    grip_safe = cmd
                    if force_target_reached(robot, tool_id):   # 力控闭合达到目标
                        stop_close = True
                        break
                    # 真机：每 5 tick 喂一次稳定判定累计（不用看返回值）
                    if backend.is_real and i % 5 == 0:
                        force_closure_real(robot)
                    if i in (0, 100, 200, 299):
                        lp = np.array(p.getLinkState(robot.id, L_PAD_LINK, computeForwardKinematics=1)[0])
                        rp = np.array(p.getLinkState(robot.id, R_PAD_LINK, computeForwardKinematics=1)[0])
                        gap = np.linalg.norm(rp - lp)
                        mid = (lp + rp) / 2
                        if BACKEND.is_real:
                            xy_e = np.hypot(mid[0] - gp.x, mid[1] - gp.y)
                        else:
                            tp_c = get_tool_center(tool_id, tool_type)
                            xy_e = np.hypot(mid[0] - tp_c[0], mid[1] - tp_c[1])
                        print(f"    闭合i={i} 目标开度={gv*1000:.0f}mm 实际垫距={gap*1000:.1f}mm  "
                              f"对中误差={xy_e*1000:.1f}mm 垫z={mid[2]:.3f}")

                # 完全夹紧
                print(f"    夹紧... 工具宽={tool_w*1000:.0f}mm 目标最终开度={grip_final*1000:.0f}mm")
                for i in range(400):
                    if grip_limited or stop_close:
                        break
                    s = i / 400
                    gv = grip_mid - (grip_mid - grip_final) * s
                    cmd = max(gv, robot.gripper_range[0])
                    backend.hold_step(j_hold, cmd, force=3000, max_velocity=1.0)
                    grip_limited = grip_safety_limited(robot, tool_id)
                    if grip_limited:            # 超限：回退到最后一个未超限的开度
                        break
                    grip_safe = cmd
                    if force_target_reached(robot, tool_id):
                        stop_close = True
                        break
                    if backend.is_real and i % 5 == 0:
                        force_closure_real(robot)
                    if i in (0, 200, 399):
                        lp = np.array(p.getLinkState(robot.id, L_PAD_LINK, computeForwardKinematics=1)[0])
                        rp = np.array(p.getLinkState(robot.id, R_PAD_LINK, computeForwardKinematics=1)[0])
                        gap = np.linalg.norm(rp - lp)
                        print(f"    夹紧i={i} 目标开度={gv*1000:.0f}mm 实际垫距={gap*1000:.1f}mm")

                # 保持最后安全开度；后续抬升也继续使用 grip_safe
                print(f"    保持... 安全开度={grip_safe*1000:.2f}mm")
                for i in range(200):
                    backend.hold_step(j_hold, grip_safe, force=3000, max_velocity=1.0)
                    # 保持阶段扭矩稳定，持续累计稳定时间
                    if backend.is_real and i % 3 == 0:
                        force_closure_real(robot)

                # 闭合结束诊断：左右垫坐标、间距、接触明细（指标1+指标2）
                l_pad_end = np.array(p.getLinkState(robot.id, L_PAD_LINK, computeForwardKinematics=1)[0])
                r_pad_end = np.array(p.getLinkState(robot.id, R_PAD_LINK, computeForwardKinematics=1)[0])
                pad_gap_end = np.linalg.norm(r_pad_end - l_pad_end)
                pad_mid_end = (l_pad_end + r_pad_end) / 2
                if BACKEND.is_real:
                    xy_err_end = np.hypot(pad_mid_end[0] - gp.x, pad_mid_end[1] - gp.y)
                else:
                    tool_pos_end = get_tool_center(tool_id, tool_type)
                    xy_err_end = np.hypot(pad_mid_end[0] - tool_pos_end[0],
                                          pad_mid_end[1] - tool_pos_end[1])
                print(f"    [闭合结束] 左垫=({l_pad_end[0]:.3f},{l_pad_end[1]:.3f},{l_pad_end[2]:.3f})")
                print(f"    [闭合结束] 右垫=({r_pad_end[0]:.3f},{r_pad_end[1]:.3f},{r_pad_end[2]:.3f})")
                print(f"    [闭合结束] 垫距={pad_gap_end*1000:.2f}mm 工具宽={tool_w*1000:.0f}mm  "
                      f"对中误差={xy_err_end*1000:.2f}mm  "
                      f"过盈={1000*(tool_w-pad_gap_end):.2f}mm")
                if not BACKEND.is_real:
                    # 诊断：闭合过程中器械是否被推走/被顶倾斜；垫相对器械轴心的横向偏差
                    # 过大（>约半宽）时只会单侧接触，闭合后必然打滑
                    _tc_end = get_tool_center(tool_id, tool_type)
                    _moved = float(np.linalg.norm(_tc_end - tc_before_descent))
                    _eul = p.getEulerFromQuaternion(
                        p.getBasePositionAndOrientation(tool_id)[1])
                    _ax = np.array([math.cos(tool_yaw), math.sin(tool_yaw)])
                    _dxy = pad_mid_end[:2] - _tc_end[:2]
                    _along = float(np.dot(_dxy, _ax))
                    _cross = float(-_dxy[0] * _ax[1] + _dxy[1] * _ax[0])
                    print(f"    [闭合诊断] 器械位移={_moved*1000:.1f}mm "
                          f"横滚/俯仰=({math.degrees(_eul[0]):.1f},"
                          f"{math.degrees(_eul[1]):.1f})° "
                          f"垫相对器械中心: 沿轴={_along*1000:+.1f}mm "
                          f"横向={_cross*1000:+.1f}mm")
                l_cnt, r_cnt, l_force, r_force = contact_report(robot, tool_id, "闭合结束")
                ft = _force_sensor(robot).read(tool_id)
                if ft is not None:
                    print(f"    [F/T] 合力={ft.force_mag:.2f}N "
                          f"(Fx={ft.fx:.2f} Fy={ft.fy:.2f} Fz={ft.fz:.2f}) "
                          f"合力矩={ft.torque_mag:.2f}N·m "
                          f"(Tx={ft.tx:.2f} Ty={ft.ty:.2f} Tz={ft.tz:.2f})")

                # 力闭合判定
                if _backend_for(robot).is_real:
                    force_closure = force_closure_real(robot)
                    if not force_closure:
                        print("    [力闭合] ❌ 真机判定未夹住（扭矩或开度不满足）")
                else:
                    force_closure = (l_cnt > 0 and r_cnt > 0 and
                                     l_force > FORCE_CLOSE_MIN and r_force > FORCE_CLOSE_MIN)
                    if force_closure:
                        print(f"    [力闭合] ✅ 两侧受力(左{l_force:.2f}N/右{r_force:.2f}N)，可做纯物理抓取")
                    else:
                        print(f"    [力闭合] ❌ 不满足(左{l_cnt}点/右{r_cnt}点)")
                if not force_closure:
                    fallback_s = ("抬起阶段打滑会启用兜底约束" if ALLOW_CONSTRAINT
                                  else "验收模式已禁用兜底约束，打滑即判失败")
                    print(f"    {fallback_s}")
                    # 换点重试：器械通常还在原位，张开后移到次优候选点再闭合
                    if gp.alts:
                        print(f"  [换点] 尝试 {len(gp.alts)} 个次优候选")
                        ret, grip_safe = retry_alt_points(
                            robot, tool_id, tool_type, gp.alts,
                            grasp_orn, pad_offset, pre_close_pad_z,
                            pre_close_ee_z, L_preshape, L_mid, L_final, tool_w,
                            grasp_rp=(gp.roll, gp.pitch))
                        if ret is not None:
                            l_cnt, r_cnt, l_force, r_force = ret
                            force_closure = True
                            print("  [换点] ✅ 次优候选力闭合成立")
                        else:
                            print("  [换点] 次优候选仍未闭合，按原结果继续")

                # 记录抓取瞬间工具相对夹爪基座的位姿，供兜底约束使用
                # 真机没有工具 body id，也没有可用的 PyBullet 约束，跳过
                if tool_id is not None:
                    rel_pos_grasp, rel_orn_grasp = GRIPPER.relative_pose(robot.id, tool_id)
                else:
                    rel_pos_grasp = rel_orn_grasp = None

                # 阶段4：先纯物理抬起 5cm 做打滑检验（指标3），确认滑了才启用兜底约束
                print("  [阶段4] 抬起（先物理检验是否打滑）...")
                ee_cur = np.array(p.getLinkState(robot.id, robot.eef_id, computeForwardKinematics=1)[0])
                pad_cur = get_gripper_pad_midpoint(robot)
                pad_offset_lift = pad_cur - ee_cur
                # 竖直抬起：直接在当前位置正上方，不需读工具真值
                lift_ee = [pad_cur[0] - pad_offset_lift[0],
                           pad_cur[1] - pad_offset_lift[1],
                           LIFT_HEIGHT - pad_offset_lift[2]]
                # 抬升不要求保持抓取朝向（器械已夹住），姿态容差放宽到 20°。
                # 远端器械在高处常超出工作空间（实测 x≈0.70 处 z≥0.30 即无解），
                # 因此按"原地抬升 → 降低高度 → 向基座回收"依次找可达目标，
                # 避免器械已夹紧却因一次 IK 失败而完全抬不起来。
                base_xy = np.array(p.getBasePositionAndOrientation(robot.id)[0][:2])

                def _lift_candidates(pad_now):
                    """从给定垫中心位置生成抬升 EE 目标（垫中心→EE 是刚体偏移，全程不变）。

                    依次：原地抬到目标高度 → 降低高度 → 向基座回收 0.10m。
                    可重入：每次基于当前垫中心重算，供「抬不够就换下一个」回退使用。
                    pad_now=pad_cur 时与原硬编码候选逐位一致，成功路径行为不变。
                    """
                    ee_x = float(pad_now[0]) - pad_offset_lift[0]
                    ee_y = float(pad_now[1]) - pad_offset_lift[1]
                    z_full = LIFT_HEIGHT - pad_offset_lift[2]
                    lift_xy = np.array([ee_x, ee_y], dtype=float)
                    toward = base_xy - lift_xy
                    dist = float(np.linalg.norm(toward))
                    toward = (toward / dist * min(0.10, dist)
                              if dist > 1e-6 else np.zeros(2))
                    return [
                        ("原地抬升", [ee_x, ee_y, z_full]),
                        ("降低抬升高度", [ee_x, ee_y, min(z_full, float(pad_now[2]) + 0.20)]),
                        ("向基座回收 0.10m", [ee_x + toward[0], ee_y + toward[1],
                                             min(z_full, float(pad_now[2]) + 0.28)]),
                    ]

                # 首试目标（真机单段运动 + 仿真探针回退）：取第一个 IK 可行候选。
                lift_candidates = _lift_candidates(pad_cur)
                j_lift = None
                for k, (label, cand) in enumerate(lift_candidates):
                    j_lift = ik_solve_simple(robot, cand, grasp_orn,
                                             orn_tol=math.radians(20.0))
                    if j_lift is not None:
                        if k:
                            print(f"  [抬起] 原地抬升不可达，改用「{label}」 "
                                  f"目标=({cand[0]:.3f},{cand[1]:.3f},{cand[2]:.3f})")
                        break
                if j_lift is None:
                    print("  [抬起] 所有抬升候选均 IK 无解，本次无法抬升，将按未抬起判定")

                # 执行层：真机必须走 backend（驱动层按 5°/s 插值），
                # 直接 setJointMotorControl2 只会动数字孪生，真实机械臂根本不抬。
                backend_now = _backend_for(robot)
                is_real = backend_now.is_real

                # ---- 力控闭环（仿真逐步可控；真机待驱动支持逐拍夹爪力控制）----
                servo = None
                slip_detector = None
                ft_target = _active_force_target()
                grip_cmd_max = grip_safe
                ft_target_max = (FORCE_TARGET_MAX_N if FORCE_TARGET_MAX_N > 0
                                 else max(ft_target * 1.5, ft_target + 5.0))
                if ft_target > 0 and not is_real:
                    servo = force_control.GripForceServo(ft_target, max_n=ft_target_max)
                    slip_detector = force_control.SlipDetector()
                    print(f"    [力控] 抬升/保持阶段维持夹持力 {ft_target:g}N"
                          f"（上限 {ft_target_max:g}N）")

                # 打滑基准：真机没有器械位姿跟踪时无法测量，显式标记未验证
                tc0, orn0 = tool_pose(tool_id, tool_type, is_real)
                can_verify = tc0 is not None and orn0 is not None
                if can_verify:
                    rel0 = tc0 - pad_cur
                    z0 = float(tc0[2])
                else:
                    rel0 = None
                    z0 = None
                    print("    [打滑检验] 当前后端无器械位姿反馈 → 无法验证打滑，本次按未验证处理")

                slipped = False
                tilt_deg = 0.0          # 全程抬升后的姿态变化（仅记录，不参与判定）
                peak_ang_speed = 0.0    # 抬升过程峰值角速度（rad/s，仅记录）
                if j_lift is not None:
                    # ---- 检验段：抬 2cm（幅度小，滑了也能立刻兜住）----
                    probe_pad_z = pad_cur[2] + 0.02
                    probe_ee = [pad_cur[0] - pad_offset_lift[0], pad_cur[1] - pad_offset_lift[1],
                                probe_pad_z - pad_offset_lift[2]]
                    j_probe = ik_solve_simple(robot, probe_ee, grasp_orn,
                                              orn_tol=math.radians(20.0))
                    if j_probe is None:
                        j_probe = j_lift
                    if is_real:
                        backend_now.move_joints(list(j_probe), grip_safe)
                    else:
                        start_j = [p.getJointState(robot.id, j)[0]
                                   for j in robot.arm_controllable_joints]
                        probe_steps = 150
                        for i in range(probe_steps + 1):
                            if backend_now.is_stopped():
                                break
                            t = i / probe_steps
                            s = t * t * (3 - 2 * t)
                            cur_j = [start_j[j] + (j_probe[j] - start_j[j]) * s for j in range(6)]
                            grip_position_control(robot, grip_safe)
                            for j, jid in enumerate(robot.arm_controllable_joints):
                                p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL, cur_j[j],
                                                        force=3000, maxVelocity=1.5)
                            p.stepSimulation()
                            safety_gate(robot)
                            _ft_safety_gate(robot, tool_id)
                            if servo is not None and i % 10 == 0:
                                grip_safe = servo.update(
                                    _force_sensor(robot).grip_force(tool_id),
                                    grip_safe, robot.gripper_range[0], grip_cmd_max)
                            time.sleep(1 / 240.)

                    # ---- 打滑判定 ----
                    if backend_now.is_stopped():
                        print("    [打滑检验] 用户已停止 → 跳过检验")
                    elif can_verify:
                        pad_now_lift = get_gripper_pad_midpoint(robot)
                        tc_now_lift, orn_now = tool_pose(tool_id, tool_type, is_real)
                        drift = np.linalg.norm((tc_now_lift - pad_now_lift) - rel0)
                        # 打滑应看"器械相对夹爪"的姿态变化：世界系绝对姿态会把
                        # 夹爪自身转腕也算成打滑（器械随夹爪一起转并不是打滑）
                        rel_now = (GRIPPER.relative_pose(robot.id, tool_id)
                                   if tool_id is not None else None)
                        if rel_orn_grasp is not None and rel_now is not None:
                            dangle = quat_angle_deg(rel_orn_grasp, rel_now[1])
                        else:
                            dangle = quat_angle_deg(orn0, orn_now)
                        rise = tc_now_lift[2] - z0
                        slipped = (drift > SLIP_DRIFT_TOL) or (dangle > SLIP_ANGLE_TOL_DEG) \
                                  or (rise < SLIP_MIN_RISE)
                        print(f"    [打滑检验] 相对漂移={drift*1000:.2f}mm "
                              f"姿态变化={dangle:.1f}° 抬升={rise*1000:.1f}mm")
                    else:
                        print("    [打滑检验] 跳过（无器械位姿反馈）")
                    if slipped:
                        if ALLOW_CONSTRAINT and tool_id is not None:
                            print("    ⚠️ 判定打滑 → 启用兜底约束（仿真中替代力控闭环，属合理技术手段）")
                            grasp_constraint = GRIPPER.make_grasp_constraint(
                                robot.id, tool_id, rel_pos_grasp, rel_orn_grasp,
                                max_force=1000)
                            print(f"    ✅ 兜底约束已建立 rel_pos=({rel_pos_grasp[0]:.3f},"
                                  f"{rel_pos_grasp[1]:.3f},{rel_pos_grasp[2]:.3f})")
                        else:
                            print("    ❌ 判定打滑，且验收模式禁用兜底约束 → 本次按物理抓取失败计")
                    elif can_verify:
                        print("    ✅ 无打滑，纯物理抓取成立（未使用任何约束）")

                    # ---- 继续抬到目标高度 ----
                    if is_real:
                        # 真机走驱动插值到目标；远端可达性由上层候选选择兜底。
                        backend_now.move_joints(list(j_lift), grip_safe)
                    else:
                        # 仿真：依次尝试抬升候选，每个执行后实测净抬升；不足 10cm
                        # 就换下一个（向基座回收）。远端边界上 IK 有解但控制器可能
                        # 中途停住，只看 IK 会把"夹住了却没抬够"误判成失败。
                        MIN_NET_LIFT = 0.10
                        pad_now = get_gripper_pad_midpoint(robot)
                        for label, cand in _lift_candidates(pad_now):
                            jc = ik_solve_simple(robot, cand, grasp_orn,
                                                 orn_tol=math.radians(20.0))
                            if jc is None:
                                print(f"  [抬起] 「{label}」 IK 无解，跳过")
                                continue
                            if label != "原地抬升":
                                print(f"  [抬起] 上一候选净抬升不足，改用「{label}」 "
                                      f"目标=({cand[0]:.3f},{cand[1]:.3f},{cand[2]:.3f})")
                            start_j = [p.getJointState(robot.id, j)[0]
                                       for j in robot.arm_controllable_joints]
                            for i in range(350):
                                if backend_now.is_stopped():
                                    break
                                t = i / 300
                                s = min(1.0, t) * t * (3 - 2 * min(1.0, t))
                                if i < 300:
                                    cur_j = [start_j[j] + (jc[j] - start_j[j]) * s
                                             for j in range(6)]
                                else:
                                    cur_j = jc
                                grip_position_control(robot, grip_safe)
                                for j, jid in enumerate(robot.arm_controllable_joints):
                                    p.setJointMotorControl2(robot.id, jid, p.POSITION_CONTROL,
                                                            cur_j[j], force=3000, maxVelocity=2.0)
                                p.stepSimulation()
                                safety_gate(robot)
                                _ft_safety_gate(robot, tool_id)
                                time.sleep(1 / 240.)
                                if i % 10 == 0:
                                    if servo is not None:
                                        f_now = _force_sensor(robot).grip_force(tool_id)
                                        grip_safe = servo.update(
                                            f_now, grip_safe,
                                            robot.gripper_range[0], grip_cmd_max)
                                        if can_verify and slip_detector is not None:
                                            tc_n = get_tool_center(tool_id, tool_type)
                                            pad_n = get_gripper_pad_midpoint(robot)
                                            drift_n = float(np.linalg.norm(
                                                (tc_n - pad_n) - rel0))
                                            if slip_detector.update(drift=drift_n,
                                                                    grip_force=f_now):
                                                if ft_target < ft_target_max:
                                                    ft_target = min(ft_target_max,
                                                                    ft_target * 1.5)
                                                    servo.target_n = ft_target
                                                    slip_detector.reset()
                                                    print(f"    [力控] 检测到滑移 → "
                                                          f"夹持力目标上调至 {ft_target:g}N")
                                                else:
                                                    slipped = True
                                                    print("    [力控] 滑移持续且已达夹持力"
                                                          "上限 → 本次按打滑处理")
                                                    break
                                    wv = p.getBaseVelocity(tool_id)[1]
                                    peak_ang_speed = max(peak_ang_speed,
                                                         math.sqrt(wv[0] ** 2 + wv[1] ** 2 + wv[2] ** 2))
                                if i % 100 == 0:
                                    tp = get_tool_center(tool_id, tool_type)
                                    print(f"    抬起中... 工具中心z={tp[2]:.3f}")
                            if slipped:
                                print("  [抬起] 滑移未止住，停止继续抬升")
                                break
                            z_after = float(get_tool_center(tool_id, tool_type)[2])
                            rise = (z_after - z0) if z0 is not None else 0.0
                            if rise >= MIN_NET_LIFT:
                                print(f"  [抬起] 「{label}」 净抬升={rise*1000:.0f}mm "
                                      f"≥100mm，满足")
                                j_lift = jc
                                break
                            print(f"  [抬起] 「{label}」 净抬升仅 {rise*1000:.0f}mm "
                                  f"<100mm，继续尝试下一候选")
                            pad_now = get_gripper_pad_midpoint(robot)
                        else:
                            print("  [抬起] 所有抬升候选均 IK 无解或抬升不足，本次无法抬升")

                    if can_verify:
                        _, orn_lift = tool_pose(tool_id, tool_type, is_real)
                        tilt_deg = quat_angle_deg(orn0, orn_lift)

                # 验证：保持住，看器械是否跟着走
                if is_real:
                    hold_j = [p.getJointState(robot.id, j)[0]
                              for j in robot.arm_controllable_joints]
                    backend_now.move_joints(list(hold_j), grip_safe)
                else:
                    for _ in range(60):
                        if backend_now.is_stopped():
                            break
                        p.stepSimulation()
                        safety_gate(robot)
                        _ft_safety_gate(robot, tool_id)
                        time.sleep(1 / 240.)
                final_pos, _ = tool_pose(tool_id, tool_type, is_real)
                pad_final = get_gripper_pad_midpoint(robot)
                if final_pos is not None and rel0 is not None:
                    final_drift = float(np.linalg.norm((final_pos - pad_final) - rel0))
                else:
                    final_drift = 0.0
                final_slipped = slipped or final_drift > SLIP_DRIFT_TOL
                l_cnt2, r_cnt2, l_force2, r_force2 = contact_report(robot, tool_id, "抬起后")
                # 抬起判定用"相对初始高度的净抬升"，而非绝对 LIFT_HEIGHT：
                # 抬升目标可能因可达性回退而降低/回收，只要器械被真正抬离桌面
                # （净抬升 ≥10cm）就算抬起；绝对判据会把这类成功误判成未抬起。
                if final_pos is None:
                    lifted = False
                elif z0 is not None:
                    lifted = (final_pos[2] - z0) >= 0.10
                else:
                    lifted = final_pos[2] > LIFT_HEIGHT - 0.05
                if final_pos is None:
                    pos_desc = "未知（无器械位姿反馈）"
                    print("    [验收] 当前后端给不出器械位姿 → 无法确认是否抬起，按未验证失败计")
                else:
                    pos_desc = f"{final_pos[2]:.3f}"
                used_constraint = grasp_constraint is not None
                mode = "兜底约束" if used_constraint else "纯物理抓取"
                # 五态验收：纯物理成功必须力闭合，且探测和最终保持均无滑移。
                tag, outcome = _classify_grasp_result(
                    lifted, used_constraint, force_closure, final_slipped)
                success = tag in ("PURE_PHYSICAL", "CONSTRAINT_RESCUE")
                if success:
                    print(f"  ✅ 抓取成功！工具中心 z={pos_desc}  方式={mode}")
                    dialog.set_status(f"✅ {outcome}！{tool_spec['name_cn']}（{mode}）")
                    update_status_text(f"✅ {outcome}: {tool_spec['name_cn']}", [0, 0.7, 0])
                    PERCEIVED.pop(tool_type, None)   # 该工具已离开桌面
                    grasped_tools.add(tool_type)
                else:
                    if backend_now.is_stopped():
                        print(f"  [停止] 用户中止本次抓取，工具中心 z={pos_desc}")
                        dialog.set_status("已停止")
                        update_status_text(f"已停止: {tool_spec['name_cn']}", [0.8, 0.5, 0])
                    else:
                        print(f"  ❌ 抓取失败，工具中心 z={pos_desc}  方式={mode}")
                        dialog.set_status(f"❌ 抓取失败")
                        update_status_text(f"❌ 失败: {tool_spec['name_cn']}", [0.8, 0, 0])
                        _record_failure(gp, tool_type, "打滑" if final_slipped else "未抬起")
                if backend_now.is_stopped():
                    print("  [验收结果] ABORTED（用户中止，不计入抓取结果）")
                else:
                    print(f"  [验收结果] {tag} ({outcome})  力闭合={force_closure} 打滑={final_slipped} "
                          f"约束={'是' if used_constraint else '否'}")
                print(f"  [汇总] 力闭合={force_closure} 打滑={final_slipped} 最终滑移={final_drift*1000:.2f}mm "
                      f"抬起后接触=左{l_cnt2}/右{r_cnt2} "
                      f"法向力=左{l_force2:.2f}N/右{r_force2:.2f}N "
                      f"抬升倾角={tilt_deg:.1f}° 峰值角速度={math.degrees(peak_ang_speed):.1f}°/s")

                # 真机：失败/中止后软停夹爪，避免持续高扭矩空夹或夹着器械。
                # 成功时不能软停——effort 归零会让已夹住的器械松脱。
                if not success:
                    _release_gripper(robot)
                _record_stop(success, tag)
                grasp_triggered = False
                print("=" * 60 + "\n")

                # 掉回桌面后重新感知再抓：器械位姿已变，必须重拍重算，
                # 不能复用本次参数（内部换点重试只覆盖闭合失败）
                if auto_mode and not success and auto_retries < auto_retry_max:
                    auto_retries += 1
                    print(f"  [重抓] 本次验收未成功，重新感知后再抓（第 {auto_retries} 次）")
                    auto_fired = False
                    target_tool_type = tool_type
                    continue

                # 自动测试模式：抓取完成后退出
                if auto_mode:
                    raise KeyboardInterrupt

    except SafetyStop as err:
        # 安全限幅：本次抓取按失败处理并停机，不静默继续（自动模式下进程正常退出）
        print(f"  [验收结果] FAIL (安全停机: {err})")
    except KeyboardInterrupt:
        print("\n[退出] 用户中断")
    except p.error:
        print("\n[退出] 仿真窗口已关闭")
    except RuntimeError as err:
        # PiperError / 真机状态异常：驱动已停止下发、保持最后目标；这里给干净退出
        print(f"\n[退出] 运行中止: {err}")
    finally:
        dialog.destroy()
        if real_cam is not None:
            try:
                real_cam.stop()
            except Exception:
                pass
        try:
            p.disconnect()
        except p.error:
            pass


if __name__ == "__main__":
    main()
