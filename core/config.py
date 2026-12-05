# -*- coding: utf-8 -*-
"""仿真空间 / 运动 / 物理参数配置。

集中存放 demo_grasp.py、calibrate_grasp_quality / collect_grasp_data /
collect_seg_data / diag_deploy 等脚本共享的魔法数字。所有值都支持环境变量覆盖，
便于真机适配时调桌面高度、趋近距离、步进密度、摩擦刚度等。

用法：
  from core.config import CFG
  print(CFG.TABLE_HEIGHT)          # 直接读单例
  print(CFG.finger_dynamics())    # 拿夹爪摩擦刚度 dict 直接喂 changeDynamics

环境变量（均可选，缺失则用默认值）：
  SIM_TABLE_HEIGHT      桌面顶面高度（m，默认 0.15）
  SIM_TABLE_CENTER_X    桌面中心 x（默认 0.50）
  SIM_TABLE_CENTER_Y    桌面中心 y（默认 0.50）
  SIM_TABLE_HALF        桌面半边长（m，默认 0.30）
  SIM_REST_HEIGHT       器械托架抬升高度（m，默认 0.020）
  SIM_REST_HALF_X       托架半长（m，默认 0.030）
  SIM_REST_HALF_Y       托架半宽（m，默认 0.0015）
  SIM_APPROACH_HEIGHT   趋近 / 抬升目标 z（m，默认 0.55；PiPER 为 0.32）
  SIM_LIFT_HEIGHT       抬升目标 z（m，默认 0.45；PiPER 为 0.28，受 J5 ±75° 限制）
  SIM_GRASP_STEPS       下降阶段步进数（默认 150）
  SIM_PAD_CLEARANCE     夹爪垫底面离桌面余量（m，默认 0.0015）
  SIM_DRAPE_RGB         手术单颜色（"r,g,b"，0~1，默认亮青蓝 0.10,0.52,0.70）

物理参数（真机 sim2real 对比时需要知道仿真侧用了什么值）：
  SIM_FINGER_MASS           夹爪手指单指质量（kg，默认 0.05）
  SIM_FINGER_LAT_FRICTION   夹爪手指静摩擦（默认 10.0）
  SIM_FINGER_SPIN_FRICTION  夹爪手指自旋摩擦（默认 3.0）
  SIM_FINGER_ROLL_FRICTION  夹爪手指滚动摩擦（默认 0.001）
  SIM_FINGER_CONTACT_STIFF  夹爪手指接触刚度（默认 100000）
  SIM_FINGER_CONTACT_DAMP   夹爪手指接触阻尼（默认 2000）
  SIM_TABLE_LAT_FRICTION    桌面静摩擦（默认 5.0）
  SIM_TABLE_SPIN_FRICTION   桌面自旋摩擦（默认 2.0）
  SIM_TABLE_ROLL_FRICTION   桌面滚动摩擦（默认 0.02）
  SIM_TABLE_CONTACT_STIFF   桌面接触刚度（默认 100000）
  SIM_TABLE_CONTACT_DAMP    桌面接触阻尼（默认 2000）
  SIM_TOOL_SPIN_FRICTION    器械自旋摩擦（默认 1.0）
  SIM_TOOL_ROLL_FRICTION    器械滚动摩擦（默认 0.01）
  SIM_TOOL_CONTACT_STIFF    器械接触刚度（默认 50000）
  SIM_TOOL_CONTACT_DAMP     器械接触阻尼（默认 1000）
"""
import os
from dataclasses import dataclass


def _env_float(name, default):
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def _env_rgb(name, default):
    """读 "r,g,b" 形式的环境变量；缺失或非法时回退默认值。"""
    raw = os.environ.get(name)
    if not raw:
        return tuple(default)
    try:
        parts = [float(v.strip()) for v in raw.split(",")]
    except ValueError:
        return tuple(default)
    if len(parts) != 3:
        return tuple(default)
    return tuple(min(1.0, max(0.0, v)) for v in parts)


@dataclass(frozen=True)
class SimConfig:
    """仿真空间与运动参数。所有值都是 float / tuple，便于 JSON 化和测试覆盖。"""

    TABLE_HEIGHT: float = 0.15
    TABLE_CENTER_X: float = 0.50
    TABLE_CENTER_Y: float = 0.50
    TABLE_HALF: float = 0.30

    REST_HEIGHT: float = 0.020
    REST_HALF_X: float = 0.030
    REST_HALF_Y: float = 0.0015

    APPROACH_HEIGHT: float = 0.55
    LIFT_HEIGHT: float = 0.45
    GRASP_STEPS: int = 150
    PAD_TABLE_CLEARANCE: float = 0.0015

    # 手术单颜色：亮青蓝，贴近真实手术布；蓝色会与蓝柄器械冲突，
    # 训练时颜色仍随机化，颜色只作辅助线索。
    DRAPE_RGB: tuple = (0.10, 0.52, 0.70)

    # ----- 夹爪手指物理参数 -----
    FINGER_MASS: float = 0.05
    FINGER_LAT_FRICTION: float = 10.0
    FINGER_SPIN_FRICTION: float = 3.0
    FINGER_ROLL_FRICTION: float = 0.001
    FINGER_CONTACT_STIFF: float = 100000.0
    FINGER_CONTACT_DAMP: float = 2000.0

    # ----- 桌面物理参数 -----
    TABLE_LAT_FRICTION: float = 5.0
    TABLE_SPIN_FRICTION: float = 2.0
    TABLE_ROLL_FRICTION: float = 0.02
    TABLE_CONTACT_STIFF: float = 100000.0
    TABLE_CONTACT_DAMP: float = 2000.0

    # ----- 器械物理参数（自旋/滚动/刚度/阻尼，侧向摩擦由 tool_model 按材质动态给） -----
    TOOL_SPIN_FRICTION: float = 1.0
    TOOL_ROLL_FRICTION: float = 0.01
    TOOL_CONTACT_STIFF: float = 50000.0
    TOOL_CONTACT_DAMP: float = 1000.0

    # ----- 派生属性 -----
    @property
    def TABLE_CENTER(self):
        return [self.TABLE_CENTER_X, self.TABLE_CENTER_Y]

    @property
    def REST_HALF(self):
        return (self.REST_HALF_X, self.REST_HALF_Y)

    def finger_dynamics(self):
        """夹爪手指 changeDynamics 参数 dict（不含 link id）。"""
        return dict(
            mass=self.FINGER_MASS,
            lateralFriction=self.FINGER_LAT_FRICTION,
            spinningFriction=self.FINGER_SPIN_FRICTION,
            rollingFriction=self.FINGER_ROLL_FRICTION,
            restitution=0.0,
            contactStiffness=self.FINGER_CONTACT_STIFF,
            contactDamping=self.FINGER_CONTACT_DAMP,
            contactProcessingThreshold=0.0,
        )

    def table_dynamics(self):
        """桌面 changeDynamics 参数 dict。"""
        return dict(
            lateralFriction=self.TABLE_LAT_FRICTION,
            spinningFriction=self.TABLE_SPIN_FRICTION,
            rollingFriction=self.TABLE_ROLL_FRICTION,
            restitution=0.0,
            contactStiffness=self.TABLE_CONTACT_STIFF,
            contactDamping=self.TABLE_CONTACT_DAMP,
        )

    def tool_dynamics(self):
        """器械 changeDynamics 参数 dict（不含 lateralFriction，由 tool_model 按材质动态给）。"""
        return dict(
            spinningFriction=self.TOOL_SPIN_FRICTION,
            rollingFriction=self.TOOL_ROLL_FRICTION,
            restitution=0.0,
            contactStiffness=self.TOOL_CONTACT_STIFF,
            contactDamping=self.TOOL_CONTACT_DAMP,
            contactProcessingThreshold=0.0,
            activationState=0,  # ACTIVATION_STATE_DISABLE_SLEEPING
        )

    # ----- 工厂 -----
    @classmethod
    def from_env(cls):
        # PiPER 工作半径 626mm，趋近/抬升高度需比 UR5 低得多才够得着台面
        _piper = os.environ.get("ROBOT_MODEL", "").lower().startswith("piper")
        return cls(
            TABLE_HEIGHT=_env_float("SIM_TABLE_HEIGHT", 0.15),
            TABLE_CENTER_X=_env_float("SIM_TABLE_CENTER_X", 0.50),
            TABLE_CENTER_Y=_env_float("SIM_TABLE_CENTER_Y", 0.50),
            TABLE_HALF=_env_float("SIM_TABLE_HALF", 0.30),
            REST_HEIGHT=_env_float("SIM_REST_HEIGHT", 0.020),
            REST_HALF_X=_env_float("SIM_REST_HALF_X", 0.030),
            REST_HALF_Y=_env_float("SIM_REST_HALF_Y", 0.0015),
            APPROACH_HEIGHT=_env_float("SIM_APPROACH_HEIGHT",
                                       0.32 if _piper else 0.55),
            LIFT_HEIGHT=_env_float("SIM_LIFT_HEIGHT", 0.28 if _piper else 0.45),
            GRASP_STEPS=int(_env_float("SIM_GRASP_STEPS", 150)),
            PAD_TABLE_CLEARANCE=_env_float("SIM_PAD_CLEARANCE", 0.0015),
            DRAPE_RGB=_env_rgb("SIM_DRAPE_RGB", (0.10, 0.52, 0.70)),
            # 夹爪物理
            FINGER_MASS=_env_float("SIM_FINGER_MASS", 0.05),
            FINGER_LAT_FRICTION=_env_float("SIM_FINGER_LAT_FRICTION", 10.0),
            FINGER_SPIN_FRICTION=_env_float("SIM_FINGER_SPIN_FRICTION", 3.0),
            FINGER_ROLL_FRICTION=_env_float("SIM_FINGER_ROLL_FRICTION", 0.001),
            FINGER_CONTACT_STIFF=_env_float("SIM_FINGER_CONTACT_STIFF", 100000.0),
            FINGER_CONTACT_DAMP=_env_float("SIM_FINGER_CONTACT_DAMP", 2000.0),
            # 桌面物理
            TABLE_LAT_FRICTION=_env_float("SIM_TABLE_LAT_FRICTION", 5.0),
            TABLE_SPIN_FRICTION=_env_float("SIM_TABLE_SPIN_FRICTION", 2.0),
            TABLE_ROLL_FRICTION=_env_float("SIM_TABLE_ROLL_FRICTION", 0.02),
            TABLE_CONTACT_STIFF=_env_float("SIM_TABLE_CONTACT_STIFF", 100000.0),
            TABLE_CONTACT_DAMP=_env_float("SIM_TABLE_CONTACT_DAMP", 2000.0),
            # 器械物理
            TOOL_SPIN_FRICTION=_env_float("SIM_TOOL_SPIN_FRICTION", 1.0),
            TOOL_ROLL_FRICTION=_env_float("SIM_TOOL_ROLL_FRICTION", 0.01),
            TOOL_CONTACT_STIFF=_env_float("SIM_TOOL_CONTACT_STIFF", 50000.0),
            TOOL_CONTACT_DAMP=_env_float("SIM_TOOL_CONTACT_DAMP", 1000.0),
        )


# 模块级单例：demo_grasp.py 启动时环境变量已设好，构造一次即可
CFG = SimConfig.from_env()
