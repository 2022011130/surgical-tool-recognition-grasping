# -*- coding: utf-8 -*-
"""力控闭环：夹持力伺服 + 滑移检测（纯数学，可在单测里直接验证）。

仿真的 F/T 来自 core.force_sensor.SimForceSensor，真机接硬件后同一套接口，
所以这里不依赖 pybullet，只吃"N"和"米"两种量：

    GripForceServo   按夹持力误差微调夹爪开度命令（力控夹持）
    SlipDetector     相对漂移 + 夹持力骤降的滑移判定（带确认计数）

约定：夹爪命令值越大 = 开得越大（与 open_length 一致），关得更紧 = 命令减小。
"""
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class GripForceServo:
    """夹持力伺服：把实测夹持力拉向目标值。

    每拍只走一小步（max_step），避免在接触刚度很大时来回振荡；
    力低于目标 → 命令减小（夹紧），高于安全上限 → 命令增大（松开一点）。
    target_n<=0 视为关闭，update() 原样返回，调用方无需分支。
    """

    def __init__(self, target_n, max_n=None, gain=2e-5, max_step=2e-4,
                 deadband=0.3):
        self.target_n = float(target_n)
        self.max_n = float(max_n if max_n is not None
                           else max(self.target_n * 1.5, self.target_n + 5.0))
        self.gain = float(gain)
        self.max_step = float(max_step)
        self.deadband = float(deadband)

    @property
    def enabled(self):
        return self.target_n > 0

    def update(self, measured_n, cmd, cmd_min=0.0, cmd_max=1.0):
        """返回新的夹爪命令值；传感器不可用或关闭时原样返回。"""
        if not self.enabled or measured_n is None:
            return cmd
        cmd = _clamp(cmd, cmd_min, cmd_max)
        if measured_n > self.max_n:
            return _clamp(cmd + self.max_step, cmd_min, cmd_max)
        err = self.target_n - measured_n
        if abs(err) <= self.deadband:
            return cmd
        step = _clamp(self.gain * err, -self.max_step, self.max_step)
        return _clamp(cmd - step, cmd_min, cmd_max)


class SlipDetector:
    """滑移检测：器械相对夹爪的持续漂移，或夹持力相对基准骤降。

    单拍噪声不算数，需连续 confirm 次满足条件才判滑移；
    第一次看到夹持力时记为该次搬运的基准值。
    """

    def __init__(self, drift_tol=0.006, force_drop_ratio=0.6, confirm=3):
        self.drift_tol = float(drift_tol)
        self.force_drop_ratio = float(force_drop_ratio)
        self.confirm = max(1, int(confirm))
        self.reset()

    def reset(self):
        self._count = 0
        self._force_base = None

    @property
    def count(self):
        return self._count

    def update(self, drift=None, grip_force=None):
        """喂一拍观测，返回是否确认滑移。drift 单位米，grip_force 单位 N。"""
        hit = False
        if drift is not None and float(drift) > self.drift_tol:
            hit = True
        if grip_force is not None:
            force = float(grip_force)
            if self._force_base is None or force > self._force_base:
                self._force_base = force
            elif force < self._force_base * self.force_drop_ratio:
                hit = True
        self._count = self._count + 1 if hit else 0
        return self._count >= self.confirm
