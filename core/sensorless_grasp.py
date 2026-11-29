# -*- coding: utf-8 -*-
"""无六维力传感器时的抓取状态判定（纯数学，可在单测里直接验证）。

背景：core/force_control.py 的 GripForceServo（力伺服）依赖实测夹持力
measured_n，真机未接 F/T 传感器时无法力控。本模块提供不依赖力信号的替代判据，
输入都是仿真/真机都能拿到的量：夹爪命令开度、实际开度、器械相对漂移。

  ContactFromOpening    接触/夹持代理：夹爪闭合时被器械撑住，"实际开度"会停在
                        器械宽度附近而大于继续减小的"命令开度"——据此判定已接触
                        并建立夹持，替代力伺服里的 measured_n。
  SensorlessSlipDetector 滑移判定：器械相对漂移超阈，或夹爪开度相对夹持基准骤降
                        （器械脱落后夹爪闭拢），无需力信号。

约定：开度值越大 = 夹爪越开；闭合 = 开度减小。单位均为米。
与有力时方案的关系：有力滑移检测可直接复用 core.force_control.SlipDetector，
只喂 drift、不喂 grip_force 即为无传感器漂移判定；本模块额外提供开度骤降这一
脱落信号，作为无力时的补充。
"""


class ContactFromOpening:
    """接触/夹持代理（无传感器力控的输入）。

    判定"已接触并夹住器械"：闭合命令继续减小，但实际开度因被器械撑住而停在
    器械宽度附近，于是 actual > cmd + stall_tol 且 |actual - tool_width| <= width_tol。
    连续 confirm 拍满足才确认，避免单拍噪声。抓空（能一直关到远小于器械宽度）
    或未接触（actual≈cmd）都不会判为夹持。
    """

    def __init__(self, tool_width, width_tol=0.006, stall_tol=0.004, confirm=3):
        self.tool_width = float(tool_width)
        self.width_tol = float(width_tol)
        self.stall_tol = float(stall_tol)
        self.confirm = max(1, int(confirm))
        self.reset()

    def reset(self):
        self._count = 0
        self._contact = False

    @property
    def contact(self):
        return self._contact

    def update(self, cmd_opening, actual_opening):
        """喂一拍 (命令开度, 实际开度)，返回是否确认已接触夹持。"""
        stalled = (float(actual_opening) - float(cmd_opening)) > self.stall_tol
        near_tool = abs(float(actual_opening) - self.tool_width) <= self.width_tol
        hit = stalled and near_tool
        self._count = self._count + 1 if hit else 0
        self._contact = self._count >= self.confirm
        return self._contact


class SensorlessSlipDetector:
    """无传感器滑移/脱落判定。

    两个独立信号任一超阈即记一拍：
      drift   器械相对夹爪的位移漂移（米），超过 drift_tol；
      opening 夹爪实际开度（米），相对本次搬运基准跌破 drop_opening_ratio
              （器械脱落后夹爪闭拢，开度从器械宽度骤降到接近闭合）。
    连续 confirm 拍满足才确认滑移。
    """

    def __init__(self, drift_tol=0.006, drop_opening_ratio=0.6, confirm=3):
        self.drift_tol = float(drift_tol)
        self.drop_opening_ratio = float(drop_opening_ratio)
        self.confirm = max(1, int(confirm))
        self.reset()

    def reset(self):
        self._count = 0
        self._open_base = None

    @property
    def count(self):
        return self._count

    def update(self, drift=None, opening=None):
        """喂一拍观测，返回是否确认滑移。drift/opening 单位均为米。"""
        hit = False
        if drift is not None and float(drift) > self.drift_tol:
            hit = True
        if opening is not None:
            op = float(opening)
            if self._open_base is None or op > self._open_base:
                self._open_base = op
            elif op < self._open_base * self.drop_opening_ratio:
                hit = True
        self._count = self._count + 1 if hit else 0
        return self._count >= self.confirm
