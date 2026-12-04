# -*- coding: utf-8 -*-
"""桌面急停标志（文件 IPC）。

为什么用文件而不是直接发 CAN：
  CAN 总线是独占资源——demo_grasp / 监控台运行时会打开总线，独立的急停
  程序无法再打开它（candle 会报 Device or resource busy）。所以急停按钮
  写一个标志文件，运行中的进程在每个运动插值周期（20Hz）轮询它，发现后
  立即软停：不再下发新目标、保持当前位置。

软停比硬急停(0x150)更安全：硬急停会让六轴失能，机械臂可能在重力下坠落；
只有在软停无效（程序卡死）时才需要人工关 24V 电源。
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAG_PATH = os.path.join(_ROOT, "real_data", "ESTOP")


def request(reason=""):
    """写入急停标志（桌面按钮调用）。"""
    os.makedirs(os.path.dirname(FLAG_PATH), exist_ok=True)
    with open(FLAG_PATH, "w", encoding="utf-8") as f:
        f.write(reason or "桌面急停按钮")


def requested():
    """是否已被请求急停（运动循环每 50ms 调用一次）。"""
    return os.path.exists(FLAG_PATH)


def clear():
    """解除急停标志（确认现场安全后人工操作）。"""
    try:
        os.remove(FLAG_PATH)
    except OSError:
        pass
