# -*- coding: utf-8 -*-
"""用"深色金属掩码"量出三把器械的当前位姿（只读相机，不接机械臂）。

开放词汇检测在当前偏暗/偏绿画面下会整帧丢检，这里改用最稳的暗色分割：
绿色垫子上器械明显比垫子暗，Otsu 取暗区 → 连通域 → 取三把 → 复用
`perception._pose_from_mask`（深度反投影 + PCA）得到基座坐标位姿。

按画面从上到下依次判定：止血钳 / 组织镊 / 手术刀，并按红圈比例给出抓取点：
  止血钳 = 钳口尖端沿轴回退 30mm
  组织镊 = 中段
  手术刀 = 刀尖沿轴回退 50mm
同时输出可直接喂给 demo 的位姿 JSON。

用法：
  python scripts/real/measure_tools_dark.py [输出目录]
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from core import camera
from core import perception

# 从上到下的器械顺序（与现场摆位一致）
ORDER = ["hemostat", "forceps", "scalpel"]
# 抓取点距"尖端"的距离（米）；None=取中段
TIP_BACKOFF_M = {"hemostat": 0.030, "forceps": None, "scalpel": 0.050}
# 类别标称宽/高（基座系，米）
SPEC = {"scalpel": (0.010, 0.005), "hemostat": (0.008, 0.007),
        "forceps": (0.006, 0.006)}


def _pose_from_component(mask, depth):
    return perception._pose_from_mask(mask, depth, min_px=200)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        _ROOT, "real_data", "logs", "measure_dark")
    os.makedirs(out_dir, exist_ok=True)
    sn = os.environ.get("REAL_CAMERA_SERIAL") or None
    src = camera.RealSenseSource(serial=sn)
    src.start()
    try:
        import time as _t
        for _ in range(25):
            src.grab()
            _t.sleep(0.06)
        rgb, depth = src.grab()
    finally:
        src.stop()
    perception.set_source(lambda: (rgb, depth))
    from core import calibration_chain
    from core.camera import load_calibration
    cal = load_calibration()
    chain = calibration_chain.CalibrationChain.from_dict(cal)
    # 相机外参是 camera->桌面世界系，必须再串联 base<-world 才是基座坐标
    rot = chain.R_bw @ chain.R_wc
    trans = chain.R_bw @ chain.t_wc + chain.t_bw
    ext_src = "calibration(base)"
    perception.set_extrinsics(rot, trans)
    print(f"[measure] 外参={ext_src} 亮度均值={float(rgb.mean()):.1f}")

    x0, y0, x1, y1 = [int(v) for v in os.environ.get(
        "MEASURE_ROI", "255,135,530,325").split(",")]
    roi = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = (gray <= otsu).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
    comps = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 400:
            continue
        comps.append((area, i, w, h, cents[i]))
    comps.sort(key=lambda c: -c[0])
    comps = comps[:3]
    if len(comps) < 3:
        print(f"[measure] 只找到 {len(comps)} 个暗色连通域（阈值 Otsu={otsu:.0f}），"
              "请调整 MEASURE_ROI 或现场光照")
        for c in comps:
            print("   area=%d bbox=%dx%d" % (c[0], c[2], c[3]))
        return 2
    comps.sort(key=lambda c: c[4][1])          # 按图像 v 从上到下

    result = {}
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for name, (area, idx, w, h, _c) in zip(ORDER, comps):
        m = (labels == idx).astype(np.uint8)
        full = np.zeros(depth.shape, np.uint8)
        full[y0:y1, x0:x1] = m
        pose = _pose_from_component(full > 0, depth)
        if pose is None:
            print(f"[measure] {name}: 深度无效，跳过（掩码 {area}px）")
            continue
        px, py, pz = (float(v) for v in pose["pos"])
        yaw = float(pose["yaw"])
        length = float(pose["length"])
        ax, ay = np.cos(yaw), np.sin(yaw)
        # 尖端 = 相机画面右侧的一端：用基座系下的相机右矢量判向
        _R = chain.R_bw @ chain.R_wc
        rx, ry = float(_R[0, 0]), float(_R[1, 0])
        s = 1.0 if (ax * rx + ay * ry) >= 0 else -1.0
        back = TIP_BACKOFF_M[name]
        da = 0.0 if back is None else s * (0.5 * length - back)
        gx, gy = px + da * ax, py + da * ay
        width, height = SPEC[name]
        result[name] = {"pos": [gx, gy, pz], "yaw": yaw,
                        "length": length, "width": width,
                        "height": height, "pixels": int(area)}
        print(f"[measure] {name}: 质心=({px:.4f},{py:.4f},{pz:.4f}) "
              f"yaw={np.degrees(yaw):.1f}° len={length*1000:.0f}mm "
              f"尖端方向({'+x' if s > 0 else '-x'}) "
              f"抓取点=({gx:.4f},{gy:.4f}) 沿轴偏移={da*1000:+.0f}mm")
        cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 1)
        for d in np.arange(-0.5 * length, 0.5 * length + 1e-9, 0.01):
            u, v, _ = perception.project([[px + d * ax, py + d * ay, pz]])
            cv2.circle(vis, (int(u[0]), int(v[0])), 1, (0, 160, 255), -1)
        u, v, _ = perception.project([[gx, gy, pz]])
        cv2.drawMarker(vis, (int(u[0]), int(v[0])), (0, 0, 255),
                       cv2.MARKER_CROSS, 14, 2)
        cv2.putText(vis, name, (int(u[0]) + 8, int(v[0]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    out_png = os.path.join(out_dir, "measured_grasp_points.png")
    cv2.imwrite(out_png, vis)
    out_json = os.path.join(out_dir, "measured_tools.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[measure] 标注图: {out_png}\n[measure] JSON: {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
