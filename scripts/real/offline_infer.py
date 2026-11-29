# -*- coding: utf-8 -*-
"""离线推理入口：用真实相机的 RGB + 深度图跑感知与抓取预测（不需要连接 PyBullet）

用法：
  python scripts/real/offline_infer.py --rgb frame.png --depth depth.npy --out result.json
  python scripts/real/offline_infer.py --rgb frame.png --depth depth16.png --depth-scale 0.001 --grasp
  python scripts/real/offline_infer.py --rgb frame.png --depth depth.npy --camera config/camera.json
  python scripts/real/offline_infer.py --rgb frame.png --depth depth.npy --calibration config/calibration.json

深度：.npy 整型会乘 --depth-scale 转为米，浮点按数值量级自动识别；16 位 png 同样乘 --depth-scale。
外参：默认读 config/calibration.json（_status=done 且外参非空时优先），
      否则回退 config/camera.json 的 eye/target/up 并告警；内参始终用 camera.json 实测值。
结果：JSON（UTF-8），含相机配置来源与每件器械的类别/掩码中心/世界坐标/长轴 yaw/长度，
      加 --grasp 时还含抓取点 (u, v, yaw, width, score)。
"""
import argparse
import json
import os
import sys

# --- 迁移后：确保项目根在 sys.path 内（直接运行 python scripts/xxx.py 时需要）
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np


def _read_rgb(path):
    """读取 png/jpg（兼容中文路径），返回 RGB uint8。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取 RGB 图: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_depth(path, depth_scale):
    """读取深度图，统一转为米制 float32。

    兼容三种情况（本项目真实数据格式不统一，必须都认）：
      * .npy 整型（uint16）   —— rs_viewer 等采集端的原始深度，单位由 depth_scale 决定
      * .npy 浮点且量级很大   —— 同上，但被存成了 float（按毫米处理）
      * .npy 浮点且量级很小   —— 已是米制，直接使用
      * 16 位 png             —— 乘 depth_scale 转米
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        raw = np.load(path)
        if np.issubdtype(raw.dtype, np.integer):
            depth = raw.astype(np.float32) * float(depth_scale)
        else:
            depth = raw.astype(np.float32)
            if float(np.nanmax(depth, initial=0.0)) > 20.0:     # 明显是毫米
                depth *= float(depth_scale)
        return depth
    raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"无法读取深度图: {path}")
    return raw.astype(np.float32) * float(depth_scale)


def _resize_to_config(rgb, depth, img_w, img_h):
    """尺寸与配置不一致时先缩放（双线性 RGB / 最近邻深度）并告警。"""
    h, w = depth.shape[:2]
    if (w, h) == (img_w, img_h) and rgb.shape[1] == img_w and rgb.shape[0] == img_h:
        return rgb, depth
    print(f"[告警] 输入尺寸 {w}x{h} 与相机配置 {img_w}x{img_h} 不一致，已自动缩放", flush=True)
    rgb = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
    return rgb, depth


def _mask_center(mask):
    """掩码质心像素坐标 (u, v)。"""
    ys, xs = np.nonzero(mask)
    return [float(xs.mean()), float(ys.mean())]


def main():
    ap = argparse.ArgumentParser(description="真实相机数据离线推理")
    ap.add_argument("--rgb", required=True, help="RGB 图（png/jpg）")
    ap.add_argument("--depth", required=True,
                    help="深度图（.npy 整型按 depth-scale 转米、浮点自动识别，或 16 位 png）")
    ap.add_argument("--out", required=True, help="结果 JSON 输出路径")
    ap.add_argument("--depth-scale", type=float, default=0.001,
                    help="16 位 png 深度换算系数（默认 0.001，即 1mm/LSB）")
    ap.add_argument("--camera", default=None, help="相机配置 JSON（默认按 CAMERA_CONFIG/项目 config）")
    ap.add_argument("--calibration", default=None,
                    help="真机标定汇总 JSON（默认 config/calibration.json）")
    ap.add_argument("--grasp", action="store_true", help="同时预测抓取点")
    ap.add_argument("--seg-net", action="store_true", help="用分割网络识别（默认颜色分割）")
    args = ap.parse_args()

    # --camera 优先于环境变量：必须在 import perception 之前设置（模块级读取配置）
    if args.camera:
        os.environ["CAMERA_CONFIG"] = os.path.abspath(args.camera)

    from core import camera
    from core import perception

    # 真实数据必须走真实相机路径：内参用 camera.json 实测值，外参用标定结果
    (rot, trans), ext_src = camera.real_extrinsics(args.calibration)
    if ext_src != "calibration":
        print(f"[相机] 警告：外参来自 {ext_src}（尚未完成真机标定），"
              "世界坐标只能用于检查，不能直接下发真机", flush=True)

    img_w, img_h = perception.IMG_W, perception.IMG_H
    rgb = _read_rgb(args.rgb)
    depth = _read_depth(args.depth, args.depth_scale)
    if depth.ndim != 2:
        raise RuntimeError(f"深度图应为单通道，实际 shape={depth.shape}")
    rgb, depth = _resize_to_config(rgb, depth, img_w, img_h)

    # 配置了径向畸变才去畸变；已校正过的真实数据请把 k1/k2 置 0
    if camera.K1 or camera.K2:
        rgb, depth = camera.undistort(rgb, depth)
        print(f"[相机] 已按 k1={camera.K1} k2={camera.K2} 去畸变", flush=True)
        rgb, depth = _resize_to_config(rgb, depth, img_w, img_h)

    # 复用在线感知：真实相机路径 + 标定外参（内参用 camera.json 实测值）
    perception.set_source(lambda: (rgb, depth))
    perception.set_extrinsics(rot, trans)
    found = perception.detect_tools(source="net" if args.seg_net else "color")

    model = None
    if args.grasp:
        from core import grasp_net
        model = grasp_net.load_model()

    tools = []
    for cls in sorted(found):
        pr = found[cls]
        item = {
            "class": cls,
            "center_px": _mask_center(pr["mask"]),
            "position": [float(pr["pos"][0]), float(pr["pos"][1]), float(pr["pos"][2])],
            "yaw_rad": float(pr["yaw"]),
            "yaw_deg": float(np.degrees(pr["yaw"])),
            "length_m": float(pr["length"]),
            "width_m": float(pr["width"]),
            "pixels": int(pr["pixels"]),
            "conf": float(pr["conf"]),
        }
        if model is not None:
            g = grasp_net.infer(model, depth, pr["mask"])
            if g is None:
                item["grasp"] = None
            else:
                u, v, yaw, width, score = g
                item["grasp"] = {"u": float(u), "v": float(v), "yaw_rad": float(yaw),
                                 "yaw_deg": float(np.degrees(yaw)),
                                 "width": float(width), "score": float(score)}
        tools.append(item)
        print(f"  {cls:<8} 中心像素=({item['center_px'][0]:.1f},{item['center_px'][1]:.1f}) "
              f"世界坐标=({item['position'][0]:.4f},{item['position'][1]:.4f},{item['position'][2]:.4f}) "
              f"yaw={item['yaw_deg']:.1f}° 长度={item['length_m']*1000:.1f}mm", flush=True)

    result = {
        "camera_config": {
            "source": camera.SOURCE,
            "eye": list(camera.EYE),
            "target": list(camera.TARGET),
            "up": list(camera.UP),
            "fov_y": camera.FOV_Y,
            "width": camera.WIDTH,
            "height": camera.HEIGHT,
            "near": camera.NEAR,
            "far": camera.FAR,
            "fx": camera.FX,
            "fy": camera.FY,
            "cx": camera.CX,
            "cy": camera.CY,
            "k1": camera.K1,
            "k2": camera.K2,
            "extrinsics_source": ext_src,
            "rotation": rot.tolist(),
            "translation": trans.tolist(),
        },
        "inputs": {
            "rgb": os.path.abspath(args.rgb),
            "depth": os.path.abspath(args.depth),
            "depth_scale": args.depth_scale,
        },
        "seg_source": "net" if args.seg_net else "color",
        "tools": tools,
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[完成] {len(tools)} 件器械 -> {os.path.abspath(args.out)}", flush=True)
    return 0 if tools else 2


if __name__ == "__main__":
    sys.exit(main())
