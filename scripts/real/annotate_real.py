#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""半自动标注脚本（P0.8）

对 collect_real_data.py 采来的数据集生成初始伪标签 + 人工修正界面。
使用当前 seg_net 推理得到掩码，深度前景分割兜底；然后人工修正。

导出格式：npz（与 train_seg_net.py 训练一致）
  rgb(256,256,3) uint8 / depth(256,256) f16 / mask(256,256) u8

用法：
  python scripts/real/annotate_real.py --in real_data/dataset/2026-11-27/lab1
  python scripts/real/annotate_real.py --in real_data/dataset/2026-11-27/lab1 --model-path data/seg_net/seg_net_b.pt
  python scripts/real/annotate_real.py --in real_data/dataset/2026-11-27/lab1 --skip-pseudo  # 手动标注全部

操作说明（简单 OpenCV 界面）：
  左键拖动    画掩码（当前类）
  右键拖动    擦除掩码（任何类）
  1/2/3/...  切换当前类（按注册表顺序）
  n / 空格    下一帧
  b          上一帧
  s          保存当前帧标注
  q / Esc    退出并保存
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)


def parse_args():
    p = argparse.ArgumentParser(description="真实数据半自动标注")
    p.add_argument("--in", dest="input_dir", required=True, help="采集输出目录（含 frame_*_rgb.png）")
    p.add_argument("--out", default=None, help="标注输出目录（默认 input_dir/labeled/）")
    p.add_argument("--model-path", default=None, help="分割网络权重（默认用 seg_net 默认权重）")
    p.add_argument("--skip-pseudo", action="store_true", help="跳过伪标签生成，全手动标注")
    p.add_argument("--scale", type=float, default=1.0, help="显示缩放（大显示屏 1.0，小屏 0.5）")
    p.add_argument("--class-names", default=None, help="覆盖注册表类别名（调试用）")
    return p.parse_args()


def find_frames(input_dir):
    """在 input_dir 下找所有 frame_XXXX_rgb.png，返回 [(idx, rgb_path, depth_path)]。"""
    pattern_rgb = os.path.join(input_dir, "frame_*_rgb.png")
    rgb_files = sorted(glob.glob(pattern_rgb))
    frames = []
    for rf in rgb_files:
        # 从文件名 frame_XXXX_rgb.png 解析 idx
        base = os.path.basename(rf)
        idx_str = base.split("_")[1]
        try:
            idx = int(idx_str)
        except ValueError:
            continue
        depth_path = os.path.join(input_dir, f"frame_{idx:04d}_depth.npy")
        if os.path.exists(depth_path):
            frames.append((idx, rf, depth_path))
    return frames


def load_frame(rgb_path, depth_path):
    """读取 RGB (RGB 序) 和深度 (米制 float32)。"""
    bgr = cv2.imread(rgb_path)
    if bgr is None:
        raise FileNotFoundError(rgb_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    depth = np.load(depth_path)
    return rgb, depth


def pseudo_label(rgb, depth, model_path=None):
    """用 seg_net 生成伪标签；失败则用深度前景兜底（全类别 1）。"""
    try:
        from core import seg_net as sn
        if model_path is None:
            cls_map, conf_map = sn.infer_ensemble(rgb, depth, with_conf=True)
        else:
            model = sn.load_model(model_path)
            cls_map, conf_map = sn.infer(model, rgb, depth, with_conf=True)
        return cls_map.astype(np.uint8), conf_map.astype(np.float32)
    except Exception as e:
        print(f"  [伪标签] seg_net 推理失败，用深度兜底: {e}")
        # 深度兜底：把有效深度区域都标成 1（前景）
        d_valid = (depth > 0.05) & (depth < 2.5)
        return d_valid.astype(np.uint8), d_valid.astype(np.float32)


class Annotator:
    """轻量级标注器：OpenCV 窗口 + 鼠标操作。"""

    def __init__(self, rgb, depth, init_mask, class_names, scale=1.0):
        self.rgb = rgb
        self.depth = depth
        self.mask = init_mask.copy()
        self.class_names = class_names  # ["背景", "手术刀", "止血钳", "镊子"]
        self.scale = scale
        self.current_cls = 1  # 默认第一个器械类
        self.brush = int(max(3, 10 * scale))
        self.drawing = False
        self.erasing = False
        self.last_xy = None
        self.dirty = True

        self.show(rgb)

    def show(self, rgb):
        """显示叠加了掩码的图像。"""
        h, w = rgb.shape[:2]
        display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        overlay = display.copy()

        # 为每个器械类画不同颜色的半透明覆盖
        colors = [(0, 0, 0), (0, 200, 0), (0, 100, 255), (255, 200, 0),
                  (200, 0, 200), (0, 200, 200), (255, 100, 0)]
        for i in range(1, len(self.class_names)):
            m = (self.mask == i).astype(np.uint8)
            if m.sum() > 0:
                c = colors[i % len(colors)]
                overlay[m > 0] = c

        display = cv2.addWeighted(overlay, 0.4, display, 0.6, 0)
        # 轮廓
        for i in range(1, len(self.class_names)):
            m = (self.mask == i).astype(np.uint8) * 255
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = colors[i % len(colors)]
            cv2.drawContours(display, contours, -1, c, 1)

        scale = self.scale
        if scale != 1.0:
            display = cv2.resize(display, (int(w * scale), int(h * scale)))

        # 顶部状态栏
        status = (f"[类 {self.current_cls}] {self.class_names[self.current_cls]}  "
                  f"brush={self.brush}  "
                  f"{'DIRTY' if self.dirty else 'SAVED'}")
        cv2.putText(display, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Annotate: SPACE=nxt B=prev S=save ESC=quit", display)

    def _to_img_coords(self, x, y):
        """显示坐标 → 图像坐标。"""
        return int(x / self.scale), int(y / self.scale)

    def _paint(self, x, y, cls):
        ix, iy = self._to_img_coords(x, y)
        if self.last_xy is None:
            # 单点圆
            cv2.circle(self.mask, (ix, iy), self.brush, cls, -1)
        else:
            lx, ly = self.last_xy
            lx, ly = self._to_img_coords(lx, ly)
            cv2.line(self.mask, (lx, ly), (ix, iy), cls, self.brush * 2)
        self.last_xy = (x, y)
        self.dirty = True

    def _erase(self, x, y):
        ix, iy = self._to_img_coords(x, y)
        if self.last_xy is None:
            cv2.circle(self.mask, (ix, iy), self.brush, 0, -1)
        else:
            lx, ly = self.last_xy
            lx, ly = self._to_img_coords(lx, ly)
            cv2.line(self.mask, (lx, ly), (ix, iy), 0, self.brush * 2)
        self.last_xy = (x, y)
        self.dirty = True

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.last_xy = None
            self._paint(x, y, self.current_cls)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.last_xy = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.erasing = True
            self.last_xy = None
            self._erase(x, y)
        elif event == cv2.EVENT_RBUTTONUP:
            self.erasing = False
            self.last_xy = None
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self._paint(x, y, self.current_cls)
            elif self.erasing:
                self._erase(x, y)

    def run(self):
        """主循环。返回 (mask, 是否保存过)。"""
        cv2.setMouseCallback("Annotate: SPACE=nxt B=prev S=save ESC=quit", self.mouse)
        while True:
            self.show(self.rgb)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord('q')):
                break
            elif ord('1') <= key < ord('0' + len(self.class_names)):
                self.current_cls = key - ord('0')
                print(f"  当前类: {self.current_cls} {self.class_names[self.current_cls]}")
            elif key == ord('=') or key == ord('+'):
                self.brush = min(50, self.brush + 2)
                print(f"  笔刷: {self.brush}")
            elif key == ord('-'):
                self.brush = max(1, self.brush - 2)
                print(f"  笔刷: {self.brush}")
            elif key == ord('c'):  # 清空当前类
                self.mask[self.mask == self.current_cls] = 0
                self.dirty = True
                print(f"  清空类 {self.current_cls}")
            elif key == ord('C'):  # 全部清空
                self.mask[:] = 0
                self.dirty = True
                print("  清空全部")
            elif key == ord('n') or key == 32:
                cv2.destroyWindow("Annotate: SPACE=nxt B=prev S=save ESC=quit")
                return self.mask, "next"
            elif key == ord('b'):
                cv2.destroyWindow("Annotate: SPACE=nxt B=prev S=save ESC=quit")
                return self.mask, "prev"
            elif key == ord('s'):
                self.dirty = False
                cv2.destroyWindow("Annotate: SPACE=nxt B=prev S=save ESC=quit")
                return self.mask, "saved"
        cv2.destroyWindow("Annotate: SPACE=nxt B=prev S=save ESC=quit")
        return self.mask, "quit"


def export_npz(rgb, depth, mask, out_path, class_keys):
    """导出训练格式 npz（裁剪到 256x256）。"""
    # 找掩码 bounding box 居中裁剪，固定 256x256
    h, w = rgb.shape[:2]
    target = 256
    # 先等比缩放到 target 可容纳的大小，再 center crop
    if max(h, w) > target:
        scale = target / max(h, w)
        nh, nw = int(h * scale), int(w * scale)
        rgb = cv2.resize(rgb, (nw, nh))
        depth = cv2.resize(depth, (nw, nh), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        h, w = nh, nw
    # center crop 到 target x target
    y0 = max(0, (h - target) // 2)
    x0 = max(0, (w - target) // 2)
    y1 = y0 + target
    x1 = x0 + target
    if h < target or w < target:
        # padding 到 target
        pad_h = max(0, (target - h) // 2)
        pad_w = max(0, (target - w) // 2)
        rgb = cv2.copyMakeBorder(rgb, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=0)
        depth = cv2.copyMakeBorder(depth, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=0)
        mask = cv2.copyMakeBorder(mask, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=0)
        rgb = rgb[:target, :target]
        depth = depth[:target, :target]
        mask = mask[:target, :target]
    else:
        rgb = rgb[y0:y1, x0:x1]
        depth = depth[y0:y1, x0:x1]
        mask = mask[y0:y1, x0:x1]

    # 构造 labels(N,5) 格式：每个连通域 [cls_id, cx, cy, w, h]
    from core import real_data as rd
    labels = []
    n_labels, label_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for lbl_id in range(1, n_labels):
        cls_id = int(label_map[mask == lbl_id][0])
        if cls_id == 0:
            continue
        area = int(stats[lbl_id, cv2.CC_STAT_AREA])
        if area < 10:
            continue
        x, y, bw, bh = stats[lbl_id, cv2.CC_STAT_LEFT], stats[lbl_id, cv2.CC_STAT_TOP], \
                       stats[lbl_id, cv2.CC_STAT_WIDTH], stats[lbl_id, cv2.CC_STAT_HEIGHT]
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        labels.append([cls_id, cx, cy, bw, bh])

    np.savez_compressed(out_path,
                        rgb=rgb.astype(np.uint8),
                        depth=depth.astype(np.float16),   # fp16 省空间
                        mask=mask.astype(np.uint8),
                        labels=np.array(labels, dtype=np.float32) if labels else np.zeros((0, 5), np.float32),
                        schema_version=rd.SCHEMA_VERSION,
                        class_keys=list(class_keys))
    return out_path


def main():
    args = parse_args()
    input_dir = args.input_dir
    if not os.path.isdir(input_dir):
        print(f"❌ 输入目录不存在: {input_dir}")
        sys.exit(1)

    output_dir = args.out or os.path.join(input_dir, "labeled")
    os.makedirs(output_dir, exist_ok=True)

    from core import tool_registry
    class_names = tool_registry.REGISTRY.class_names(enabled_only=True)
    class_keys = tool_registry.REGISTRY.class_keys(enabled_only=True)
    n_classes = len(class_names)
    print(f"✓ 注册表: {n_classes} 类 {class_names}")

    frames = find_frames(input_dir)
    print(f"✓ 找到 {len(frames)} 帧待标注")
    if not frames:
        print("❌ 没有待处理的帧")
        sys.exit(1)

    idx = 0
    saved_count = 0
    while 0 <= idx < len(frames):
        fidx, rgb_path, depth_path = frames[idx]
        print(f"\n--- [{idx + 1}/{len(frames)}] frame_{fidx:04d} ---")
        rgb, depth = load_frame(rgb_path, depth_path)

        # 伪标签
        if args.skip_pseudo:
            init_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        else:
            print("  生成伪标签...")
            init_mask, _ = pseudo_label(rgb, depth, args.model_path)

        print("  打开标注界面：左键画，右键擦，数字键切类，空格下帧，s 保存，Esc 退出")
        annotator = Annotator(rgb, depth, init_mask, class_names, scale=args.scale)
        final_mask, action = annotator.run()

        if action == "quit":
            print("[退出]")
            break
        elif action in ("next", "prev", "saved"):
            # 保存标注结果
            out_npz = os.path.join(output_dir, f"frame_{fidx:04d}.npz")
            export_npz(rgb, depth, final_mask, out_npz, class_keys)
            saved_count += 1
            print(f"  ✓ 已导出 {out_npz}")

            if action == "next":
                idx += 1
            elif action == "prev":
                idx = max(0, idx - 1)
            elif action == "saved":
                # s 保存后也进下帧
                idx += 1

    print(f"\n✓ 完成：共保存 {saved_count} 帧标注到 {output_dir}")
    print(f"  可用 train_seg_net.py --data {output_dir} 训练")


if __name__ == "__main__":
    main()
