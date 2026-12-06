# -*- coding: utf-8 -*-
"""程序化几何 → STL「合成网格」→ 模板渲染 → ICP → ADD-S 全链路（合成验证）。

⚠️ 明确边界：这里的网格来自 core.tool_model 的程序化图元（box/cylinder），
不是 CAD，也不是经人工检查的多视角网格。本脚本只验证 ``pose6d`` 的数据接口与
「渲染→点云→ICP→ADD-S」数学链路是否跑通，**不能作为真实 6D 精度结论**，
真实精度必须等 CAD/真实 RGB-D 数据后重测。

流程：
1) 把 TOOL_SPECS_B 的部件三角化，导出 ASCII STL（合成网格）。
2) 用 PyBullet 以同一网格做视觉体，多视角渲染模板点云（canonical 位姿）。
3) 在随机 GT 位姿下渲染带噪声/离群点的场景点云。
4) 从扰动初值做点到点 ICP（Kabsch + 邻域裁剪），估计 T_est。
5) 用 core.grasp_6d.pose6d_errors 计算 ADD / ADD-S / 平移误差 / 旋转误差。

输出：<out>/mesh/<tool>.stl、<out>/summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pybullet as p  # noqa: E402

from core import grasp_6d  # noqa: E402
from core import tool_model  # noqa: E402


# ---------------- 网格三角化 ----------------
def _box_mesh(half):
    hx, hy, hz = half
    v = np.array([[sx * hx, sy * hy, sz * hz]
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    # 顶点顺序：(-,-,-),(-,-,+),(-,+,-),(-,+,+),(+,-,-),(+,-,+),(+,+,-),(+,+,+)
    f = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6),
         (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3),
         (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    return v, np.array(f, int)


def _cylinder_mesh(radius, height, segments=20):
    hz = height / 2.0
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(ang), radius * np.sin(ang)], axis=1)
    bottom = np.column_stack([ring, np.full(segments, -hz)])
    top = np.column_stack([ring, np.full(segments, hz)])
    verts = np.vstack([bottom, top,
                       [[0, 0, -hz]], [[0, 0, hz]]])
    faces = []
    cb, ct = 2 * segments, 2 * segments + 1
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, segments + j))
        faces.append((i, segments + j, segments + i))
        faces.append((cb, j, i))
        faces.append((ct, segments + i, segments + j))
    return verts, np.array(faces, int)


def _part_mesh(part):
    typ = part.get("type", "box")
    if typ == "box":
        v, f = _box_mesh(part.get("half", [0.005, 0.005, 0.005]))
    elif typ == "cylinder":
        v, f = _cylinder_mesh(float(part.get("radius", 0.005)),
                              float(part.get("height", 0.005)))
    else:  # 其它图元用等效小盒近似（器械 B 档当前只用 box/cylinder）
        h = part.get("half", [part.get("radius", 0.004)] * 3)
        v, f = _box_mesh(h)
    pos = np.asarray(part.get("pos", [0, 0, 0]), float)
    euler = part.get("euler")
    if euler:
        q = p.getQuaternionFromEuler(euler)
        R = np.array(p.getMatrixFromQuaternion(q)).reshape(3, 3)
        v = v @ R.T
    return v + pos, f


def spec_mesh(spec):
    verts, faces, off = [], [], 0
    for part in spec["parts"]:
        v, f = _part_mesh(part)
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    return np.vstack(verts), np.vstack(faces)


def write_stl(path: Path, verts: np.ndarray, faces: np.ndarray, name: str):
    """写二进制 STL（PyBullet 的 STL 导入器对 ASCII 支持不稳定）。"""
    import struct

    path.parent.mkdir(parents=True, exist_ok=True)
    tris = np.asarray(verts, float)[np.asarray(faces, int)]  # (M,3,3)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(normals, axis=1)
    ln[ln < 1e-12] = 1.0
    normals /= ln[:, None]
    header = f"synthetic mesh: {name}".encode("ascii")[:80].ljust(80, b" ")
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(faces)))
        for n, tri in zip(normals, tris):
            fh.write(struct.pack("<12fH", *n, *tri[0], *tri[1], *tri[2], 0))


# ---------------- 渲染 ----------------
def _cam_basis(eye, target, up=(0, 0, 1)):
    eye = np.asarray(eye, float)
    fwd = np.asarray(target, float) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, float))
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    return eye, right, up2, fwd


def _render_points(body_id, eye, target, fov=45.0, w=480, h=360):
    view = p.computeViewMatrix(list(eye), list(target), [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov, w / h, 0.01, 5.0)
    _, _, _, dep, _ = p.getCameraImage(w, h, view, proj,
                                       renderer=p.ER_TINY_RENDERER)
    dep = np.reshape(np.array(dep, np.float32), (h, w))
    lin = 5.0 * 0.01 / (5.0 - (5.0 - 0.01) * dep)
    ys, xs = np.nonzero((lin > 0.05) & (lin < 2.0))
    if not len(xs):
        return np.zeros((0, 3))
    z = lin[ys, xs]
    eye, right, up2, fwd = _cam_basis(eye, target)
    fy = (h / 2.0) / math.tan(math.radians(fov) / 2.0)
    fx = fy
    cx, cy = w / 2.0, h / 2.0
    xc = (xs - cx) / fx * z
    yc = -(ys - cy) / fy * z
    return (eye[None, :] + xc[:, None] * right[None, :]
            + yc[:, None] * up2[None, :] + z[:, None] * fwd[None, :])


def _orbit_views(center, radius=0.42, n=6):
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n
        eye = np.array([center[0] + radius * math.cos(a),
                        center[1] + radius * math.sin(a),
                        center[2] + 0.22])
        out.append((eye, np.asarray(center, float)))
    return out


# ---------------- ICP ----------------
def _kabsch(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, md - R @ ms


def icp(template, scene, T0, iters=60, trim=0.8):
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(scene)
        query = lambda x: (tree.query(x)[1])
    except Exception:  # 无 scipy 时暴力最近邻（点数小可接受）
        def query(x):
            idx = np.zeros(len(x), int)
            for i, pt in enumerate(x):
                idx[i] = int(np.argmin(np.linalg.norm(scene - pt, axis=1)))
            return idx

    T = np.array(T0, float)
    prev = None
    for _ in range(iters):
        src = template @ T[:3, :3].T + T[:3, 3]
        dst = scene[query(src)]
        d = np.linalg.norm(src - dst, axis=1)
        keep = d <= np.quantile(d, trim)
        R, t = _kabsch(src[keep], dst[keep])
        T_new = np.eye(4)
        T_new[:3, :3] = R @ T[:3, :3]
        T_new[:3, 3] = R @ T[:3, 3] + t
        delta = float(np.linalg.norm(T_new - T))
        T = T_new
        if prev is not None and delta < 1e-7:
            break
        prev = T
    return T


def _rotz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    return R


def run_tool(tool: str, spec: dict, out_dir: Path, rng, samples=6, views=6):
    # 每个器械独立场景，先清空上一个器械的渲染体，避免串景
    for i in range(p.getNumBodies() - 1, -1, -1):
        p.removeBody(p.getBodyUniqueId(i))
    verts, faces = spec_mesh(spec)
    stl_path = out_dir / "mesh" / f"{tool}.stl"
    write_stl(stl_path, verts, faces, tool)
    center_local = verts.mean(0)
    body_pos = np.array([0.5, 0.5, 0.2]) - center_local
    quat_id = [0, 0, 0, 1]

    # 用导出的 STL 做视觉体渲染；失败则回退到相同程序化图元
    body = None
    try:
        vis = p.createVisualShape(p.GEOM_MESH, fileName=str(stl_path),
                                  rgbaColor=[0.75, 0.75, 0.8, 1])
        body = p.createMultiBody(0, -1, vis)
        p.resetBasePositionAndOrientation(body, body_pos.tolist(), quat_id)
        p.stepSimulation()
        probe = _render_points(body, [0.5, 0.15, 0.55], [0.5, 0.5, 0.2])
        if len(probe) < 50:
            raise RuntimeError("STL 渲染点过少")
        render_source = "stl_mesh"
    except Exception:
        if body is not None:
            p.removeBody(body)
        body = tool_model.create_body(spec, body_pos.tolist(), 0.0)
        render_source = "primitive_fallback"

    # 模板：canonical 位姿多视角渲染
    tmpl = []
    for eye, tgt in _orbit_views([0.5, 0.5, 0.2], n=views):
        tmpl.append(_render_points(body, eye, tgt))
    template = np.vstack([t for t in tmpl if len(t)]) - body_pos
    if len(template) < 100:
        raise RuntimeError(f"{tool}: 模板点云过少（{len(template)}）")

    results = []
    for k in range(samples):
        yaw = float(rng.uniform(-180, 180))
        delta = rng.uniform(-0.012, 0.012, 3)
        T_gt = _rotz(yaw)
        T_gt[:3, 3] = body_pos + delta
        q = p.getQuaternionFromEuler([0, 0, math.radians(yaw)])
        p.resetBasePositionAndOrientation(body, T_gt[:3, 3].tolist(), q)
        p.stepSimulation()
        scene_center = T_gt[:3, :3] @ center_local + T_gt[:3, 3]
        scene_views = [_render_points(body, eye, tgt)
                       for eye, tgt in _orbit_views(scene_center, radius=0.40, n=4)]
        scene = np.vstack([s for s in scene_views if len(s)])
        scene += rng.normal(0, 0.0008, scene.shape)
        n_out = max(1, int(0.03 * len(scene)))
        lo, hi = scene.min(0) - 0.02, scene.max(0) + 0.02
        scene = np.vstack([scene, rng.uniform(lo, hi, (n_out, 3))])

        # 扰动初值：绕器械自身原点再转 6°（不能绕世界原点转，否则 0.5m 力臂会带来 50mm 平移）
        T0 = T_gt @ _rotz(6.0)
        T0[:3, 3] += np.array([0.010, -0.008, 0.006])
        T_est = icp(template, scene, T0)
        err = grasp_6d.pose6d_errors(T_gt, T_est, verts)
        results.append({"sample": k, "yaw_deg": round(yaw, 2),
                        **{k2: float(v) for k2, v in err.items()},
                        "hit_5cm_5deg": bool(
                            err["translation_error_m"] <= 0.05
                            and err["add_s_rotation_error_deg"] <= 5.0)})

    adds = np.array([r["add_s_m"] for r in results])
    return {
        "tool": tool,
        "stl": str(stl_path),
        "mesh_vertices": int(len(verts)),
        "mesh_triangles": int(len(faces)),
        "render_source": render_source,
        "template_points": int(len(template)),
        "samples": results,
        "mean_add_s_m": float(adds.mean()),
        "median_add_s_m": float(np.median(adds)),
        "hit_rate_5cm_5deg": float(np.mean([r["hit_5cm_5deg"] for r in results])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="合成网格 6D 链路验证（非真实精度）")
    ap.add_argument("--tools", default="scalpel,hemostat,forceps,scissors")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "logs" / f"pose6d_synthetic_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    p.connect(p.DIRECT)
    p.setGravity(0, 0, 0)
    rng = np.random.RandomState(args.seed)
    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    reports = []
    try:
        for tool in tools:
            rep = run_tool(tool, tool_model.TOOL_SPECS_B[tool], out_dir, rng,
                           samples=args.samples, views=args.views)
            reports.append(rep)
            print(f"[pose6d] {tool}: ADD-S mean={rep['mean_add_s_m']*1000:.2f}mm "
                  f"hit={rep['hit_rate_5cm_5deg']*100:.0f}% "
                  f"({rep['render_source']}, {rep['template_points']} pts)", flush=True)
    finally:
        p.disconnect()

    payload = {
        "validation_type": "synthetic_mesh_only",
        "caveat": ("程序化几何导出的 STL 合成网格；仅验证 pose6d 接口与"
                   "模板渲染→ICP→ADD-S 链路，不代表真实 6D 精度。"
                   "真实精度需 CAD/多视角网格与真实 RGB-D 重测。"),
        "mesh_source": "core.tool_model.TOOL_SPECS_B (procedural box/cylinder)",
        "icp": "point-to-point Kabsch + trim 0.8 + 3% uniform outliers + 0.8mm noise",
        "initial_guess": "GT yaw+6deg, translation +(10,-8,6)mm",
        "thresholds": {"translation_m": 0.05, "rotation_deg": 5.0},
        "seed": args.seed,
        "tools": reports,
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[pose6d] 汇总已写入 {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
