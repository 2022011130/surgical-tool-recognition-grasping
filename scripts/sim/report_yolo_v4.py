# -*- coding: utf-8 -*-
"""整理 v4（yolov8s-seg，4 类）冻结 test 的正式评审报告（离线，无需 GPU）。

数据来源：runs/yolo_seg_4cls_contour_v4/seed_*/frozen_test_metrics.json
（含逐类 AP、IoU50 混淆矩阵、反光/孔洞/接触等分层指标）

输出：
  <out>/v4_eval_report.json  聚合后的逐类 AP、混淆矩阵、分层对比
  <out>/v4_eval_report.md    可直接放进评审材料的表格版

边界：冻结 test 为仿真数据；其中 depth_holes 层覆盖全部 40 帧、
no_depth_holes=0，因此“无孔洞”结论不可由本测试集外推。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CLASSES = ("scalpel", "hemostat", "forceps", "scissors")
CN = {"scalpel": "手术刀", "hemostat": "止血钳", "forceps": "镊子", "scissors": "手术剪"}


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = statistics.fmean(xs)
    s = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, s


def load_seeds(run_dir: Path):
    out = []
    for p in sorted(run_dir.glob("seed_*/frozen_test_metrics.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="v4 冻结 test 正式评审报告（离线）")
    ap.add_argument("--runs", default="runs/yolo_seg_4cls_contour_v4")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run_dir = (ROOT / args.runs).resolve()
    metrics = load_seeds(run_dir)
    if not metrics:
        print(f"[v4] 未找到 {run_dir}/seed_*/frozen_test_metrics.json", flush=True)
        return 2
    out_dir = Path(args.out) if args.out else (
        ROOT / "logs" / f"yolo_v4_review_{time.strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 逐类 AP（mean ± std，n=seed 数）----
    per_class = {}
    for cls in CLASSES:
        ap50 = [m["per_class"][cls]["AP50"] for m in metrics]
        ap = [m["per_class"][cls]["AP50_95"] for m in metrics]
        m50, s50 = mean_std(ap50)
        m, s = mean_std(ap)
        per_class[cls] = {"AP50_mean": m50, "AP50_std": s50,
                          "AP50_95_mean": m, "AP50_95_std": s,
                          "per_seed": [{"AP50": a, "AP50_95": b}
                                       for a, b in zip(ap50, ap)]}
    overall = {
        "AP50": mean_std([m["mask_AP50"] for m in metrics]),
        "AP50_95": mean_std([m["mask_AP50_95"] for m in metrics]),
    }

    # ---- 混淆矩阵（3 seed 求和；行=GT，列=预测）----
    labels = metrics[0]["confusion_labels"]
    mat = [[0] * len(labels) for _ in labels]
    for m in metrics:
        for i, row in enumerate(m["confusion_matrix_iou50"]):
            for j, v in enumerate(row):
                mat[i][j] += int(v)
    row_norm = []
    for i, row in enumerate(mat):
        tot = sum(row)
        row_norm.append([round(v / tot, 4) if tot else 0.0 for v in row])

    # ---- 分层：反光/孔洞/接触 ----
    strata = {}
    for key in ("specular_highlight", "no_specular_highlight",
                "depth_holes", "no_depth_holes", "contact", "non_contact"):
        vals50 = [m["strata"][key]["mask_AP50"] for m in metrics if key in m.get("strata", {})]
        vals = [m["strata"][key]["mask_AP50_95"] for m in metrics if key in m.get("strata", {})]
        frames = [m["strata"][key]["frames"] for m in metrics if key in m.get("strata", {})]
        m50, s50 = mean_std(vals50)
        m, s = mean_std(vals)
        strata[key] = {"frames": frames[0] if frames else None,
                       "AP50_mean": m50, "AP50_std": s50,
                       "AP50_95_mean": m, "AP50_95_std": s}

    spec_gap = None
    if strata["specular_highlight"]["AP50_mean"] is not None and \
            strata["no_specular_highlight"]["AP50_mean"] is not None:
        spec_gap = (strata["specular_highlight"]["AP50_mean"]
                    - strata["no_specular_highlight"]["AP50_mean"])

    payload = {
        "kind": "yolo_v4_frozen_test_review",
        "note": ("仿真冻结 test；depth_holes 覆盖全部帧、no_depth_holes=0，"
                 "无孔洞场景不可由本测试集外推。不是真机精度。"),
        "seeds": len(metrics),
        "test_frames": metrics[0]["frames"],
        "test_instances": metrics[0]["gt_instances"],
        "overall": overall,
        "per_class": per_class,
        "confusion_labels": labels,
        "confusion_orientation": metrics[0].get("confusion_orientation"),
        "confusion_matrix_sum": mat,
        "confusion_matrix_row_normalized": row_norm,
        "strata": strata,
        "specular_minus_nospecular_AP50": spec_gap,
    }
    (out_dir / "v4_eval_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# v4 冻结 test 评审报告（{len(metrics)} seeds）", "",
             f"- 测试帧：{metrics[0]['frames']}，GT 实例：{metrics[0]['gt_instances']}",
             f"- 总体 mask AP50：{overall['AP50'][0]:.4f} ± {overall['AP50'][1]:.4f}",
             f"- 总体 mask AP50:95：{overall['AP50_95'][0]:.4f} ± {overall['AP50_95'][1]:.4f}",
             "", "## 逐类 AP", ""]
    lines.append(md_table(
        ["类别", "AP50", "AP50:95"],
        [[f"{CN[c]}({c})", f"{per_class[c]['AP50_mean']:.4f} ± {per_class[c]['AP50_std']:.4f}",
          f"{per_class[c]['AP50_95_mean']:.4f} ± {per_class[c]['AP50_95_std']:.4f}"]
         for c in CLASSES]))
    lines += ["", "## 混淆矩阵（IoU50，3 seed 求和；行=GT，列=预测）", "",
              "> " + (payload["confusion_orientation"] or ""), ""]
    lines.append(md_table(["GT \\ Pred"] + labels,
                          [[labels[i]] + mat[i] for i in range(len(labels))]))
    lines += ["", "行归一化（召回视角）：", ""]
    lines.append(md_table(["GT \\ Pred"] + labels,
                          [[labels[i]] + [f"{v*100:.1f}%" for v in row_norm[i]]
                           for i in range(len(labels))]))
    lines += ["", "## 反射/孔洞/接触分层", ""]
    rows = []
    for key in ("specular_highlight", "no_specular_highlight", "depth_holes",
                "no_depth_holes", "contact", "non_contact"):
        s = strata[key]
        rows.append([key, s["frames"],
                     "—" if s["AP50_mean"] is None else f"{s['AP50_mean']:.4f}",
                     "—" if s["AP50_95_mean"] is None else f"{s['AP50_95_mean']:.4f}"])
    lines.append(md_table(["分层", "帧数", "AP50", "AP50:95"], rows))
    if spec_gap is not None:
        lines.append(f"\n反光层 − 无放光层 AP50 差：**{spec_gap:+.4f}**")
    lines += ["", "## 限制", "",
              "- 冻结 test 的 `depth_holes` 覆盖全部 40 帧，`no_depth_holes=0`；"
              "本报告不能给出“无孔洞”场景结论。",
              "- 混淆矩阵为 IoU50 实例匹配统计，类别间形近（镊子/剪刀）混淆明显。",
              "- 仿真数据，不能当作真机精度。", ""]
    (out_dir / "v4_eval_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[v4] 报告 -> {out_dir / 'v4_eval_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
