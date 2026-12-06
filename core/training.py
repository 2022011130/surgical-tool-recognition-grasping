# -*- coding: utf-8 -*-
"""训练运行时与正式数据划分工具（不依赖具体网络）。"""
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from contextlib import nullcontext

import numpy as np
import torch


def load_config(path=None):
    """读取 YAML/JSON 配置；空路径返回空字典。"""
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        if path.lower().endswith(".json"):
            data = json.load(f)
        else:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError("YAML 配置需要安装 PyYAML，或改用 JSON") from exc
            data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("训练配置顶层必须是键值映射")
    return data


def config_value(config, section, key, default=None):
    value = config.get(section, {})
    if isinstance(value, dict) and key in value:
        return value[key]
    return config.get(key, default)


def parse_seeds(value):
    if value is None:
        return []
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    if isinstance(value, str):
        values = [v.strip() for v in value.split(",") if v.strip()]
    else:
        values = value
    seeds = [int(v) for v in values]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds 必须是非空且不重复的整数列表")
    return seeds


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(spec="auto"):
    spec = str(spec or "auto").lower()
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但当前 PyTorch 不可用 CUDA；请安装匹配驱动的 CUDA 版 PyTorch")
    device = torch.device(spec)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"暂不支持的训练设备: {spec}")
    return device


def device_report(device):
    report = {"device": str(device), "torch": torch.__version__,
              "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        report.update({"cuda_device": idx, "gpu_name": props.name,
                       "compute_capability": f"{props.major}.{props.minor}",
                       "gpu_total_memory_gb": round(props.total_memory / 1024 ** 3, 3),
                       "cuda_runtime": torch.version.cuda})
    return report


def gpu_self_test(device):
    """在目标设备执行一次真实前向/反向，不用 is_available 冒充可用性。"""
    report = device_report(device)
    if device.type != "cuda":
        report["self_test"] = "not_applicable_cpu"
        return report
    try:
        torch.cuda.empty_cache()
        x = torch.randn(2, 4, 32, 32, device=device, requires_grad=True)
        layer = torch.nn.Conv2d(4, 8, 3, padding=1).to(device)
        layer(x).square().mean().backward()
        torch.cuda.synchronize(device)
        report["self_test"] = "passed_forward_backward"
        report["self_test_allocated_mb"] = round(torch.cuda.memory_allocated(device) / 1024 ** 2, 3)
        del x, layer
        torch.cuda.empty_cache()
    except Exception as exc:
        report["self_test"] = "failed"
        report["error"] = str(exc)
        raise RuntimeError(f"CUDA 前向/反向自检失败: {exc}") from exc
    return report


def amp_context(device, enabled):
    enabled = bool(enabled and device.type == "cuda")
    return torch.autocast(device_type="cuda", dtype=torch.float16) if enabled else nullcontext()


def make_grad_scaler(device, enabled):
    enabled = bool(enabled and device.type == "cuda")
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def validate_training_gate(n_train, n_val, batch, min_train=1, min_val=1):
    batch = int(batch)
    if batch <= 0:
        raise ValueError("batch 必须为正整数")
    if int(n_train) < max(int(min_train), batch):
        raise ValueError(f"训练样本不足: {n_train}，至少需要 max(min_train={min_train}, batch={batch})")
    if int(n_val) < int(min_val):
        raise ValueError(f"验证样本不足: {n_val}，至少需要 {min_val}")
    if int(n_train) // batch < 1:
        raise ValueError("drop_last 后没有任何训练 batch，已拒绝保存权重")


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_meta(path):
    import json as _json
    meta = {}
    with np.load(path, allow_pickle=False) as z:
        if "meta" in z:
            raw = str(z["meta"])
            meta = _json.loads(raw)
        mask = z["mask"] if "mask" in z else None
    if not meta:
        session_path = os.path.join(os.path.dirname(path), "session.json")
        if os.path.exists(session_path):
            with open(session_path, encoding="utf-8") as f:
                meta = _json.load(f)
    missing = [k for k in ("session_id", "pose_bin") if not meta.get(k)]
    if not (meta.get("split_tool_instance") or meta.get("tool_instance")):
        missing.append("split_tool_instance/tool_instance")
    if not (meta.get("split_lighting") or meta.get("lighting")):
        missing.append("split_lighting/lighting")
    if missing:
        raise ValueError(f"正式划分缺少元信息 {missing}: {path}；请使用新版采集器或补齐 session.json/meta")
    classes = sorted(int(c) for c in np.unique(mask) if c > 0) if mask is not None else []
    return {"session_id": str(meta["session_id"]),
            "tool_instance": str(meta.get("split_tool_instance") or meta["tool_instance"]),
            "lighting": str(meta.get("split_lighting") or meta["lighting"]),
            "pose_bin": str(meta["pose_bin"]), "classes": classes}


def _distribution(records, indices):
    result = {"frames": len(indices), "sessions": len({records[i]["session_id"] for i in indices})}
    for key in ("tool_instance", "lighting", "pose_bin"):
        result[key] = dict(sorted(Counter(records[i][key] for i in indices).items()))
    result["class_frames"] = dict(sorted(Counter(c for i in indices for c in records[i]["classes"]).items()))
    return result


def _write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)


def _load_frozen_split(files, root, manifest_path):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("mode") != "session_stratified":
        raise ValueError(f"不是正式场次划分清单: {manifest_path}")
    by_rel = {os.path.normcase(os.path.relpath(path, root)): i for i, path in enumerate(files)}
    result = {}
    for key in ("train", "validation", "test"):
        indices = []
        for item in manifest["splits"][key]:
            rel = os.path.normcase(item["path"])
            if rel not in by_rel:
                raise ValueError(f"冻结清单文件在当前数据中不存在: {item['path']}")
            indices.append(by_rel[rel])
        result[key] = indices
    all_idx = sum(result.values(), [])
    if len(all_idx) != len(files) or len(set(all_idx)) != len(files):
        raise ValueError("冻结清单与当前文件集合不一致，或训练/验证/测试存在交叉")
    for item in manifest["splits"]["test"]:
        path = files[by_rel[os.path.normcase(item["path"])]]
        if _file_sha256(path) != item["sha256"]:
            raise ValueError(f"冻结测试文件内容已改变: {item['path']}")
    return result, manifest


def formal_session_split(files, manifest_path, seed=0, val_fraction=0.1, test_fraction=0.1):
    """按 session 隔离并分层；已有清单时逐字节校验冻结测试集。"""
    files = [os.path.abspath(f) for f in sorted(files)]
    if len(files) < 3:
        raise ValueError("正式划分至少需要 3 帧/场次")
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("val/test 比例必须大于 0，且两者之和小于 1")
    root = os.path.commonpath([os.path.dirname(f) for f in files])
    if os.path.exists(manifest_path):
        return _load_frozen_split(files, root, manifest_path)

    records = [_frame_meta(f) for f in files]
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        groups[rec["session_id"]].append(i)
    if len(groups) < 3:
        raise ValueError("正式划分至少需要 3 个独立 session，避免连续帧跨集合")

    rng = np.random.RandomState(int(seed))
    names = list(groups)
    rng.shuffle(names)
    names.sort(key=lambda k: len(groups[k]), reverse=True)
    fractions = {"train": 1.0 - val_fraction - test_fraction,
                 "validation": val_fraction, "test": test_fraction}
    targets = {k: len(files) * v for k, v in fractions.items()}
    current = {k: 0 for k in fractions}
    result = {k: [] for k in fractions}

    # 先保证验证/测试非空，再按目标容量和分层分布贪心分配完整 session。
    preassign = {names[0]: "test", names[1]: "validation"}
    strata_totals = Counter()
    group_strata = {}
    for name in names:
        counter = Counter()
        for i in groups[name]:
            rec = records[i]
            for key in ("tool_instance", "lighting", "pose_bin"):
                counter[f"{key}:{rec[key]}"] += 1
            for cls in rec["classes"]:
                counter[f"class:{cls}"] += 1
        group_strata[name] = counter
        strata_totals.update(counter)

    def cost(split, name):
        size = len(groups[name])
        size_cost = ((current[split] + size - targets[split]) / max(1.0, targets[split])) ** 2
        distribution_cost = 0.0
        assigned = result[split] + groups[name]
        present = Counter(stratum for i in assigned for stratum in group_strata[records[i]["session_id"]])
        for stratum, count in group_strata[name].items():
            target = strata_totals[stratum] * fractions[split]
            distribution_cost += ((present[stratum] - target) / max(1.0, target)) ** 2 * count
        return size_cost + 0.05 * distribution_cost

    for name in names:
        split = preassign.get(name)
        if split is None:
            split = min(fractions, key=lambda k: (cost(k, name), current[k] / max(1.0, targets[k]), k))
        result[split].extend(groups[name])
        current[split] += len(groups[name])
    for key in result:
        result[key] = sorted(result[key])

    split_payload = {}
    for key, indices in result.items():
        items = []
        for i in indices:
            item = {"path": os.path.relpath(files[i], root), **records[i]}
            if key == "test":
                item["sha256"] = _file_sha256(files[i])
            items.append(item)
        split_payload[key] = items
    manifest = {"schema_version": 1, "mode": "session_stratified", "seed": int(seed),
                "fractions": fractions, "group_key": "session_id",
                "leakage_policy": "同一场次的全部连续帧只能属于一个集合；测试文件 SHA256 冻结",
                "splits": split_payload,
                "distribution": {k: _distribution(records, v) for k, v in result.items()}}
    _write_json(manifest_path, manifest)
    return result, manifest


def seeded_output(path, seed, multiple):
    if not multiple:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}_seed{int(seed)}{ext}"


def write_model_card(weight_path, payload):
    """权重旁同时保存机器可读卡片和简短人读卡片。"""
    card_json = weight_path + ".model_card.json"
    _write_json(card_json, payload)
    lines = ["# 模型卡片", "", f"- 权重: `{os.path.basename(weight_path)}`",
             f"- 模型: `{payload.get('model', 'unknown')}`",
             f"- 随机种子: `{payload.get('seed')}`",
             f"- 数据性质: `{payload.get('data_domain', 'synthetic')}`",
             "- 限制: 合成/仿真指标不等于真机指标；未通过评审不得启用新器械。", "",
             "## 最终验证指标", "", "```json",
             json.dumps(payload.get("metrics", {}), ensure_ascii=False, indent=2), "```", ""]
    with open(weight_path + ".model_card.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return card_json
