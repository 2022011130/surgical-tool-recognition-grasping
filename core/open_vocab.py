# -*- coding: utf-8 -*-
"""开放词汇定位：用自然语言描述定位器械，替代固定的三类分割。

## 两条路径

1) **规则回退（默认，零依赖）**
   把指令里的"工具名 + 属性"（带环 / 细长 / 蓝色 / 金属 …）映射到注册表类别，
   再用颜色分割或分割网络给出的候选掩码做属性打分，返回最像的候选。
   适合"那个带环的钳子""左边那个细长的"这类不点名的指代。

2) **神经后端（可选，惰性导入）**
   - ``clip``  ：用 CLIP 对候选掩码裁剪图做文本重排（需 open_clip + 权重）
   - ``gdino`` ：用 Grounding DINO 直接文本定位（需 transformers + 权重）
   依赖或权重缺失时 ``available()`` 返回 False 并打印明确提示；
   ``core.perception.detect_tools`` 会自动回退到 ``color`` / ``net``，主流程不中断。

## 统一返回

    detect(rgb, depth, text, mask_source="color") -> [{mask, score, label}] | None

    None 表示后端不可用（调用方应回退）；[] 表示后端可用但没匹配到。
    label 为注册表类别 key（如 ``hemostat``），mask 为 bool[H,W]。

## 环境变量

    OPEN_VOCAB_BACKEND       rule | clip | gdino   （默认 rule）
    OPEN_VOCAB_MIN_SCORE     候选最低分（默认 0.15）
    OPEN_VOCAB_CLIP_MODEL    CLIP 模型名（默认 ViT-B-32）
    OPEN_VOCAB_CLIP_WEIGHTS  CLIP 预训练权重名/路径（默认 openai）
    OPEN_VOCAB_GDINO_MODEL   Grounding DINO 模型（默认优先用本地
                             data/models/grounding-dino-tiny，缺失时用
                             IDEA-Research/grounding-dino-tiny）
    OPEN_VOCAB_PIXEL_ROI     可选检测窗口 x0,y0,x1,y1（全图像素，x1/y1 不含）
    OPEN_VOCAB_FINE_MASK     box（默认矩形）| metal（框内金属精细轮廓，失败不返回矩形）
"""
import os

import cv2
import numpy as np

MIN_SCORE = float(os.environ.get("OPEN_VOCAB_MIN_SCORE", "0.15"))

# 本地权重目录（scripts/download 或手动下载到此）；存在时优先于 Hub 模型名，
# 避免离线环境下 from_pretrained 卡在联网。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCAL_GDINO_DIR = os.path.join(_ROOT, "data", "models", "grounding-dino-tiny")

# 每类只提示一次，避免相机每帧刷屏
_WARNED = set()


def _warn_once(tag, msg):
    if tag in _WARNED:
        return
    _WARNED.add(tag)
    print(f"  [开放词汇] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 文本 → 类别 + 属性
# ---------------------------------------------------------------------------
_COLOR_KWS = {
    "蓝": ("blue",),
    "金": ("gold",),
    "黄": ("gold",),
    "灰": ("gray",),
    "黑": ("dark",),
    "红": ("red",),
    "银": ("metal", "gray"),
}
_RING_KWS = ("带环", "有环", "环状", "圆环", "环")
_LONG_KWS = ("细长", "长条", "很长", "较长")
_SHORT_KWS = ("短", "小巧")
_METAL_KWS = ("金属", "银色", "不锈钢", "很亮", "发亮")

_COLOR_RANGES = {
    "blue": ((100, 60, 40), (130, 255, 255)),
    "gold": ((18, 45, 70), (50, 225, 255)),
    "gray": ((0, 0, 55), (180, 45, 255)),
    "dark": ((0, 0, 0), (180, 255, 60)),
    "metal": ((0, 0, 120), (180, 60, 255)),
}


def resolve_query(text):
    """把一句指代解析成 (类别 key 或 None, 属性集合)。"""
    from core import vla   # 惰性导入，避免模块级循环依赖

    tn = vla.normalize(text or "")
    key = vla.match_tool(text or "")
    attrs = set()
    for kw, names in _COLOR_KWS.items():
        if kw in tn:
            attrs.update(names)
    if any(kw in tn for kw in _RING_KWS):
        attrs.add("ring")
    if any(kw in tn for kw in _LONG_KWS):
        attrs.add("long")
    if any(kw in tn for kw in _SHORT_KWS):
        attrs.add("short")
    if any(kw in tn for kw in _METAL_KWS):
        attrs.add("metal")
    return key, attrs


# CLIP / Grounding DINO 的文本编码器以英文为主：把中文指代翻成英文提示词，
# 既保留类别信息，也保留"带环/细长/颜色"等属性。
# 提示词以 config/tools.json 的 prompt_en 为准（新增器械不必改这里），
# 缺字段时回退到手术器械类别名。
_EN_PROMPTS_FALLBACK = {
    "scalpel": "a surgical scalpel with a long handle",
    "hemostat": "a surgical hemostat clamp with ring handles",
    "forceps": "surgical forceps tweezers",
}


def _load_en_prompts():
    prompts = dict(_EN_PROMPTS_FALLBACK)
    try:
        from core.tool_registry import REGISTRY
        for c in REGISTRY.classes(True):
            p = c.get("prompt_en")
            if p:
                prompts[c["key"]] = p
    except Exception:
        pass
    return prompts


_EN_PROMPTS = _load_en_prompts()
_EN_ATTRS = {
    "ring": "finger ring handles",
    "long": "long and thin",
    "short": "short",
    "blue": "blue handle",
    "gold": "gold handle",
    "gray": "gray metal",
    "dark": "dark metal",
    "red": "red handle",
    "metal": "shiny stainless steel",
}


def english_prompt(text):
    """中文/英文指代 -> 英文提示词（给 CLIP / Grounding DINO 用）。"""
    key, attrs = resolve_query(text)
    parts = [_EN_PROMPTS.get(key) or f"a surgical {key}"]
    extra = [_EN_ATTRS[a] for a in sorted(attrs) if a in _EN_ATTRS]
    if extra:
        parts.append(" ".join(extra))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 掩码特征
# ---------------------------------------------------------------------------
def count_holes(mask, min_area=10.0):
    """数掩码里的孔洞数（止血钳的指环会形成孔洞）。"""
    m = np.asarray(mask, np.uint8)
    contours, hierarchy = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    n = 0
    for i, h in enumerate(hierarchy[0]):
        if h[3] != -1 and cv2.contourArea(contours[i]) >= min_area:
            n += 1
    return n


def _color_fraction(hsv_px, name):
    """掩码像素中落在某颜色区间的比例。hsv_px 为 (N,3) float32。"""
    if hsv_px.size == 0:
        return 0.0
    h, s, v = hsv_px[:, 0], hsv_px[:, 1], hsv_px[:, 2]
    if name == "red":
        inside = ((h < 10) | (h > 170)) & (s > 80) & (v > 40)
    else:
        lo, hi = _COLOR_RANGES[name]
        inside = ((h >= lo[0]) & (h <= hi[0]) &
                  (s >= lo[1]) & (s <= hi[1]) &
                  (v >= lo[2]) & (v <= hi[2]))
    return float(inside.mean())


def _score_candidate(key, mask, want_key, attrs, hsv, depth):
    """给一个候选掩码打分：类别匹配 1.0，属性命中加分、不命中减分。"""
    if want_key is not None and key != want_key:
        return 0.0
    score = 1.0
    if not attrs:
        return score

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0.0

    pose = None
    if attrs & {"long", "short"}:
        from core import perception
        pose = perception._pose_from_mask(np.asarray(mask, bool), depth,
                                          min_px=perception.COLOR_MIN_AREA)

    if "ring" in attrs:
        score += 0.8 if count_holes(mask) > 0 else -0.4
    if "long" in attrs:
        if pose and pose["length"] / max(pose["width"], 1e-4) >= 8.0:
            score += 0.4
        else:
            score -= 0.15
    if "short" in attrs:
        if pose and pose["length"] <= 0.12:
            score += 0.4
        else:
            score -= 0.15

    color_attrs = [a for a in attrs if a in _COLOR_RANGES]
    if color_attrs:
        px = hsv[ys, xs].astype(np.float32)
        frac = max(_color_fraction(px, name) for name in color_attrs)
        score += 0.6 * frac - 0.2 * (1.0 - frac)
    return max(0.0, score)


# ---------------------------------------------------------------------------
# 候选掩码：复用颜色分割 / 分割网络
# ---------------------------------------------------------------------------
def _class_candidates(rgb, depth, mask_source="color"):
    """返回 [(类别 key, bool 掩码), ...]（已过桌面高度门限、已扣机械臂遮挡）。"""
    from core import perception

    rgb = np.asarray(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gate = perception._z_gate(depth)
    self_mask = perception._robot_mask()
    out = []

    if mask_source == "net":
        from core import seg_net
        cls_map, _ = seg_net.infer_ensemble(rgb, depth, with_conf=True)
        n_cls = int(cls_map.max()) + 1
        for cid in range(1, n_cls):
            key = perception.SEG_CLASSES.get(cid)
            if not key:
                continue
            sub = ((cls_map == cid) & gate).astype(np.uint8) * 255
            if self_mask is not None:
                sub = cv2.bitwise_and(sub, cv2.bitwise_not(self_mask))
            for blob, _ in perception._component_blobs(
                    perception._clean(sub), min_area=perception.COLOR_MIN_AREA):
                out.append((key, blob))
    else:
        for key, blob in perception._color_blobs(hsv, gate, self_mask):
            out.append((key, blob))
    return out


def _dedupe(cands):
    """每个类别只保留最好的一个候选，按分数降序。cands: [(key, mask, score)]。"""
    best = {}
    for key, mask, score in cands:
        area = int(np.count_nonzero(mask))
        if key not in best or (score, area) > (best[key][0], best[key][2]):
            best[key] = (float(score), mask, area)
    out = [{"label": k, "mask": v[1], "score": v[0]} for k, v in best.items()]
    out.sort(key=lambda d: d["score"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# 后端接口
# ---------------------------------------------------------------------------
class OpenVocabBackend(object):
    """开放词汇后端统一接口。"""

    name = "base"

    def available(self):
        """后端是否可用（依赖 + 权重齐备）。"""
        return False

    def detect(self, rgb, depth, text, mask_source="color"):
        """返回 [{mask, score, label}]；不可用返回 None，可用但无匹配返回 []。"""
        raise NotImplementedError


class RuleVocabBackend(OpenVocabBackend):
    """规则回退：工具别名 + 属性打分，零依赖、始终可用。"""

    name = "rule"

    def available(self):
        return True

    def detect(self, rgb, depth, text, mask_source="color"):
        want_key, attrs = resolve_query(text)
        hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
        cands = []
        for key, mask in _class_candidates(rgb, depth, mask_source):
            score = _score_candidate(key, mask, want_key, attrs, hsv, depth)
            if score >= MIN_SCORE:
                cands.append((key, mask, score))
        return _dedupe(cands)


class ClipRerankBackend(OpenVocabBackend):
    """CLIP 文本重排：先用规则候选，再用图文相似度重排。"""

    name = "clip"

    def __init__(self):
        self._tried = False
        self._ready = False
        self._error = None
        self._rule = RuleVocabBackend()

    def _ensure(self):
        if self._tried:
            return self._ready
        self._tried = True
        try:
            __import__("torch")
            import open_clip
            __import__("PIL.Image")
        except Exception as exc:
            self._error = (f"CLIP 不可用：未安装 open_clip/Pillow（{exc}）；"
                           "回退 color/net")
            return False
        try:
            name = os.environ.get("OPEN_VOCAB_CLIP_MODEL", "ViT-B-32")
            weights = os.environ.get("OPEN_VOCAB_CLIP_WEIGHTS", "openai")
            model, _, preprocess = open_clip.create_model_and_transforms(
                name, pretrained=weights)
            self._tokenizer = open_clip.get_tokenizer(name)
            model.eval()
            self._model, self._preprocess = model, preprocess
            self._ready = True
        except Exception as exc:
            self._error = f"CLIP 权重加载失败（{exc}）；回退 color/net"
        return self._ready

    def available(self):
        ok = self._ensure()
        if not ok and self._error:
            _warn_once("clip", self._error)
        return ok

    def detect(self, rgb, depth, text, mask_source="color"):
        if not self._ensure():
            _warn_once("clip", self._error)
            return None
        if not (text or "").strip():
            return self._rule.detect(rgb, depth, text, mask_source)
        prompt = english_prompt(text)
        want_key, _ = resolve_query(text)

        import torch
        from PIL import Image

        cands = _class_candidates(rgb, depth, mask_source)
        if want_key is not None:
            # 文本里已点名类别：只在同类候选中用 CLIP 做属性重排
            cands = [(k, m) for k, m in cands if k == want_key]
        if not cands:
            return []
        rgb = np.asarray(rgb)
        crops, metas = [], []
        for key, mask in cands:
            ys, xs = np.nonzero(mask)
            if xs.size == 0:
                continue
            crop = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if crop.size == 0:
                continue
            crops.append(self._preprocess(Image.fromarray(crop)))
            metas.append((key, mask))
        if not crops:
            return []
        batch = torch.stack(crops)
        tokens = self._tokenizer([prompt])
        with torch.no_grad():
            ifeat = self._model.encode_image(batch)
            tfeat = self._model.encode_text(tokens)
        ifeat = ifeat / ifeat.norm(dim=-1, keepdim=True)
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
        sims = (ifeat @ tfeat.T).squeeze(1).tolist()
        scored = []
        for (key, mask), sim in zip(metas, sims):
            score = float((sim + 1.0) * 0.5)   # [-1,1] -> [0,1]
            if score >= MIN_SCORE:
                scored.append((key, mask, score))
        return _dedupe(scored)


def _metal_mask_from_box(rgb, box, min_area=120):
    """在检测框内提取深色金属及相连反光边缘；保留指环孔，失败返回 None。"""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0 - 3), max(0, y0 - 3)
    x1 = min(rgb.shape[1] - 1, x1 + 3)
    y1 = min(rgb.shape[0] - 1, y1 + 3)
    crop = rgb[y0:y1 + 1, x0:x1 + 1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = (gray <= otsu).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    local = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 4))
    near_dark = cv2.dilate(dark, np.ones((7, 7), np.uint8))
    mask = (dark | ((local > 9) & (near_dark > 0))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[idx, cv2.CC_STAT_AREA]) < min_area:
        return None
    full = np.zeros(rgb.shape[:2], bool)
    full[y0:y1 + 1, x0:x1 + 1] = labels == idx
    return full


class GroundingDinoBackend(OpenVocabBackend):
    """Grounding DINO 文本定位；默认矩形掩码，可选框内金属精细轮廓。"""

    name = "gdino"

    def __init__(self):
        self._tried = False
        self._ready = False
        self._error = None

    def _ensure(self):
        if self._tried:
            return self._ready
        self._tried = True
        try:
            __import__("torch")
            __import__("PIL.Image")
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        except Exception as exc:
            self._error = (f"Grounding DINO 不可用：未安装 transformers/Pillow（{exc}）；"
                           "回退 color/net")
            return False
        try:
            model_id = os.environ.get("OPEN_VOCAB_GDINO_MODEL") or (
                _LOCAL_GDINO_DIR if os.path.isdir(_LOCAL_GDINO_DIR)
                else "IDEA-Research/grounding-dino-tiny")
            self._processor = AutoProcessor.from_pretrained(model_id)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).eval()
            self._ready = True
        except Exception as exc:
            self._error = f"Grounding DINO 权重加载失败（{exc}）；回退 color/net"
        return self._ready

    def available(self):
        ok = self._ensure()
        if not ok and self._error:
            _warn_once("gdino", self._error)
        return ok

    def detect(self, rgb, depth, text, mask_source="color"):
        if not self._ensure():
            _warn_once("gdino", self._error)
            return None

        import torch
        from PIL import Image
        from core import vla

        full_rgb = np.asarray(rgb)
        full_h, full_w = full_rgb.shape[:2]
        ox = oy = 0
        roi_raw = os.environ.get("OPEN_VOCAB_PIXEL_ROI", "").strip()
        if roi_raw:
            try:
                ox, oy, rx1, ry1 = [int(v.strip()) for v in roi_raw.split(",")]
            except (TypeError, ValueError):
                raise ValueError("OPEN_VOCAB_PIXEL_ROI 必须是 x0,y0,x1,y1 四个整数")
            if not (0 <= ox < rx1 <= full_w and 0 <= oy < ry1 <= full_h):
                raise ValueError("OPEN_VOCAB_PIXEL_ROI 超出图像或窗口为空")
            rgb = full_rgb[oy:ry1, ox:rx1]
        else:
            rgb = full_rgb
        img = Image.fromarray(rgb)
        want_key, _ = resolve_query(text)
        if os.environ.get("OPEN_VOCAB_ALL_CLASSES") == "1":
            # 多器械同场：一次送入所有类别短语，按短语分别标框；关闭单类过滤，
            # 让上层 perception 按类别各自取最优候选。提示词刻意区分：
            # 手术刀=深色柄+刀片，止血钳=双指环+齿杆，组织镊=无指环的细长光滑镊子。
            want_key = None
            _disc = {
                "scalpel": "a surgical scalpel with a dark handle and a metal blade",
                "hemostat": ("a surgical hemostat clamp with two finger ring handles "
                             "and a long serrated shaft"),
                "forceps": ("a pair of surgical tissue forceps, long slender smooth "
                            "metal tweezers without finger rings"),
            }
            prompt = " . ".join(_disc[k] for k in ("scalpel", "hemostat", "forceps"))
        else:
            prompt = english_prompt(text)
        prompt = prompt if prompt.endswith(".") else prompt + "."

        inputs = self._processor(images=img, text=prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
        try:
            # transformers>=5 用 threshold，<=4.x 用 box_threshold
            res = self._processor.post_process_grounded_object_detection(
                outputs, inputs["input_ids"], threshold=MIN_SCORE,
                text_threshold=MIN_SCORE, target_sizes=[img.size[::-1]])[0]
        except TypeError:
            res = self._processor.post_process_grounded_object_detection(
                outputs, inputs["input_ids"], box_threshold=MIN_SCORE,
                text_threshold=MIN_SCORE, target_sizes=[img.size[::-1]])[0]

        boxes = res.get("boxes")
        if boxes is None:
            return []
        scores = res.get("scores")
        labels = (res.get("text_labels") or res.get("labels") or [])
        crop_h, crop_w = rgb.shape[:2]
        fine_mode = os.environ.get("OPEN_VOCAB_FINE_MASK", "box").strip().lower()
        if fine_mode not in ("box", "0", "metal"):
            raise ValueError("OPEN_VOCAB_FINE_MASK 只支持 box / metal")
        scored = []
        for box, score, label in zip(boxes.tolist(), scores.tolist(), labels):
            key = vla.match_tool(str(label))
            if key is None:
                continue
            if want_key is not None and key != want_key:
                continue
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(crop_w - 1, x1), min(crop_h - 1, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            x0, x1 = x0 + ox, x1 + ox
            y0, y1 = y0 + oy, y1 + oy
            if fine_mode == "metal":
                mask = _metal_mask_from_box(full_rgb, (x0, y0, x1, y1))
                if mask is None:
                    _warn_once("gdino-metal", "检测框内金属精细掩码为空，本帧不返回矩形替代")
                    continue
            else:
                mask = np.zeros((full_h, full_w), bool)
                mask[y0:y1 + 1, x0:x1 + 1] = True
            scored.append((key, mask, float(score)))
        return _dedupe(scored)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
_BACKENDS = {
    "rule": RuleVocabBackend,
    "clip": ClipRerankBackend,
    "gdino": GroundingDinoBackend,
}
_INSTANCES = {}


def get_backend(name=None):
    """按名称取后端单例；未知名称回退 rule。"""
    name = (name or os.environ.get("OPEN_VOCAB_BACKEND", "rule")).lower()
    if name not in _BACKENDS:
        name = "rule"
    if name not in _INSTANCES:
        _INSTANCES[name] = _BACKENDS[name]()
    return _INSTANCES[name]


def available(name=None):
    return get_backend(name).available()


def detect(rgb, depth, text, backend=None, mask_source="color"):
    """开放词汇定位入口。后端不可用返回 None（调用方回退 color/net）。"""
    b = get_backend(backend)
    if not b.available():
        return None
    return b.detect(rgb, depth, text, mask_source=mask_source)
