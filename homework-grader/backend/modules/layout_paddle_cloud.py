"""
基于 PaddleOCR-VL-1.5 云端接口的版面分析模块。

接口链路：
1. 使用 Authorization token 调用 layout-parsing
2. 读取 prunedResult.parsing_res_list
3. 清洗、阅读序、大题级候选聚合（page-level bbox + layout_blocks）

说明：不再将 API 返回的整页 markdown 落盘或注入题目对象；题干与作答由 Pipeline
对「合成题图」调用视觉模型单独提取。
"""
import base64
import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import httpx
import numpy as np

import config
from modules.question_numbering import extract_question_anchor, extract_question_no

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]  # (x, y, w, h)
_KEEP_LABELS = {"text", "paragraph_title", "image", "vertical_text", "formula","display_formula", "table", "seal", "figure_title"}
_QUESTION_CAPTION_RE = re.compile(r"[（(]?\s*第?\s*(\d{1,3})\s*题\s*[)）]?")
_TEXT_LABELS = {"text", "paragraph_title", "vertical_text", "display_formula"}
_READING_ORDER_EXTRA_LABELS = {"figure_title"}  # 参与阅读序与行排序，但不作为大题切分锚点
_VISUAL_LABELS = {"image", "formula", "table", "seal"}
_RAW_BLOCK_COLORS = {
    "text": (255, 196, 0),
    "paragraph_title": (255, 196, 0),
    "vertical_text": (255, 196, 0),
    "image": (0, 165, 255),
    "formula": (186, 85, 211),
    "table": (60, 179, 113),
    "seal": (72, 99, 255),
    "figure_title": (0, 128, 128),
    "display_formula": (186, 85, 211),
}
_FIGURE_CUE_RE = re.compile(r"(如图|下图|上图|统计图|图中|图表|示意图|由图|结合图)")

# ── 非题目内容检测模式 ─────────────────────────────────────────────────────────
_SECTION_HEADER_RE = re.compile(
    r"第\s*[\d一二三四五六七八九十百]+\s*(节|章|单元|课|部分|篇)"
)
_EXERCISE_TITLE_RE = re.compile(
    r"(题型分组|巩固提高|举一反三|拓展延伸|综合练[习]?|基础练[习]?|提高练[习]?|拓展练[习]?"
    r"|强化练[习]?|专项练[习]?|能力提升|课堂练习|课后作业|课时作业|同步练习"
    r"|单元检测|单元测试|期中测试|期末测试|课前预习"
    r"|知识梳理|知识回顾|考点归纳|考点梳理|学习目标|教学目标"
    r"|核心素养|本节要点|重点难点|教材分析|目录|答题卡)"
)
_QUESTION_TYPE_HEADER_RE = re.compile(
    r"^\s*[一二三四五六七八九十]+\s*[、.．]\s*"
    r"(选择题|填空题|解答题|计算题|判断题|简答题|综合题|应用题|实验题|作图题|证明题|阅读理解|问答题)"
)
_QUESTION_CONTENT_RE = re.compile(
    r"(\?|？|_{2,}|\\underline|（\s*）|\(\s*\)"
    r"|求[：:（(]|计算[：:]|证明[：:]|如图|如下图|下图|如表|下表"
    r"|下列|以下|已知|选出|选择.{0,4}正确|填写|填入|写出|列出|画出|作出"
    r"|等于|大于|小于|正确的是|错误的是|说法正确|说法错误|分度值"
    r"|A\s*[\.．、]|B\s*[\.．、]|C\s*[\.．、]|D\s*[\.．、]"
    r"|\d+\s*[分)）])"
)


def _create_debug_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    debug_dir = config.LAYOUT_DEBUG_DIR / f"paddle_{stamp}_{uuid.uuid4().hex[:8]}"
    debug_dir.mkdir(parents=True, exist_ok=True)
    return debug_dir


def _save_debug_json(debug_dir: Path, filename: str, payload: Any) -> None:
    path = debug_dir / filename
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_debug_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"无法编码调试图片: {path}")
    encoded.tofile(str(path))


def _encode_crop_base64(img_bgr: np.ndarray | None, bbox: list[int] | tuple[int, int, int, int]) -> str:
    if img_bgr is None or len(bbox) < 4:
        return ""
    page_h, page_w = img_bgr.shape[:2]
    x, y, w, h = [int(v) for v in bbox[:4]]
    x = max(0, min(x, page_w))
    y = max(0, min(y, page_h))
    w = max(1, min(w, max(page_w - x, 1)))
    h = max(1, min(h, max(page_h - y, 1)))
    crop = img_bgr[y:y + h, x:x + w]
    if crop.size == 0:
        return ""
    ok, encoded = cv2.imencode(".jpg", crop)
    if not ok:
        return ""
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _draw_box_label(canvas: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    label = str(text or "").strip()
    if not label:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    top = max(0, y - th - 8)
    bottom = top + th + 6
    right = min(canvas.shape[1] - 1, x + tw + 8)
    cv2.rectangle(canvas, (x, top), (right, bottom), color, thickness=-1)
    cv2.putText(canvas, label, (x + 4, bottom - 4), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _save_block_overlay(debug_dir: Path, filename: str, img_bgr: np.ndarray, blocks: List[dict]) -> None:
    canvas = img_bgr.copy()
    for idx, block in enumerate(blocks, 1):
        bbox = list(block.get("bbox", []) or [])
        if len(bbox) < 4:
            continue
        x, y, w, h = [int(v) for v in bbox[:4]]
        label = str(block.get("label", "") or "").lower()
        color = _RAW_BLOCK_COLORS.get(label, (80, 80, 80))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        _draw_box_label(canvas, f"{idx}:{label}", x, y, color)
    _write_debug_image(debug_dir / filename, canvas)


def _payload_color(label: str) -> tuple[int, int, int]:
    normalized = str(label or "").lower()
    if normalized in _RAW_BLOCK_COLORS:
        return _RAW_BLOCK_COLORS[normalized]
    seed = sum(ord(ch) for ch in normalized) % 255
    # 固定伪随机颜色，便于跨次对比
    return ((seed * 37) % 255, (seed * 67) % 255, (seed * 97) % 255)


def _extract_payload_blocks(payload: dict) -> list[dict[str, Any]]:
    pages = payload.get("result", {}).get("layoutParsingResults", []) or []
    if not pages or not isinstance(pages[0], dict):
        return []
    page = pages[0]
    pruned = page.get("prunedResult", {}) or {}
    parsing_res_list = pruned.get("parsing_res_list", []) or []
    blocks: list[dict[str, Any]] = []
    for item in parsing_res_list:
        if not isinstance(item, dict):
            continue
        bbox_raw = item.get("block_bbox", []) or []
        if len(bbox_raw) < 4:
            continue
        x0, y0, x1, y1 = [int(v) for v in bbox_raw[:4]]
        blocks.append(
            {
                "label": str(item.get("block_label", "") or "").lower(),
                "text": str(item.get("block_content", "") or ""),
                "bbox_xyxy": [x0, y0, x1, y1],
                "bbox": [x0, y0, max(1, x1 - x0), max(1, y1 - y0)],
                "block_order": item.get("block_order"),
                "score": item.get("score"),
                "source": "prunedResult.parsing_res_list",
            }
        )
    return blocks


def _save_payload_overlay(debug_dir: Path, filename: str, img_bgr: np.ndarray, blocks: list[dict[str, Any]]) -> None:
    canvas = img_bgr.copy()
    for idx, block in enumerate(blocks, 1):
        bbox = list(block.get("bbox_xyxy", []) or [])
        if len(bbox) < 4:
            continue
        x0, y0, x1, y1 = [int(v) for v in bbox[:4]]
        label = str(block.get("label", "") or "").lower() or "unknown"
        color = _payload_color(label)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        order = block.get("block_order")
        suffix = f"#{order}" if order is not None else ""
        _draw_box_label(canvas, f"{idx}:{label}{suffix}", x0, y0, color)
    _write_debug_image(debug_dir / filename, canvas)


def _save_candidate_overlay(debug_dir: Path, filename: str, img_bgr: np.ndarray, candidates: List[dict[str, Any]]) -> None:
    canvas = img_bgr.copy()
    for idx, candidate in enumerate(candidates, 1):
        candidate_bbox = list(candidate.get("bbox", []) or [])
        if len(candidate_bbox) >= 4:
            x, y, w, h = [int(v) for v in candidate_bbox[:4]]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 0, 0), 3)
            suffix = "续页" if candidate.get("is_continuation_candidate") else "题"
            _draw_box_label(canvas, f"q{idx}:{suffix}", x, y, (255, 0, 0))
        for block in candidate.get("layout_blocks", []) or []:
            bbox = list(block.get("bbox", []) or [])
            if len(bbox) < 4:
                continue
            bx, by, bw, bh = [int(v) for v in bbox[:4]]
            label = str(block.get("label", "") or "").lower()
            color = _RAW_BLOCK_COLORS.get(label, (128, 128, 128))
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, 1)
    _write_debug_image(debug_dir / filename, canvas)


def _save_final_overlay(debug_dir: Path, filename: str, img_bgr: np.ndarray, questions: List[dict]) -> None:
    canvas = img_bgr.copy()
    for idx, question in enumerate(questions, 1):
        bbox = list(question.get("bbox", []) or [])
        if len(bbox) < 4:
            continue
        x, y, w, h = [int(v) for v in bbox[:4]]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 255), 3)
        label = str(question.get("question_id", "") or f"q{idx}")
        _draw_box_label(canvas, label, x, y, (0, 0, 255))
    _write_debug_image(debug_dir / filename, canvas)


def _serialize_candidates(candidates: List[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized = []
    for idx, candidate in enumerate(candidates, 1):
        serialized.append(
            {
                "candidate_id": f"q{idx}",
                "bbox": list(candidate.get("bbox", []) or []),
                "is_continuation_candidate": bool(candidate.get("is_continuation_candidate", False)),
                "anchor_text": str(candidate.get("anchor_text", "") or ""),
                "question_no": candidate.get("question_no"),
                "anchor_type": candidate.get("anchor_type", ""),
                "reading_index": candidate.get("reading_index"),
                "layout_blocks": [
                    {
                        "label": str(block.get("label", "") or ""),
                        "text": str(block.get("text", "") or ""),
                        "bbox": list(block.get("bbox", []) or []),
                        "block_order": block.get("block_order"),
                        "reading_index": block.get("reading_index"),
                    }
                    for block in (candidate.get("layout_blocks", []) or [])
                    if isinstance(block, dict)
                ],
            }
        )
    return serialized


def _serialize_visual_candidates(candidates: List[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for candidate in candidates:
        serialized.append(
            {
                "candidate_id": str(candidate.get("candidate_id", "") or ""),
                "page_index": candidate.get("page_index", 0),
                "label": str(candidate.get("label", "") or ""),
                "bbox": list(candidate.get("bbox", []) or []),
                "block_order": candidate.get("block_order"),
                "reading_index": candidate.get("reading_index"),
                "figure_title_question_no": candidate.get("figure_title_question_no"),
                "caption_text": str(candidate.get("caption_text", "") or ""),
                "context_before_texts": [str(item) for item in candidate.get("context_before_texts", []) or []],
                "context_after_texts": [str(item) for item in candidate.get("context_after_texts", []) or []],
                "nearby_text_markdown": str(candidate.get("nearby_text_markdown", "") or ""),
                "question_no_hint": candidate.get("question_no_hint"),
                "image_base64_length": len(str(candidate.get("image_base64", "") or "")),
            }
        )
    return serialized


def _normalize_bbox(raw_bbox: list) -> BBox:
    x0, y0, x1, y1 = [int(v) for v in raw_bbox[:4]]
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _union_boxes(boxes: List[BBox]) -> BBox:
    xs = [b[0] for b in boxes]
    ys = [b[1] for b in boxes]
    rs = [b[0] + b[2] for b in boxes]
    bs = [b[1] + b[3] for b in boxes]
    x0 = min(xs)
    y0 = min(ys)
    x1 = max(rs)
    y1 = max(bs)
    return x0, y0, x1 - x0, y1 - y0


def _sort_key(block: dict) -> tuple:
    bbox = block["bbox"]
    reading_index = block.get("reading_index")
    if reading_index is not None:
        return 0, float(reading_index), bbox[1], bbox[0]
    order = block.get("block_order")
    if order is not None:
        return 1, int(order), bbox[1], bbox[0]
    return 2, bbox[1], bbox[0], 10**9


def _question_anchor_meta(block: dict) -> dict[str, Any] | None:
    text = str(block.get("text", "") or "").strip()
    if not text:
        return None
    return extract_question_anchor(text, prefer_line_start=True) or extract_question_anchor(text)


def _block_text(block: dict) -> str:
    return str(block.get("text", "") or "").strip()


def _candidate_text(candidate: dict[str, Any]) -> str:
    chunks = []
    for block in candidate.get("layout_blocks", []) or []:
        text = _block_text(block) if isinstance(block, dict) else ""
        if text:
            chunks.append(text)
    return "\n".join(chunks)


def _is_non_question_candidate(candidate: dict[str, Any]) -> str | None:
    """
    判断候选是否为非题目内容（章节标题、练习分类标题、题型分区标题等）。
    返回过滤原因字符串，或 None 表示是有效题目候选。
    """
    has_strong_anchor = (
        candidate.get("question_no") is not None
        and str(candidate.get("anchor_type", "") or "") == "strong"
    )
    if has_strong_anchor:
        return None

    all_text = _candidate_text(candidate).strip()
    if not all_text:
        return "empty_text"

    has_question_content = bool(_QUESTION_CONTENT_RE.search(all_text))

    if _SECTION_HEADER_RE.search(all_text) and not has_question_content:
        return "section_header"

    if _EXERCISE_TITLE_RE.search(all_text) and not has_question_content and len(all_text) <= 120:
        return "exercise_title"

    lines = [line.strip() for line in all_text.splitlines() if line.strip()]
    for line in lines:
        if _QUESTION_TYPE_HEADER_RE.match(line) and len(line) <= 25:
            return "question_type_header"

    if len(all_text) <= 50 and not has_question_content:
        layout_blocks = candidate.get("layout_blocks", []) or []
        text_labels = [
            str(b.get("label", "")).lower()
            for b in layout_blocks
            if isinstance(b, dict) and str(b.get("label", "")).lower() in _TEXT_LABELS
        ]
        if text_labels and all(label == "paragraph_title" for label in text_labels):
            return "short_paragraph_title"

    return None


def _has_figure_cue(text: str) -> bool:
    return bool(_FIGURE_CUE_RE.search(str(text or "")))


def _anchor_level_for_split(
    anchor_meta: dict[str, Any] | None,
    block: dict,
    *,
    current_major_no: int | None,
    seen_major_count: int,
) -> str:
    if not anchor_meta:
        return "none"

    pattern = str(anchor_meta.get("pattern", "") or "")
    marker_text = str(anchor_meta.get("marker_text", "") or "").strip()
    question_no = anchor_meta.get("question_no")
    text = _block_text(block)

    if pattern == "explicit_question":
        return "major"
    if pattern in {"bracket_arabic", "circled_digit", "chinese_punct"}:
        return "sub"
    if marker_text.startswith(("(", "（")):
        return "sub"
    if str(anchor_meta.get("anchor_type", "") or "") == "weak":
        return "sub"
    if pattern != "arabic_punct":
        return "sub"
    if question_no is None:
        return "major" if seen_major_count == 0 else "sub"
    if current_major_no is None:
        return "major"
    if question_no == current_major_no + 1:
        return "major"
    if question_no == current_major_no:
        return "same_major"
    if current_major_no >= 5 and question_no <= 9:
        return "sub"
    if question_no < current_major_no:
        return "sub"
    if question_no <= 4 and len(text) <= 80:
        return "sub"
    return "major"


def _build_candidate(
    blocks: List[dict],
    *,
    is_continuation_candidate: bool = False,
) -> dict[str, Any]:
    anchor_text = ""
    anchor_meta: dict[str, Any] | None = None
    if not is_continuation_candidate and blocks:
        anchor_text = str(blocks[0].get("text", "") or "").strip()
        anchor_meta = _question_anchor_meta(blocks[0])
    reading_index = None
    reading_indexes = [block.get("reading_index") for block in blocks if block.get("reading_index") is not None]
    if reading_indexes:
        reading_index = min(float(value) for value in reading_indexes)
    return {
        "bbox": list(_union_boxes([b["bbox"] for b in blocks])),
        "is_continuation_candidate": is_continuation_candidate,
        "anchor_text": anchor_text,
        "question_no": anchor_meta.get("question_no") if anchor_meta else None,
        "anchor_type": anchor_meta.get("anchor_type", "") if anchor_meta else "",
        "reading_index": reading_index,
        "layout_blocks": [
            {
                "label": str(block.get("label", "") or ""),
                "text": str(block.get("text", "") or ""),
                "bbox": list(block.get("bbox", []) or []),
                "block_order": block.get("block_order"),
                "reading_index": block.get("reading_index"),
            }
            for block in blocks
        ],
    }


def _caption_question_no(block: dict) -> int | None:
    label = str(block.get("label", "") or "").lower()
    if label not in {"text", "vertical_text", "paragraph_title", "figure_title"}:
        return None
    text = str(block.get("text", "") or "").strip()
    if not text or len(text) > 22:
        return None
    match = _QUESTION_CAPTION_RE.search(text)
    if not match:
        return None
    return int(match.group(1))


def _guess_question_no_hint(texts: list[str]) -> int | None:
    for text in texts:
        stripped = str(text or "").strip()
        if not stripped:
            continue
        caption_match = _QUESTION_CAPTION_RE.search(stripped)
        if caption_match:
            return int(caption_match.group(1))
        anchor_meta = extract_question_anchor(stripped, prefer_line_start=True) or extract_question_anchor(stripped)
        if anchor_meta and anchor_meta.get("question_no") is not None:
            return int(anchor_meta["question_no"])
    return None


def _bbox_center(raw_bbox: list[int] | tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = [float(v) for v in raw_bbox[:4]]
    return x + w / 2.0, y + h / 2.0


def _bbox_x_overlap_ratio(first_bbox: list[int] | tuple[int, int, int, int], second_bbox: list[int] | tuple[int, int, int, int]) -> float:
    fx, _, fw, _ = [float(v) for v in first_bbox[:4]]
    sx, _, sw, _ = [float(v) for v in second_bbox[:4]]
    overlap = max(0.0, min(fx + fw, sx + sw) - max(fx, sx))
    min_width = max(1.0, min(fw, sw))
    return overlap / min_width


def _bbox_y_overlap_ratio(first_bbox: list[int] | tuple[int, int, int, int], second_bbox: list[int] | tuple[int, int, int, int]) -> float:
    _, fy, _, fh = [float(v) for v in first_bbox[:4]]
    _, sy, _, sh = [float(v) for v in second_bbox[:4]]
    overlap = max(0.0, min(fy + fh, sy + sh) - max(fy, sy))
    min_height = max(1.0, min(fh, sh))
    return overlap / min_height


def _candidate_index_by_question_no(candidates: List[dict[str, Any]]) -> dict[int, int]:
    question_index_by_no: dict[int, int] = {}
    for idx, candidate in enumerate(candidates):
        q_no = candidate.get("question_no") or extract_question_no(str(candidate.get("anchor_text", "") or ""))
        if q_no is not None and int(q_no) not in question_index_by_no:
            question_index_by_no[int(q_no)] = idx
    return question_index_by_no


def _figure_title_no_from_block(block: dict) -> int | None:
    return _caption_question_no(block)


def _annotate_figure_title_visual_bindings(cleaned_blocks: List[dict]) -> None:
    """
    将 Paddle 的 figure_title（如「(第14题)」）与正上方/同行的示意图 image 绑定，
    解决同一行三张小图全部被几何吸附到第 13 题大框的问题。
    每道图注最多配一张图（按竖直距离与横向重叠择优）。
    """
    visuals = [
        b for b in cleaned_blocks
        if isinstance(b, dict) and str(b.get("label", "") or "").lower() == "image"
    ]
    captions = [
        b for b in cleaned_blocks
        if isinstance(b, dict) and str(b.get("label", "") or "").lower() == "figure_title"
    ]
    if not visuals or not captions:
        return

    used_caption_ids: set[int] = set()
    for vis in sorted(visuals, key=lambda b: (int(b["bbox"][1]), int(b["bbox"][0]))):
        vb = vis.get("bbox", [])
        if len(vb) < 4:
            continue
        vx, vy, vw, vh = (int(vb[0]), int(vb[1]), int(vb[2]), int(vb[3]))
        v_bottom = vy + vh
        best_cap = None
        best_score: tuple[float, float, float, float] | None = None
        for cap in captions:
            cid = id(cap)
            if cid in used_caption_ids:
                continue
            qn = _figure_title_no_from_block(cap)
            if qn is None:
                continue
            cb = cap.get("bbox", [])
            if len(cb) < 4:
                continue
            cx, cy, cw, ch = (int(cb[0]), int(cb[1]), int(cb[2]), int(cb[3]))
            gap_down = float(cy - v_bottom)
            # 题注应在图下方或略与图底重叠；过滤跑到图上方太远的噪声
            if gap_down < -max(24, int(vh * 0.15)):
                continue
            if gap_down > max(200.0, float(vh) * 1.1):
                continue
            ov_x = _bbox_x_overlap_ratio(vb, cb)
            cap_cy = cy + ch / 2.0
            v_cx = vx + vw / 2.0
            c_cx = cx + cw / 2.0
            score = (-ov_x, max(0.0, gap_down), abs(cap_cy - (vy + vh * 0.5)), abs(c_cx - v_cx))
            if best_score is None or score < best_score:
                best_score = score
                best_cap = cap
        if best_cap is None:
            continue
        qn_final = _figure_title_no_from_block(best_cap)
        if qn_final is None:
            continue
        used_caption_ids.add(id(best_cap))
        vis["figure_title_question_no"] = int(qn_final)
        bb = best_cap.get("bbox", [])
        vis["figure_title_paired_block"] = {
            "label": str(best_cap.get("label", "") or "figure_title"),
            "text": str(best_cap.get("text", "") or ""),
            "bbox": list(bb) if isinstance(bb, (list, tuple)) else [],
            "block_order": best_cap.get("block_order"),
            "reading_index": best_cap.get("reading_index"),
        }


def _block_center_y(block: dict[str, Any]) -> float:
    bbox = list(block.get("bbox", []) or [])
    if len(bbox) < 4:
        return float("inf")
    return float(bbox[1]) + float(bbox[3]) / 2.0


def _build_visual_candidates(
    cleaned_blocks: List[dict[str, Any]],
    ordered_text_blocks: List[dict[str, Any]],
    img_bgr: np.ndarray | None,
) -> list[dict[str, Any]]:
    text_blocks = [
        block for block in ordered_text_blocks
        if isinstance(block, dict) and len(block.get("bbox", []) or []) >= 4
    ]
    visual_blocks = [
        block for block in cleaned_blocks
        if isinstance(block, dict) and str(block.get("label", "") or "").lower() in _VISUAL_LABELS
    ]
    candidates: list[dict[str, Any]] = []
    for idx, block in enumerate(sorted(visual_blocks, key=_sort_key), 1):
        visual_bbox = list(block.get("bbox", []) or [])
        if len(visual_bbox) < 4:
            continue
        visual_cy = _block_center_y(block)
        before_blocks = [
            item for item in text_blocks
            if _block_center_y(item) <= visual_cy
        ]
        after_blocks = [
            item for item in text_blocks
            if _block_center_y(item) > visual_cy
        ]
        context_before_blocks = before_blocks[-config.FIGURE_CONTEXT_WINDOW:]
        context_after_blocks = after_blocks[:config.FIGURE_CONTEXT_WINDOW]

        caption_text = ""
        best_caption_score: tuple[float, float, float] | None = None
        for text_block in context_before_blocks + context_after_blocks:
            text_bbox = list(text_block.get("bbox", []) or [])
            if len(text_bbox) < 4:
                continue
            overlap_x = _bbox_x_overlap_ratio(text_bbox, visual_bbox)
            text_cx, text_cy = _bbox_center(text_bbox)
            visual_cx, _ = _bbox_center(visual_bbox)
            vertical_gap = abs(text_cy - visual_cy)
            horizontal_gap = abs(text_cx - visual_cx)
            score = (-overlap_x, vertical_gap, horizontal_gap)
            if best_caption_score is None or score < best_caption_score:
                best_caption_score = score
                caption_text = str(text_block.get("text", "") or "").strip()

        context_before_texts = [str(item.get("text", "") or "").strip() for item in context_before_blocks if str(item.get("text", "") or "").strip()]
        context_after_texts = [str(item.get("text", "") or "").strip() for item in context_after_blocks if str(item.get("text", "") or "").strip()]
        nearby_texts = []
        if caption_text:
            nearby_texts.append(caption_text)
        nearby_texts.extend(context_before_texts)
        nearby_texts.extend(context_after_texts)
        question_no_hint = block.get("figure_title_question_no")
        if question_no_hint is None:
            question_no_hint = _guess_question_no_hint(nearby_texts)
        candidates.append(
            {
                "candidate_id": f"visual_{idx}",
                "page_index": 0,
                "label": str(block.get("label", "") or "").lower(),
                "bbox": visual_bbox,
                "block_order": block.get("block_order"),
                "reading_index": block.get("reading_index"),
                "caption_text": caption_text,
                "context_before_texts": context_before_texts,
                "context_after_texts": context_after_texts,
                "nearby_text_markdown": "\n\n".join(
                    text for text in (context_before_texts + ([caption_text] if caption_text else []) + context_after_texts)
                    if text
                ),
                "question_no_hint": question_no_hint,
                "image_base64": _encode_crop_base64(img_bgr, visual_bbox),
            }
        )
    return candidates


def _rebuild_candidate(candidate: dict[str, Any]) -> dict[str, Any] | None:
    layout_blocks = [
        block for block in (candidate.get("layout_blocks", []) or [])
        if isinstance(block, dict) and len(block.get("bbox", []) or []) >= 4
    ]
    if not layout_blocks:
        return None
    sorted_blocks = sorted(layout_blocks, key=_sort_key)
    anchor_text = str(candidate.get("anchor_text", "") or "").strip()
    question_no = candidate.get("question_no")
    anchor_type = str(candidate.get("anchor_type", "") or "")
    if not anchor_text:
        for block in sorted_blocks:
            anchor_text = str(block.get("text", "") or "").strip()
            if anchor_text:
                break
    if not question_no or not anchor_type:
        anchor_meta = _question_anchor_meta(sorted_blocks[0]) if sorted_blocks else None
        if anchor_meta:
            question_no = question_no or anchor_meta.get("question_no")
            anchor_type = anchor_type or str(anchor_meta.get("anchor_type", "") or "")
    reading_indexes = [block.get("reading_index") for block in sorted_blocks if block.get("reading_index") is not None]
    return {
        **candidate,
        "bbox": list(_union_boxes([tuple(block["bbox"]) for block in sorted_blocks])),
        "layout_blocks": sorted_blocks,
        "anchor_text": anchor_text,
        "question_no": question_no,
        "anchor_type": anchor_type,
        "reading_index": min(float(value) for value in reading_indexes) if reading_indexes else candidate.get("reading_index"),
    }


def _bbox_area(raw_bbox: list[int] | tuple[int, int, int, int]) -> int:
    if len(raw_bbox) < 4:
        return 0
    return max(int(raw_bbox[2]), 0) * max(int(raw_bbox[3]), 0)


def _bbox_iou(first_bbox: list[int] | tuple[int, int, int, int], second_bbox: list[int] | tuple[int, int, int, int]) -> float:
    fx, fy, fw, fh = [int(v) for v in first_bbox[:4]]
    sx, sy, sw, sh = [int(v) for v in second_bbox[:4]]
    inter_w = max(0, min(fx + fw, sx + sw) - max(fx, sx))
    inter_h = max(0, min(fy + fh, sy + sh) - max(fy, sy))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    union = _bbox_area(first_bbox) + _bbox_area(second_bbox) - inter
    return inter / max(union, 1)


def _bbox_overlap_ratio(first_bbox: list[int] | tuple[int, int, int, int], second_bbox: list[int] | tuple[int, int, int, int]) -> float:
    inter_w = max(0, min(int(first_bbox[0]) + int(first_bbox[2]), int(second_bbox[0]) + int(second_bbox[2])) - max(int(first_bbox[0]), int(second_bbox[0])))
    inter_h = max(0, min(int(first_bbox[1]) + int(first_bbox[3]), int(second_bbox[1]) + int(second_bbox[3])) - max(int(first_bbox[1]), int(second_bbox[1])))
    inter = inter_w * inter_h
    return inter / max(_bbox_area(first_bbox), 1)


def _is_probable_footer(block: dict, page_w: int, page_h: int) -> bool:
    bbox = block.get("bbox", [])
    if len(bbox) < 4 or page_w <= 1 or page_h <= 1:
        return False
    x, y, w, h = [int(v) for v in bbox[:4]]
    width_ratio = w / max(page_w, 1)
    height_ratio = h / max(page_h, 1)
    text = str(block.get("text", "") or "").strip()
    is_footer_band = y >= page_h * config.LAYOUT_FOOTER_MIN_Y_RATIO and width_ratio >= 0.22 and height_ratio <= 0.10
    if not is_footer_band:
        return False
    if not text:
        return True
    return len(text) <= 24 or bool(re.fullmatch(r"[\d\s/第页共-]+", text))


def _split_text_by_anchors(text: str) -> list[str]:
    """Split a multi-question text block into per-question chunks at anchor boundaries."""
    lines = text.splitlines()
    if len(lines) < 2:
        return [text]
    anchor_starts: list[int] = []
    for idx, line in enumerate(lines):
        stripped = str(line or "").strip()
        if not stripped:
            continue
        meta = extract_question_anchor(stripped, prefer_line_start=True)
        if meta and meta.get("question_no") is not None:
            anchor_starts.append(idx)
    if len(anchor_starts) <= 1:
        return [text]
    chunks: list[str] = []
    for j in range(len(anchor_starts)):
        start = anchor_starts[j]
        end = anchor_starts[j + 1] if j + 1 < len(anchor_starts) else len(lines)
        chunk = "\n".join(lines[start:end]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks or [text]


def _redistribute_merged_text(blocks: List[dict]) -> List[dict]:
    """Paddle API 有时将多道题的文本塞进一个 block_content，而后续 block 虽然
    有准确的 bbox 但 text 为空。本函数将合并文本按题号锚点拆分后回填到这些空块，
    复用 Paddle 原始 bbox 而不人为切割。"""
    result = [dict(b) for b in blocks]
    filled: set[int] = set()

    for i, block in enumerate(result):
        if i in filled:
            continue
        label = str(block.get("label", "") or "").lower()
        if label not in _TEXT_LABELS:
            continue
        text = str(block.get("text", "") or "").strip()
        if not text:
            continue

        chunks = _split_text_by_anchors(text)
        if len(chunks) <= 1:
            continue

        block_bbox = block.get("bbox", [])
        if len(block_bbox) < 4:
            continue

        empty_indices: list[int] = []
        for j in range(i + 1, len(result)):
            if j in filled:
                continue
            cand = result[j]
            cand_label = str(cand.get("label", "") or "").lower()
            if cand_label not in _TEXT_LABELS:
                continue
            cand_text = str(cand.get("text", "") or "").strip()
            if cand_text:
                break
            cand_bbox = cand.get("bbox", [])
            if len(cand_bbox) < 4:
                continue
            if int(cand_bbox[1]) < int(block_bbox[1]):
                continue
            empty_indices.append(j)

        n_needed = len(chunks) - 1
        if len(empty_indices) < n_needed:
            continue

        result[i] = {**result[i], "text": chunks[0]}
        filled.add(i)
        for k in range(n_needed):
            target = empty_indices[k]
            result[target] = {**result[target], "text": chunks[k + 1]}
            filled.add(target)

    return result


def _split_multi_anchor_text_block(block: dict) -> list[dict]:
    """Fallback: when no empty bbox blocks are available, split a multi-anchor
    text block by estimating sub-bbox positions from line ratios."""
    label = str(block.get("label", "") or "").lower()
    if label not in _TEXT_LABELS:
        return [block]
    text = str(block.get("text", "") or "").strip()
    bbox = list(block.get("bbox", []) or [])
    if len(bbox) < 4 or not text:
        return [block]

    chunks = _split_text_by_anchors(text)
    if len(chunks) <= 1:
        return [block]

    lines = text.splitlines()
    total_lines = max(len(lines), 1)
    x, y, w, h = [int(v) for v in bbox[:4]]

    anchor_rows: list[int] = []
    for idx, line in enumerate(lines):
        stripped = str(line or "").strip()
        if not stripped:
            continue
        anchor_meta = extract_question_anchor(stripped, prefer_line_start=True)
        if anchor_meta and anchor_meta.get("question_no") is not None:
            anchor_rows.append(idx)
    split_rows = anchor_rows + [len(lines)]

    result: list[dict] = []
    for i in range(len(anchor_rows)):
        start = anchor_rows[i]
        end = split_rows[i + 1]
        if end <= start:
            continue
        chunk_text = "\n".join(lines[start:end]).strip()
        if not chunk_text:
            continue
        top_ratio = start / total_lines
        bottom_ratio = end / total_lines
        chunk_y = y + int(round(h * top_ratio))
        chunk_h = max(1, int(round(h * (bottom_ratio - top_ratio))))
        result.append({**block, "text": chunk_text, "bbox": [x, chunk_y, w, chunk_h]})
    return result or [block]


def _clean_blocks(blocks: List[dict], page_w: int, page_h: int) -> List[dict]:
    cleaned: List[dict] = []
    redistributed = _redistribute_merged_text(blocks)
    expanded_blocks: list[dict] = []
    for block in redistributed:
        expanded_blocks.extend(_split_multi_anchor_text_block(block))
    for block in sorted(expanded_blocks, key=lambda item: (int(item.get("block_order") or 10**9), item["bbox"][1], item["bbox"][0])):
        bbox = list(block.get("bbox", []) or [])
        if len(bbox) < 4:
            continue
        label = str(block.get("label", "") or "").lower()
        area = _bbox_area(bbox)
        if area <= 0:
            continue
        width_ratio = int(bbox[2]) / max(page_w, 1)
        height_ratio = int(bbox[3]) / max(page_h, 1)
        text = str(block.get("text", "") or "").strip()
        if _is_probable_footer(block, page_w, page_h):
            continue
        if label in _TEXT_LABELS and not text and area < page_w * page_h * 0.003:
            continue
        if label in _VISUAL_LABELS and width_ratio < 0.03 and height_ratio < 0.03:
            continue

        should_drop = False
        for kept in list(cleaned):
            kept_bbox = kept.get("bbox", [])
            overlap = _bbox_overlap_ratio(bbox, kept_bbox)
            reverse_overlap = _bbox_overlap_ratio(kept_bbox, bbox)
            if _bbox_iou(bbox, kept_bbox) >= config.LAYOUT_BLOCK_HIGH_IOU:
                kept_area = _bbox_area(kept_bbox)
                if area <= kept_area:
                    should_drop = True
                    break
                cleaned.remove(kept)
                continue
            if overlap >= config.LAYOUT_BLOCK_OVERLAP_RATIO and area <= _bbox_area(kept_bbox):
                should_drop = True
                break
            if reverse_overlap >= config.LAYOUT_BLOCK_OVERLAP_RATIO and area > _bbox_area(kept_bbox):
                cleaned.remove(kept)
        if should_drop:
            continue
        cleaned.append(block)
    return cleaned


def _estimate_line_height(blocks: List[dict], page_h: int) -> float:
    heights = [
        int(block["bbox"][3])
        for block in blocks
        if str(block.get("label", "") or "").lower() in _TEXT_LABELS and len(block.get("bbox", []) or []) >= 4
    ]
    if not heights:
        return max(page_h * 0.025, 24.0)
    return float(np.median(heights))


def _assign_text_reading_order(blocks: List[dict], page_w: int, page_h: int) -> List[dict]:
    allowed = _TEXT_LABELS | _READING_ORDER_EXTRA_LABELS
    text_blocks = [dict(block) for block in blocks if str(block.get("label", "") or "").lower() in allowed]
    if not text_blocks:
        return []

    line_height_blocks = [b for b in text_blocks if str(b.get("label", "") or "").lower() in _TEXT_LABELS]
    line_height = _estimate_line_height(line_height_blocks, page_h)
    order_blocks = [block for block in text_blocks if block.get("block_order") is not None]
    if order_blocks:
        ordered = sorted(
            text_blocks,
            key=lambda block: (int(block.get("block_order") or 10**9), int(block["bbox"][1]), int(block["bbox"][0])),
        )
    else:
        ordered = sorted(
            text_blocks,
            key=lambda block: (int(block["bbox"][1] // max(line_height, 1.0)), int(block["bbox"][0]), int(block["bbox"][1])),
        )

    for index, block in enumerate(ordered):
        block["reading_index"] = float(index)
        block["reading_line_height"] = line_height
    return ordered


def _build_major_question_candidates(text_blocks: List[dict], page_w: int, page_h: int) -> List[dict[str, Any]]:
    groups: List[dict[str, Any]] = []
    current: List[dict] = []
    leading: List[dict] = []
    current_major_no: int | None = None
    seen_major_count = 0

    for block in text_blocks:
        anchor_meta = _question_anchor_meta(block)
        anchor_level = _anchor_level_for_split(
            anchor_meta,
            block,
            current_major_no=current_major_no,
            seen_major_count=seen_major_count,
        )
        anchor_no = anchor_meta.get("question_no") if anchor_meta else None

        if anchor_level == "major":
            if not current and leading and _should_keep_leading_blocks(leading, page_w=page_w, page_h=page_h):
                groups.append(_build_candidate(leading, is_continuation_candidate=True))
            leading = []
            if current:
                groups.append(_build_candidate(current))
            current = [block]
            current_major_no = anchor_no if anchor_no is not None else current_major_no
            seen_major_count += 1
            continue
        if anchor_level == "same_major" and current:
            current.append(block)
            continue

        if current:
            current.append(block)
        else:
            leading.append(block)

    if current:
        groups.append(_build_candidate(current))
    elif leading and _should_keep_leading_blocks(leading, page_w=page_w, page_h=page_h):
        groups.append(_build_candidate(leading, is_continuation_candidate=True))

    return [group for group in groups if group.get("bbox")]


def _attach_visual_blocks(candidates: List[dict[str, Any]], visual_blocks: List[dict]) -> List[dict[str, Any]]:
    if not candidates or not visual_blocks:
        return candidates

    index_by_qno = _candidate_index_by_question_no(candidates)

    for visual_block in visual_blocks:
        visual_bbox = visual_block.get("bbox", [])
        if len(visual_bbox) < 4:
            continue
        forced_no = visual_block.get("figure_title_question_no")
        if forced_no is not None:
            target_idx = index_by_qno.get(int(forced_no))
            if target_idx is not None:
                ri_base = float(candidates[target_idx].get("reading_index", 0.0) or 0.0)
                block_payload = {k: v for k, v in visual_block.items() if k != "figure_title_paired_block"}
                candidates[target_idx].setdefault("layout_blocks", []).append(
                    {
                        **block_payload,
                        "reading_index": ri_base + 0.5,
                    }
                )
                paired = visual_block.get("figure_title_paired_block")
                if isinstance(paired, dict) and paired.get("bbox"):
                    candidates[target_idx].setdefault("layout_blocks", []).append(
                        {
                            **paired,
                            "reading_index": ri_base + 0.51,
                        }
                    )
                continue

        best_idx = -1
        best_score: tuple[float, float, float, float, float] | None = None
        best_is_valid = False
        visual_cx, visual_cy = _bbox_center(visual_bbox)
        for idx, candidate in enumerate(candidates):
            candidate_bbox = candidate.get("bbox", [])
            if len(candidate_bbox) < 4:
                continue
            overlap_x = _bbox_x_overlap_ratio(candidate_bbox, visual_bbox)
            overlap_y = _bbox_y_overlap_ratio(candidate_bbox, visual_bbox)
            cand_cx, cand_cy = _bbox_center(candidate_bbox)
            cand_top = float(candidate_bbox[1])
            cand_bottom = float(candidate_bbox[1]) + float(candidate_bbox[3])
            inside_vertical = cand_top <= visual_cy <= cand_bottom
            vertical_gap = 0.0
            if visual_cy < cand_top:
                vertical_gap = cand_top - visual_cy
            elif visual_cy > cand_bottom:
                vertical_gap = visual_cy - cand_bottom
            horizontal_gap = abs(visual_cx - cand_cx)
            cue_penalty = 0.0 if _has_figure_cue(_candidate_text(candidate)) else 1.0
            inside_penalty = 0.0 if inside_vertical or overlap_y > 0.18 else 1.0
            score = (inside_penalty, cue_penalty, -max(overlap_x, overlap_y), vertical_gap, horizontal_gap)
            is_valid = inside_vertical or overlap_y > 0.05 or overlap_x > 0.15 or vertical_gap < 200
            if best_score is None or score < best_score:
                best_idx = idx
                best_score = score
                best_is_valid = is_valid
        if best_idx >= 0 and best_is_valid:
            candidates[best_idx].setdefault("layout_blocks", []).append(
                {
                    **visual_block,
                    "reading_index": float(candidates[best_idx].get("reading_index", 0.0) or 0.0) + 0.5,
                }
            )
        elif best_idx >= 0:
            logger.debug("视觉块跳过挂接：与最佳候选距离过远 vertical_gap=%s", best_score)

    rebuilt: List[dict[str, Any]] = []
    for candidate in candidates:
        normalized = _rebuild_candidate(candidate)
        if normalized is not None:
            rebuilt.append(normalized)
    return rebuilt


def _reassign_captioned_visuals(candidates: List[dict[str, Any]]) -> List[dict[str, Any]]:
    question_index_by_no: dict[int, int] = {}
    for idx, candidate in enumerate(candidates):
        q_no = candidate.get("question_no") or extract_question_no(str(candidate.get("anchor_text", "") or ""))
        if q_no is not None and q_no not in question_index_by_no:
            question_index_by_no[q_no] = idx

    if not question_index_by_no:
        return candidates

    for current_idx, candidate in enumerate(candidates):
        blocks = list(candidate.get("layout_blocks", []) or [])
        if not blocks:
            continue
        visual_blocks = [
            block for block in blocks
            if str(block.get("label", "") or "").lower() in _VISUAL_LABELS
        ]
        moved_visual_ids: set[int] = set()
        caption_blocks = [block for block in blocks if _caption_question_no(block) is not None]
        for caption_block in caption_blocks:
            target_q_no = _caption_question_no(caption_block)
            target_idx = question_index_by_no.get(int(target_q_no)) if target_q_no is not None else None
            if target_idx is None or target_idx == current_idx:
                continue

            target_candidate = candidates[target_idx]
            current_layout = candidate.get("layout_blocks", []) or []
            if caption_block not in current_layout:
                continue
            current_layout.remove(caption_block)
            target_candidate.setdefault("layout_blocks", []).append(caption_block)

            caption_bbox = caption_block.get("bbox", [])
            caption_cx, caption_cy = _bbox_center(caption_bbox)
            best_visual = None
            best_score = None
            for visual_block in visual_blocks:
                block_id = id(visual_block)
                if block_id in moved_visual_ids:
                    continue
                visual_bbox = visual_block.get("bbox", [])
                overlap_ratio = _bbox_x_overlap_ratio(caption_bbox, visual_bbox)
                visual_cx, visual_cy = _bbox_center(visual_bbox)
                vertical_gap = abs(visual_cy - caption_cy)
                horizontal_gap = abs(visual_cx - caption_cx)
                score = (-overlap_ratio, vertical_gap, horizontal_gap)
                if overlap_ratio <= 0 and horizontal_gap > max(float(visual_bbox[2]) * 0.7, 200.0):
                    continue
                if best_score is None or score < best_score:
                    best_score = score
                    best_visual = visual_block

            if best_visual is not None:
                moved_visual_ids.add(id(best_visual))
                current_layout = candidate.get("layout_blocks", []) or []
                if best_visual in current_layout:
                    current_layout.remove(best_visual)
                target_candidate.setdefault("layout_blocks", []).append(best_visual)

    rebuilt = []
    for candidate in candidates:
        normalized = _rebuild_candidate(candidate)
        if normalized is not None:
            rebuilt.append(normalized)
    return rebuilt


def _should_keep_leading_blocks(blocks: List[dict], page_w: int, page_h: int) -> bool:
    """
    页首在首个题号之前的正文，可能是上一页大题的续页内容。
    这里用宽度/面积/文本量做一个较保守的过滤，避免把页眉或零散噪声当成题块。
    """
    if not blocks or page_w <= 1 or page_h <= 1:
        return False
    x, y, w, h = _union_boxes([b["bbox"] for b in blocks])
    area_ratio = (w * h) / max(page_w * page_h, 1)
    width_ratio = w / max(page_w, 1)
    height_ratio = h / max(page_h, 1)
    text_len = sum(len(str(b.get("text", "") or "").strip()) for b in blocks)
    has_visual = any(str(b.get("label", "")).lower() in _VISUAL_LABELS for b in blocks)
    near_page_top = y <= page_h * 0.18
    return len(blocks) >= 2 and text_len >= 12 and (
        area_ratio >= 0.03
        or (height_ratio >= 0.10 and (width_ratio >= 0.28 or has_visual))
        or (width_ratio >= 0.60 and height_ratio >= 0.05)
        or (near_page_top and width_ratio >= 0.45 and height_ratio >= 0.03 and text_len >= 18)
    )


def _build_candidates_from_blocks(
    cleaned_blocks: List[dict],
    ordered_text_blocks: List[dict],
    page_w: int,
    page_h: int,
) -> List[dict[str, Any]]:
    major_blocks = [
        b for b in ordered_text_blocks
        if str(b.get("label", "") or "").lower() != "figure_title"
    ]
    candidates = _build_major_question_candidates(major_blocks, page_w=page_w, page_h=page_h)
    visual_blocks = [dict(block) for block in cleaned_blocks if str(block.get("label", "") or "").lower() in _VISUAL_LABELS]
    candidates = _attach_visual_blocks(candidates, visual_blocks)
    return [candidate for candidate in candidates if candidate.get("bbox")]


def _merge_adjacent(bboxes: List[BBox], gap_y: int = 28, gap_x: int = 80) -> List[BBox]:
    if not bboxes:
        return []

    sorted_boxes = sorted(bboxes, key=lambda b: (b[1], b[0]))
    merged = [list(sorted_boxes[0])]
    for x, y, w, h in sorted_boxes[1:]:
        px, py, pw, ph = merged[-1]
        x_overlap = not (x > px + pw + gap_x or x + w < px - gap_x)
        y_close = (y - (py + ph)) <= gap_y
        if x_overlap and y_close:
            nx = min(px, x)
            ny = py
            nw = max(px + pw, x + w) - nx
            nh = (y + h) - ny
            merged[-1] = [nx, ny, nw, nh]
        else:
            merged.append([x, y, w, h])
    return [tuple(b) for b in merged]


def _extract_blocks(payload: dict) -> List[dict]:
    pages = payload.get("result", {}).get("layoutParsingResults", [])
    if not pages:
        raise RuntimeError("Paddle 云端未返回 layoutParsingResults")

    pruned = pages[0].get("prunedResult", {})
    parsing_res_list = pruned.get("parsing_res_list", [])
    blocks: List[dict] = []
    for item in parsing_res_list:
        label = str(item.get("block_label", "")).lower()
        if label not in _KEEP_LABELS:
            continue
        bbox_raw = item.get("block_bbox", [])
        if len(bbox_raw) < 4:
            continue
        bbox = _normalize_bbox(bbox_raw)
        blocks.append(
            {
                "label": label,
                "text": str(item.get("block_content", "") or ""),
                "bbox": bbox,
                "block_order": item.get("block_order"),
            }
        )
    if not blocks:
        raise RuntimeError("Paddle 云端返回为空，未提取到可用块")
    return blocks


def _normalize_questions(
    candidates: List[dict[str, Any]],
    page_w: int,
    page_h: int,
    *,
    debug_dir: str = "",
) -> List[dict]:
    questions = []
    for candidate in candidates:
        bbox = candidate.get("bbox", [])
        if len(bbox) < 4:
            continue
        x, y, w, h = [int(v) for v in bbox[:4]]
        area_ratio = (w * h) / max(page_w * page_h, 1)
        has_strong_anchor = candidate.get("question_no") is not None and str(candidate.get("anchor_type", "")) == "strong"
        if area_ratio < config.MIN_QUESTION_AREA_RATIO and not has_strong_anchor:
            continue
        if area_ratio > config.MAX_QUESTION_AREA_RATIO:
            continue
        if config.ENABLE_NON_QUESTION_FILTER:
            non_q_reason = _is_non_question_candidate(candidate)
            if non_q_reason:
                logger.info(
                    "[PaddleCloud] 过滤非题目候选: anchor_text='%s' reason=%s",
                    str(candidate.get("anchor_text", "") or "")[:50],
                    non_q_reason,
                )
                continue
        layout_blocks = candidate.get("layout_blocks", [])
        question = {
            "question_id": f"q{len(questions) + 1}",
            "bbox": [x, y, w, h],
            "score": 1.0,
            "layout_blocks": layout_blocks if isinstance(layout_blocks, list) else [],
            "question_no": candidate.get("question_no"),
            "anchor_type": str(candidate.get("anchor_type", "") or ""),
            "candidate_order": len(questions),
            "reading_index": candidate.get("reading_index"),
        }
        if debug_dir:
            question["layout_debug_dir"] = debug_dir
        if candidate.get("is_continuation_candidate"):
            question["is_continuation_candidate"] = True
        anchor_text = str(candidate.get("anchor_text", "") or "").strip()
        if anchor_text:
            question["anchor_text"] = anchor_text
        questions.append(question)
    if not questions:
        raise RuntimeError("Paddle 云端聚合后未得到有效题目区域")
    return questions


def detect_layout(image_bytes: bytes, img_bgr: np.ndarray | None = None) -> List[dict]:
    if not config.PADDLE_CLOUD_TOKEN:
        raise RuntimeError("未配置 PADDLE_CLOUD_TOKEN")
    if img_bgr is not None:
        page_h, page_w = img_bgr.shape[:2]
    else:
        page_h = 1
        page_w = 1

    debug_dir = _create_debug_dir()
    debug_dir_str = str(debug_dir)
    request_options = {
        "fileType": 1,
        "markdownIgnoreLabels": [
            "header",
            "header_image",
            "footer",
            "footer_image",
            "number",
            "footnote",
            "aside_text",
        ],
        # 与在线平台体验参数对齐
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useLayoutDetection": True,
        "useChartRecognition": False,
        "useSealRecognition": True,
        "useOcrForImageBlock": False,
        "mergeTables": True,
        "relevelTitles": True,
        "layoutShapeMode": "auto",
        "promptLabel": "ocr",
        "repetitionPenalty": 1,
        "temperature": 0,
        "topP": 1,
        "minPixels": 147384,
        "maxPixels": 2822400,
        "layoutNms": True,
        "restructurePages": True,
    }

    _save_debug_json(
        debug_dir,
        "00_request_meta.json",
        {
            "api_url": config.PADDLE_CLOUD_API_URL,
            "request_options": request_options,
            "page_width": page_w,
            "page_height": page_h,
        },
    )
    if img_bgr is not None:
        _write_debug_image(debug_dir / "00_input.jpg", img_bgr)

    with httpx.Client(timeout=180) as client:
        response = client.post(
            config.PADDLE_CLOUD_API_URL,
            json={
                "file": base64.b64encode(image_bytes).decode("ascii"),
                **request_options,
            },
            headers={
                "Authorization": f"token {config.PADDLE_CLOUD_TOKEN}",
                "Content-Type": "application/json",
            },
        )
        response.raise_for_status()
        payload = response.json()

    # 保存 Paddle API 的完整原始响应，便于排查“模型返回 vs 本地后处理”问题
    _save_debug_json(debug_dir, "01_response_payload.json", payload)
    payload_blocks = _extract_payload_blocks(payload)
    _save_debug_json(debug_dir, "01_response_payload_blocks.json", {"blocks": payload_blocks})
    if img_bgr is not None:
        _save_payload_overlay(debug_dir, "01_response_payload_overlay.jpg", img_bgr, payload_blocks)

    if payload.get("errorCode", 0) != 0:
        raise RuntimeError(
            f"Paddle 云端版面分析失败: {payload.get('errorCode')} {payload.get('errorMsg')}"
        )
    _save_debug_json(
        debug_dir,
        "01_response_meta.json",
        {
            "logId": payload.get("logId"),
            "errorCode": payload.get("errorCode"),
            "errorMsg": payload.get("errorMsg"),
            "layoutParsingResults_count": len(payload.get("result", {}).get("layoutParsingResults", []) or []),
        },
    )
    blocks = _extract_blocks(payload)
    _save_debug_json(debug_dir, "02_raw_blocks.json", {"blocks": blocks})
    if img_bgr is not None:
        _save_block_overlay(debug_dir, "02_raw_blocks.jpg", img_bgr, blocks)
    cleaned_blocks = _clean_blocks(blocks, page_w=page_w, page_h=page_h)
    _annotate_figure_title_visual_bindings(cleaned_blocks)
    _save_debug_json(debug_dir, "02a_clean_blocks.json", {"blocks": cleaned_blocks})
    if img_bgr is not None:
        _save_block_overlay(debug_dir, "02a_clean_blocks.jpg", img_bgr, cleaned_blocks)
    ordered_text_blocks = _assign_text_reading_order(cleaned_blocks, page_w=page_w, page_h=page_h)
    _save_debug_json(debug_dir, "02b_ordered_text_blocks.json", {"blocks": ordered_text_blocks})
    if img_bgr is not None:
        _save_block_overlay(debug_dir, "02b_ordered_text_blocks.jpg", img_bgr, ordered_text_blocks)
    page_visual_candidates = _build_visual_candidates(cleaned_blocks, ordered_text_blocks, img_bgr)
    _save_debug_json(
        debug_dir,
        "page_visual_candidates.json",
        {"visual_candidates": _serialize_visual_candidates(page_visual_candidates)},
    )
    anchor_merged = _build_candidates_from_blocks(
        cleaned_blocks,
        ordered_text_blocks,
        page_w=page_w,
        page_h=page_h,
    )
    if anchor_merged:
        _save_debug_json(debug_dir, "03_anchor_candidates_before_reassign.json", _serialize_candidates(anchor_merged))
        if img_bgr is not None:
            _save_candidate_overlay(debug_dir, "03_anchor_candidates_before_reassign.jpg", img_bgr, anchor_merged)
    if anchor_merged:
        anchor_merged = _reassign_captioned_visuals(anchor_merged)
        _save_debug_json(debug_dir, "04_anchor_candidates_after_reassign.json", _serialize_candidates(anchor_merged))
        if img_bgr is not None:
            _save_candidate_overlay(debug_dir, "04_anchor_candidates_after_reassign.jpg", img_bgr, anchor_merged)
    if anchor_merged:
        continuation_count = sum(1 for item in anchor_merged if item.get("is_continuation_candidate"))
        logger.info(
            "[PaddleCloud] 按题号锚点聚合得到 %s 个候选区域（续页候选 %s 个）",
            len(anchor_merged),
            continuation_count,
        )
        questions = _normalize_questions(
            anchor_merged,
            page_w=page_w,
            page_h=page_h,
            debug_dir=debug_dir_str,
        )
        if questions:
            questions[0]["page_visual_candidates"] = page_visual_candidates
            questions[0]["page_visual_candidate_count"] = len(page_visual_candidates)
        _save_debug_json(debug_dir, "05_final_questions.json", {"questions": questions})
        if img_bgr is not None:
            _save_final_overlay(debug_dir, "05_final_questions.jpg", img_bgr, questions)
        logger.info("[PaddleCloud] 调试图已保存到 %s", debug_dir_str)
        return questions

    fallback_boxes = _merge_adjacent([b["bbox"] for b in sorted(cleaned_blocks or blocks, key=_sort_key)])
    logger.info("[PaddleCloud] 未识别到题号锚点，退回相邻块聚合 %s 题", len(fallback_boxes))
    fallback_candidates = [{"bbox": list(box)} for box in fallback_boxes]
    _save_debug_json(debug_dir, "03_fallback_candidates.json", {"candidates": fallback_candidates})
    questions = _normalize_questions(
        fallback_candidates,
        page_w=page_w,
        page_h=page_h,
        debug_dir=debug_dir_str,
    )
    if questions:
        questions[0]["page_visual_candidates"] = page_visual_candidates
        questions[0]["page_visual_candidate_count"] = len(page_visual_candidates)
    _save_debug_json(debug_dir, "05_final_questions.json", {"questions": questions})
    if img_bgr is not None:
        _save_final_overlay(debug_dir, "05_final_questions.jpg", img_bgr, questions)
    logger.info("[PaddleCloud] 调试图已保存到 %s", debug_dir_str)
    return questions
