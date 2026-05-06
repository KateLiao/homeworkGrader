"""
题目检测与裁剪模块

版面检测策略路由（由 config.LAYOUT_BACKEND 控制）：
  paddle_cloud → PaddleOCR-VL-1.5 云端版面分析，失败后降级至多模态
  multimodal  → 直接调用多模态大模型整页拆题（默认兜底）

OpenCV 轮廓方案已移除——对试卷类图像鲁棒性太差。
"""
import base64
import logging
from io import BytesIO
from typing import Any, List, Tuple

import cv2
import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


# ─────────────────────────────────────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────────────────────────────────────

def _log(level: str, msg: str) -> None:
    """统一日志出口，避免终端刷出超长行。"""
    text = str(msg or "")
    # 防止大字段（如 base64）刷爆终端；只保留首尾摘要
    if len(text) > 800:
        text = f"{text[:320]} ... [omitted {len(text) - 640} chars] ... {text[-320:]}"
    getattr(logger, level)(text)


def load_image(image_bytes: bytes) -> np.ndarray:
    """将字节数据加载为 OpenCV 图像（BGR 格式）"""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解析图像数据，请确认格式为 JPG/PNG/WEBP")
    return img


def image_to_base64(image_bytes: bytes) -> str:
    """将原始图像字节转为 base64 字符串"""
    return base64.b64encode(image_bytes).decode()


def _encode_pil_image(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def _crop_pil_image(img: np.ndarray, bbox: list[int] | tuple[int, int, int, int]) -> Image.Image | None:
    if len(bbox) < 4:
        return None
    h, w = img.shape[:2]
    x, y, cw, ch = [int(v) for v in bbox[:4]]
    x = max(0, min(x, w))
    y = max(0, min(y, h))
    cw = max(1, min(cw, max(w - x, 1)))
    ch = max(1, min(ch, max(h - y, 1)))
    crop = img[y:y + ch, x:x + cw]
    if crop.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop_rgb)


def _render_layout_markdown(layout_blocks: List[dict[str, Any]]) -> str:
    chunks: list[str] = []
    image_idx = 0
    for block in _sort_layout_blocks(layout_blocks):
        label = str(block.get("label", "") or "").lower()
        text = str(block.get("text", "") or "").strip()
        if label in {"image", "formula"}:
            image_idx += 1
            chunks.append(f"[{label.upper()}_{image_idx}]")
            continue
        if text:
            chunks.append(text)
    return "\n\n".join(chunks)


def _sort_layout_blocks(layout_blocks: List[dict[str, Any]]) -> List[dict[str, Any]]:
    return sorted(
        [block for block in layout_blocks if isinstance(block, dict)],
        key=lambda block: (
            0 if block.get("reading_index") is not None else 1,
            float(block.get("reading_index", 10**9) or 10**9),
            int((block.get("bbox", [10**9, 10**9]) or [10**9, 10**9])[1]),
            int((block.get("bbox", [10**9, 10**9]) or [10**9, 10**9])[0]),
        ),
    )


def _layout_coverage_ratio(layout_blocks: List[dict[str, Any]], bbox: list[int] | tuple[int, int, int, int]) -> float:
    if len(bbox) < 4:
        return 0.0
    bbox_area = max(int(bbox[2]), 0) * max(int(bbox[3]), 0)
    if bbox_area <= 0:
        return 0.0
    blocks_area = 0
    for block in layout_blocks:
        raw_bbox = block.get("bbox", []) if isinstance(block, dict) else []
        if len(raw_bbox) < 4:
            continue
        blocks_area += max(int(raw_bbox[2]), 0) * max(int(raw_bbox[3]), 0)
    return blocks_area / bbox_area


def _layout_multicolumn_gap_risk(
    layout_blocks: List[dict[str, Any]],
    qbbox: list[int] | tuple[int, int, int, int],
) -> bool:
    """
    检测同一纵带内两块是否存在明显水平缝隙（典型两栏题）。
    竖向拼接会把左右栏压成上下，且中间印刷/笔迹可能落在缝隙里未进入任何 block。
    """
    if len(layout_blocks) < 2 or len(qbbox) < 4:
        return False
    qw = max(int(qbbox[2]), 1)
    min_gap = max(48, int(qw * 0.06))
    blocks = _sort_layout_blocks(layout_blocks)
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            bi = blocks[i].get("bbox", []) if isinstance(blocks[i], dict) else []
            bj = blocks[j].get("bbox", []) if isinstance(blocks[j], dict) else []
            if len(bi) < 4 or len(bj) < 4:
                continue
            xi, yi, wi, hi = (int(bi[0]), int(bi[1]), int(bi[2]), int(bi[3]))
            xj, yj, wj, hj = (int(bj[0]), int(bj[1]), int(bj[2]), int(bj[3]))
            v_overlap = min(yi + hi, yj + hj) - max(yi, yj)
            if v_overlap <= min(hi, hj) * 0.25:
                continue
            if xi + wi <= xj:
                h_gap = xj - (xi + wi)
            elif xj + wj <= xi:
                h_gap = xi - (xj + wj)
            else:
                continue
            if h_gap >= min_gap:
                return True
    return False


def assemble_question_image(
    img: np.ndarray,
    question: dict[str, Any],
    gap_px: int | None = None,
) -> dict[str, Any]:
    """
    基于同题的 layout_blocks 生成更稳的题图。

    若块面积未能较好铺满大题 bbox，或检测到同带内多栏水平缝隙，则直接使用大题 bbox 裁图，
    避免竖向拼接漏掉未分块区域（如两栏题中缝印刷题干、块未覆盖的笔迹行）。

    返回：
      {
        "image_base64": "<优先 bbox 或可信时的多块竖拼>",
        "bbox_image_base64": "<原始 bbox 裁图>",
        "image_parts": [{label, bbox, image_base64, ...}],
        "assembled_markdown": "<按块顺序重组的调试文本>"
      }
    """
    bbox = question.get("bbox", []) if isinstance(question, dict) else []
    bbox_image = _crop_pil_image(img, bbox)
    bbox_image_base64 = _encode_pil_image(bbox_image) if bbox_image is not None else ""

    raw_blocks = question.get("layout_blocks", []) if isinstance(question, dict) else []
    layout_blocks = [
        block for block in _sort_layout_blocks(raw_blocks)
        if isinstance(block, dict) and len(block.get("bbox", []) or []) >= 4
    ]
    if not layout_blocks:
        return {
            "image_base64": bbox_image_base64,
            "bbox_image_base64": bbox_image_base64,
            "image_parts": [],
            "assembled_markdown": "",
        }

    image_parts: list[dict[str, Any]] = []
    pil_parts: list[Image.Image] = []
    for idx, block in enumerate(layout_blocks):
        pil_crop = _crop_pil_image(img, block.get("bbox", []))
        if pil_crop is None:
            continue
        part_b64 = _encode_pil_image(pil_crop)
        pil_parts.append(pil_crop)
        image_parts.append(
            {
                "part_index": idx,
                "label": str(block.get("label", "") or ""),
                "text": str(block.get("text", "") or ""),
                "bbox": list(block.get("bbox", []) or []),
                "block_order": block.get("block_order"),
                "image_base64": part_b64,
            }
        )

    raw_coverage = _layout_coverage_ratio(layout_blocks, bbox)
    multicolumn_risk = _layout_multicolumn_gap_risk(layout_blocks, bbox)
    overlap_clutter = raw_coverage > config.LAYOUT_SYNTHESIS_MAX_SUM_COVERAGE
    coverage_ok = (not overlap_clutter) and raw_coverage >= config.LAYOUT_SYNTHESIS_MIN_COVERAGE
    # 当 layout_blocks 含 image/table 等视觉块且覆盖率低时，说明视觉块与文本块间距大，
    # bbox 裁图会把相邻题文字一并裁入；此时强制走 block-by-block stitch 生成干净合成图。
    visual_inflates_bbox = not coverage_ok and any(
        str(b.get("label", "")).lower() in {"image", "table", "seal"}
        for b in layout_blocks
    )
    should_stitch_multipart = len(pil_parts) > 1 and (
        (bool(bbox_image_base64) and (coverage_ok or visual_inflates_bbox) and not multicolumn_risk)
        or not bbox_image_base64
    )

    if len(pil_parts) <= 1 or not should_stitch_multipart:
        return {
            "image_base64": bbox_image_base64 or (image_parts[0]["image_base64"] if image_parts else ""),
            "bbox_image_base64": bbox_image_base64,
            "image_parts": image_parts,
            "assembled_markdown": _render_layout_markdown(layout_blocks),
        }

    gap = max(int(gap_px or config.CROSS_PAGE_STITCH_GAP_PX), 0)
    target_width = max(part.width for part in pil_parts)
    total_height = sum(part.height for part in pil_parts) + gap * (len(pil_parts) - 1)
    assembled = Image.new("RGB", (target_width, total_height), color="white")

    cursor_y = 0
    for part in pil_parts:
        part_x = (target_width - part.width) // 2
        assembled.paste(part, (part_x, cursor_y))
        cursor_y += part.height + gap

    return {
        "image_base64": _encode_pil_image(assembled),
        "bbox_image_base64": bbox_image_base64,
        "image_parts": image_parts,
        "assembled_markdown": _render_layout_markdown(layout_blocks),
    }


def stitch_question_images(
    first_image_base64: str,
    second_image_base64: str,
    gap_px: int | None = None,
) -> str:
    """
    将两张已裁剪的题目图片纵向拼接成一张完整题图，返回 JPEG base64。
    """
    if not first_image_base64:
        return second_image_base64
    if not second_image_base64:
        return first_image_base64

    gap = max(int(gap_px or config.CROSS_PAGE_STITCH_GAP_PX), 0)
    first_img = Image.open(BytesIO(base64.b64decode(first_image_base64))).convert("RGB")
    second_img = Image.open(BytesIO(base64.b64decode(second_image_base64))).convert("RGB")

    target_width = max(first_img.width, second_img.width)
    total_height = first_img.height + second_img.height + gap
    stitched = Image.new("RGB", (target_width, total_height), color="white")

    first_x = (target_width - first_img.width) // 2
    second_x = (target_width - second_img.width) // 2
    stitched.paste(first_img, (first_x, 0))
    stitched.paste(second_img, (second_x, first_img.height + gap))

    buf = BytesIO()
    stitched.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def stitch_question_with_figure(
    question_image_base64: str,
    figure_image_base64: str,
    gap_px: int | None = None,
) -> str:
    """
    将题图与补配示意图纵向拼接为增强题图。
    """
    return stitch_question_images(question_image_base64, figure_image_base64, gap_px=gap_px)


def _fallback_split(img: np.ndarray, n: int = 4) -> List[dict]:
    """最终保底：将图像按行均等分成 n 块（所有策略均失败时使用）"""
    h, w = img.shape[:2]
    step = h // n
    _log("warning", f"[LayoutRouter] ⚠ 保底均分切割（{n} 段），请检查版面策略配置")
    return [
        {
            "question_id": f"q{i + 1}",
            "bbox": [0, i * step, w, step if i < n - 1 else h - i * step],
        }
        for i in range(n)
    ]


def _is_acceptable(questions: List[dict]) -> bool:
    return len(questions) >= config.MIN_QUESTIONS_EXPECTED


def _layout_quality_ok(questions: List[dict], page_w: int, page_h: int) -> bool:
    if not _is_acceptable(questions):
        return False
    page_area = max(page_w * page_h, 1)
    total_area = 0
    tall_boxes = 0
    for q in questions:
        try:
            _, _, bw, bh = q["bbox"]
        except Exception:
            return False
        total_area += max(bw, 0) * max(bh, 0)
        if bh >= 120:
            tall_boxes += 1
    coverage_ratio = total_area / page_area
    # 经验阈值：覆盖太低往往只抓到局部标题/配图，不足以直接切题
    return coverage_ratio >= 0.22 and tall_boxes >= max(1, len(questions) // 2)


# ─────────────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────────────

def detect_questions(image_bytes: bytes) -> Tuple[np.ndarray, List[dict]]:
    """
    检测试卷中的题目区域。

    路由逻辑（config.LAYOUT_BACKEND）：
      paddle_cloud → PaddleOCR-VL-1.5 云端版面分析
      multimodal  → 多模态大模型整页拆题

    Returns:
        (img, questions)
        questions 每项结构：{question_id, bbox, [question_text, options,
                              student_answer, figure_count]}（后四项多模态时有值）
    """
    img = load_image(image_bytes)
    h, w = img.shape[:2]
    backend = config.LAYOUT_BACKEND.lower()

    _log("info",
         f"[LayoutRouter] 开始版面检测 backend={backend!r} "
         f"image={w}x{h} min_questions={config.MIN_QUESTIONS_EXPECTED}")

    questions: List[dict] = []

    # ── 1. Paddle 云端版面分析主路径（可选）─────────────────────────────────────
    if backend == "paddle_cloud":
        _log("info", "[LayoutRouter] 尝试 PaddleOCR-VL 云端版面分析...")
        try:
            from modules.layout_paddle_cloud import detect_layout
            questions = detect_layout(image_bytes, img)
            _log("info", f"[LayoutRouter] Paddle 云端返回 {len(questions)} 个候选区域")
            if _layout_quality_ok(questions, w, h):
                _log("info", f"[LayoutRouter] ✓ Paddle 云端成功，使用 {len(questions)} 道题")
                return img, questions
            _log("warning",
                 f"[LayoutRouter] ✗ Paddle 云端结果质量不足，降级至多模态")
        except Exception as e:
            _log("warning", f"[LayoutRouter] ✗ Paddle 云端失败，降级至多模态。原因: {e}")

    # ── 2. 多模态大模型整页拆题 ────────────────────────────────────────────────
    _log("info", "[LayoutRouter] 调用多模态大模型整页拆题...")
    try:
        from modules.layout_multimodal import recover_questions
        questions = recover_questions(img)
        if questions:
            _log("info",
                 f"[LayoutRouter] ✓ 多模态拆题成功，识别 {len(questions)} 道题：" +
                 str([q["question_id"] for q in questions]))
            return img, questions
        _log("warning", "[LayoutRouter] ✗ 多模态返回空列表，使用保底均分")
    except Exception as e:
        _log("warning", f"[LayoutRouter] ✗ 多模态失败: {e}，使用保底均分")

    # ── 3. 保底均分（不应触及，仅防崩溃）──────────────────────────────────────
    questions = _fallback_split(img, n=4)
    return img, questions


# ─────────────────────────────────────────────────────────────────────────────
# 裁剪
# ─────────────────────────────────────────────────────────────────────────────

def crop_questions(img: np.ndarray, questions: List[dict]) -> List[dict]:
    """
    根据 bbox 裁剪题目图像，并转换为 base64。

    Returns:
        questions 列表（每项新增 image_base64 字段）
    """
    results = []
    for q in questions:
        assembled = assemble_question_image(img, q)
        results.append({**q, **assembled})
    return results
