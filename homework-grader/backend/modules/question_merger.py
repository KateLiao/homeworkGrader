import json
import logging
import re
from copy import deepcopy
from typing import Any

import config
from modules.grading_prompts import (
    CROSS_PAGE_MERGE_SYSTEM_PROMPT,
    CROSS_PAGE_MERGE_USER_PROMPT,
    dumps_payload,
)
from modules.image_processor import stitch_question_images
from modules.ocr_engine import extract_text, get_client

logger = logging.getLogger(__name__)
_QUESTION_START_RE = re.compile(r"^\s*(第?\s*\d{1,3}\s*[题\.．、:：])")


def merge_cross_page_questions(questions: list[dict], source_images: list[dict]) -> list[dict]:
    """
    尝试将相邻两页边界处、被判定为同一道题的题块合并。
    第一版仅处理“上一页最后一题 + 下一页第一题”。
    """
    if not config.ENABLE_CROSS_PAGE_MERGE or len(questions) < 2 or len(source_images) < 2:
        return questions

    source_map = {int(item.get("source_index", -1)): item for item in source_images}
    grouped = _group_questions_by_page(questions)
    page_indexes = sorted(grouped)
    if len(page_indexes) < 2:
        return questions

    merged_questions: list[dict] = []
    skip_first_by_page: dict[int, bool] = {}

    for page_pos, source_index in enumerate(page_indexes):
        page_questions = list(grouped.get(source_index, []))
        if skip_first_by_page.get(source_index):
            page_questions = page_questions[1:]
        if not page_questions:
            continue

        merged_this_page = False
        next_page_index = page_indexes[page_pos + 1] if page_pos + 1 < len(page_indexes) else None
        if next_page_index is not None and next_page_index == source_index + 1:
            next_page_questions = list(grouped.get(next_page_index, []))
            if skip_first_by_page.get(next_page_index):
                next_page_questions = next_page_questions[1:]
            if next_page_questions:
                current_last = page_questions[-1]
                next_first = next_page_questions[0]
                preview_first = _prepare_question_preview(current_last)
                preview_second = _prepare_question_preview(next_first)
                if _should_consider_pair(current_last, next_first, preview_first, preview_second, source_map):
                    decision = _judge_cross_page_merge(
                        current_last,
                        next_first,
                        preview_first,
                        preview_second,
                        source_map,
                    )
                    if decision.get("should_merge"):
                        merged_questions.extend(page_questions[:-1])
                        merged_questions.append(
                            _merge_question_pair(
                                current_last,
                                next_first,
                                preview_first,
                                preview_second,
                                decision,
                            )
                        )
                        skip_first_by_page[next_page_index] = True
                        merged_this_page = True

        if not merged_this_page:
            merged_questions.extend(page_questions)

    return merged_questions


def _group_questions_by_page(questions: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for question in questions:
        source_index = int(question.get("source_index", 0))
        grouped.setdefault(source_index, []).append(question)
    for page_questions in grouped.values():
        page_questions.sort(key=_question_sort_key)
    return grouped


def _question_sort_key(question: dict) -> tuple[float, int, int]:
    candidate_order = question.get("candidate_order")
    if candidate_order is not None:
        return float(candidate_order), 0, 0
    return (10**6, *_bbox_sort_key(question.get("bbox", [])))


def _bbox_sort_key(bbox: list[int]) -> tuple[int, int]:
    if len(bbox) >= 2:
        return int(bbox[1]), int(bbox[0])
    return 10**9, 10**9


def _should_consider_pair(
    first_question: dict,
    second_question: dict,
    first_preview: dict,
    second_preview: dict,
    source_map: dict[int, dict],
) -> bool:
    first_page = source_map.get(int(first_question.get("source_index", -1)), {})
    second_page = source_map.get(int(second_question.get("source_index", -1)), {})
    first_h = max(int(first_page.get("page_height", 0) or 0), 1)
    second_h = max(int(second_page.get("page_height", 0) or 0), 1)
    first_bbox = first_question.get("bbox", [])
    second_bbox = second_question.get("bbox", [])
    if len(first_bbox) < 4 or len(second_bbox) < 4:
        return False

    first_bottom_ratio = (int(first_bbox[1]) + int(first_bbox[3])) / first_h
    second_top_ratio = int(second_bbox[1]) / second_h
    x_overlap_ratio = _x_overlap_ratio(first_bbox, second_bbox)

    geometry_ok = (
        first_bottom_ratio >= config.CROSS_PAGE_BOTTOM_RATIO
        and second_top_ratio <= config.CROSS_PAGE_TOP_RATIO
        and x_overlap_ratio >= config.CROSS_PAGE_X_OVERLAP_RATIO
    )
    if not geometry_ok:
        return False

    upper_text = str(first_preview.get("question_text", "") or "").strip()
    lower_text = str(second_preview.get("question_text", "") or "").strip()
    if not _is_continuation_candidate(second_question) and _looks_like_new_question_start(lower_text):
        return False

    # 允许“上一题未完”或“下一页明显续接”任一条件通过，避免误把新题送入 LLM。
    return (
        _upper_may_be_unfinished(upper_text)
        or _lower_has_continuation_signal(lower_text)
        or _is_continuation_candidate(second_question)
    )


def _x_overlap_ratio(first_bbox: list[int], second_bbox: list[int]) -> float:
    first_x0 = int(first_bbox[0])
    first_x1 = first_x0 + int(first_bbox[2])
    second_x0 = int(second_bbox[0])
    second_x1 = second_x0 + int(second_bbox[2])
    overlap = max(0, min(first_x1, second_x1) - max(first_x0, second_x0))
    min_width = max(1, min(int(first_bbox[2]), int(second_bbox[2])))
    return overlap / min_width


def _prepare_question_preview(question: dict) -> dict:
    preview = {
        "question_text": str(question.get("question_text", "") or question.get("question_markdown", "") or "").strip(),
        "student_answer": str(question.get("student_answer", "") or "").strip(),
        "options": question.get("options", []) if isinstance(question.get("options"), list) else [],
        "figure_count": int(question.get("figure_count", 0) or 0),
    }
    if preview["question_text"]:
        return preview

    image_base64 = str(question.get("image_base64", "") or question.get("bbox_image_base64", "") or "")
    if not image_base64:
        return preview

    qid = str(question.get("question_id", "") or "unknown")
    try:
        ocr_preview = extract_text(image_base64, f"{qid}-merge-preview")
        preview["question_text"] = str(ocr_preview.get("question_text", "") or "").strip()
        preview["student_answer"] = str(ocr_preview.get("student_answer", "") or "").strip()
        preview["options"] = ocr_preview.get("options", []) if isinstance(ocr_preview.get("options"), list) else []
        preview["figure_count"] = int(ocr_preview.get("figure_count", 0) or 0)
    except Exception as exc:
        logger.warning("%s 跨页预览 OCR 失败: %s", qid, exc)
    return preview


def _judge_cross_page_merge(
    first_question: dict,
    second_question: dict,
    first_preview: dict,
    second_preview: dict,
    source_map: dict[int, dict],
) -> dict:
    first_bbox = first_question.get("bbox", [])
    second_bbox = second_question.get("bbox", [])
    first_page = source_map.get(int(first_question.get("source_index", -1)), {})
    second_page = source_map.get(int(second_question.get("source_index", -1)), {})

    payload = {
        "upper_question": {
            "question_id": first_question.get("question_id", ""),
            "source_index": first_question.get("source_index", 0),
            "bbox": first_bbox,
            "question_text": first_preview.get("question_text", ""),
            "options": first_preview.get("options", []),
            "student_answer": first_preview.get("student_answer", ""),
            "figure_count": first_preview.get("figure_count", 0),
        },
        "lower_question": {
            "question_id": second_question.get("question_id", ""),
            "source_index": second_question.get("source_index", 0),
            "bbox": second_bbox,
            "question_text": second_preview.get("question_text", ""),
            "options": second_preview.get("options", []),
            "student_answer": second_preview.get("student_answer", ""),
            "figure_count": second_preview.get("figure_count", 0),
        },
        "position_hints": {
            "upper_page_file_name": first_page.get("file_name", ""),
            "lower_page_file_name": second_page.get("file_name", ""),
            "upper_bottom_ratio": _safe_ratio((int(first_bbox[1]) + int(first_bbox[3])), first_page.get("page_height", 1)),
            "lower_top_ratio": _safe_ratio(int(second_bbox[1]), second_page.get("page_height", 1)),
            "x_overlap_ratio": _x_overlap_ratio(first_bbox, second_bbox),
        },
    }

    prompt = CROSS_PAGE_MERGE_USER_PROMPT.format(payload=dumps_payload(payload))
    first_image_base64 = str(first_question.get("image_base64", "") or first_question.get("bbox_image_base64", "") or "")
    second_image_base64 = str(second_question.get("image_base64", "") or second_question.get("bbox_image_base64", "") or "")
    messages = [
        {"role": "system", "content": CROSS_PAGE_MERGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{first_image_base64}",
                        "detail": "high",
                    },
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{second_image_base64}",
                        "detail": "high",
                    },
                },
                {"type": "text", "text": prompt},
            ],
        },
    ]

    client = get_client()
    question_id = f"{first_question.get('question_id', '')}+{second_question.get('question_id', '')}"
    last_error = ""
    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=config.OPENAI_MODEL_VISION,
                messages=messages,
                max_tokens=config.CROSS_PAGE_MERGE_MAX_TOKENS,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = _stringify_content(response.choices[0].message.content)
            data = _parse_json(raw)
            if data:
                confidence = _normalize_confidence(data.get("confidence", 0))
                should_merge = _normalize_bool(data.get("should_merge", False))
                if should_merge and confidence < config.CROSS_PAGE_MIN_CONFIDENCE:
                    should_merge = False
                    logger.info(
                        "%s 跨页归并置信度不足，拒绝合并: confidence=%.3f < %.3f",
                        question_id,
                        confidence,
                        config.CROSS_PAGE_MIN_CONFIDENCE,
                    )
                decision = {
                    "should_merge": should_merge,
                    "reason": str(data.get("reason", "") or "").strip(),
                    "confidence": confidence,
                }
                logger.info("%s 跨页归并判断: %s", question_id, decision)
                return decision
            last_error = "返回内容不是有效 JSON"
        except Exception as exc:
            last_error = str(exc)
            logger.warning("%s 跨页归并第%s次失败: %s", question_id, attempt, exc)
    logger.warning("%s 跨页归并回退为不合并，原因: %s", question_id, last_error)
    return {"should_merge": False, "reason": last_error or "merge_check_failed", "confidence": 0.0}


def _merge_question_pair(
    first_question: dict,
    second_question: dict,
    first_preview: dict,
    second_preview: dict,
    decision: dict,
) -> dict:
    merged = deepcopy(first_question)
    first_layout_blocks = [
        {
            **block,
            "source_index": int(block.get("source_index", first_question.get("source_index", 0))),
        }
        for block in (first_question.get("layout_blocks", []) or [])
        if isinstance(block, dict)
    ]
    second_layout_blocks = [
        {
            **block,
            "source_index": int(block.get("source_index", second_question.get("source_index", 0))),
        }
        for block in (second_question.get("layout_blocks", []) or [])
        if isinstance(block, dict)
    ]
    merged["source_index"] = first_question.get("source_index", 0)
    merged["source_indexes"] = [
        int(first_question.get("source_index", 0)),
        int(second_question.get("source_index", 0)),
    ]
    merged["bbox"] = first_question.get("bbox", [])
    merged["bbox_parts"] = [
        first_question.get("bbox", []),
        second_question.get("bbox", []),
    ]
    merged["image_base64"] = stitch_question_images(
        str(first_question.get("image_base64", "") or first_question.get("bbox_image_base64", "") or ""),
        str(second_question.get("image_base64", "") or second_question.get("bbox_image_base64", "") or ""),
    )
    merged["bbox_image_base64"] = stitch_question_images(
        str(first_question.get("bbox_image_base64", "") or first_question.get("image_base64", "") or ""),
        str(second_question.get("bbox_image_base64", "") or second_question.get("image_base64", "") or ""),
    )
    merged["question_text"] = _combine_text(
        first_preview.get("question_text", ""),
        second_preview.get("question_text", ""),
    )
    merged["question_markdown"] = _combine_text(
        str(first_question.get("question_markdown", "") or ""),
        str(second_question.get("question_markdown", "") or ""),
    )
    merged["student_answer"] = _combine_text(
        first_preview.get("student_answer", ""),
        second_preview.get("student_answer", ""),
    )
    merged["options"] = _merge_options(
        first_preview.get("options", []),
        second_preview.get("options", []),
    )
    merged["figure_count"] = int(first_preview.get("figure_count", 0) or 0) + int(
        second_preview.get("figure_count", 0) or 0
    )
    merged["layout_blocks"] = first_layout_blocks + second_layout_blocks
    merged["layout_blocks_parts"] = [first_layout_blocks, second_layout_blocks]
    merged["image_part_count"] = int(first_question.get("image_part_count", 0) or 0) + int(
        second_question.get("image_part_count", 0) or 0
    )
    merged["assembled_markdown"] = _combine_text(
        str(first_question.get("assembled_markdown", "") or ""),
        str(second_question.get("assembled_markdown", "") or ""),
    )
    merged["figure_refs"] = _merge_options(
        first_question.get("figure_refs", []),
        second_question.get("figure_refs", []),
    )
    merged["splitter_source"] = (
        str(first_question.get("splitter_source", "") or "")
        or str(second_question.get("splitter_source", "") or "")
    )
    merged["page_markdown_source"] = _combine_text(
        str(first_question.get("page_markdown_source", "") or ""),
        str(second_question.get("page_markdown_source", "") or ""),
    )
    first_split_conf = _normalize_confidence(first_question.get("split_confidence", 0.0))
    second_split_conf = _normalize_confidence(second_question.get("split_confidence", 0.0))
    merged["split_confidence"] = (
        min(first_split_conf, second_split_conf)
        if first_split_conf and second_split_conf
        else max(first_split_conf, second_split_conf)
    )
    merged["split_warnings"] = _merge_options(
        first_question.get("split_warnings", []),
        second_question.get("split_warnings", []),
    )
    merged["is_cross_page"] = True
    merged["merged_from_question_ids"] = [
        str(first_question.get("question_id", "") or ""),
        str(second_question.get("question_id", "") or ""),
    ]
    merged["merge_reason"] = str(decision.get("reason", "") or "").strip()
    merged["merge_confidence"] = _normalize_confidence(decision.get("confidence", 0))
    return merged


def _merge_options(first_options: list[Any], second_options: list[Any]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in list(first_options or []) + list(second_options or []):
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        merged.append(text)
    return merged


def _combine_text(first_text: str, second_text: str) -> str:
    first = str(first_text or "").strip()
    second = str(second_text or "").strip()
    if not first:
        return second
    if not second:
        return first
    if first == second:
        return first
    if first in second:
        return second
    if second in first:
        return first
    return f"{first}\n{second}"


def _safe_ratio(numerator: int, denominator: Any) -> float:
    try:
        return float(numerator) / max(float(denominator), 1.0)
    except (TypeError, ValueError):
        return 0.0


def _normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        confidence = 0.0
    return max(0.0, min(confidence, 1.0))


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y"}


def _is_continuation_candidate(question: dict) -> bool:
    return bool(question.get("is_continuation_candidate", False))


def _looks_like_new_question_start(text: str) -> bool:
    content = str(text or "").strip()
    if not content:
        return False
    if _QUESTION_START_RE.search(content):
        return True
    # 常见分节标题，通常是新题或新部分开头
    return content.startswith(("【", "一、", "二、", "三、", "（一）", "(一)"))


def _upper_may_be_unfinished(text: str) -> bool:
    content = str(text or "").strip()
    if not content:
        return True
    if content.endswith(("。", "！", "？", ".", "!", "?", "】")):
        return False
    if "如下图" in content or "见图" in content or "继续" in content:
        return True
    return True


def _lower_has_continuation_signal(text: str) -> bool:
    content = str(text or "").strip()
    if not content:
        return False
    return content.startswith(("续", "接上页", "承上", "继续")) or "如图" in content


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content or "")


def _parse_json(text: str) -> dict:
    cleaned = str(text or "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return {}
