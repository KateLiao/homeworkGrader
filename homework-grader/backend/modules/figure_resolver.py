import json
import logging
import re
from typing import Any

import config
from modules.grading_prompts import (
    FIGURE_RESOLUTION_SYSTEM_PROMPT,
    FIGURE_RESOLUTION_USER_PROMPT,
    dumps_payload,
)
from modules.ocr_engine import get_client

logger = logging.getLogger(__name__)

_FIGURE_CUE_RE = re.compile(r"(如图|下图|上图|图中|由图|结合图|示意图|读图|统计图)")
_TABLE_CUE_RE = re.compile(r"(如表|下表|上表|表中|统计表|表格)")
_VISUAL_LABELS = {"image", "table", "formula", "seal"}
_RESOLUTION_VISUAL_LABELS = {"image", "table", "seal"}
_CHINESE_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,8}")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z]{2,8}")
_TOKEN_STOPWORDS = {
    "如图", "下图", "上图", "图中", "由图", "结合图", "如表", "下表", "上表", "表中",
    "统计图", "统计表", "示意图", "根据", "已知", "下列", "题中", "其中",
}


def _has_visual_block(question: dict[str, Any]) -> bool:
    blocks = question.get("layout_blocks", []) or []
    for block in blocks:
        label = str(block.get("label", "") or "").lower()
        if label in {"image", "table"}:
            return True
    return False


def _cue_kind(question_text: str) -> str:
    text = str(question_text or "")
    if _TABLE_CUE_RE.search(text):
        return "table"
    if _FIGURE_CUE_RE.search(text):
        return "figure"
    return ""


def _visual_blocks_mismatch(question: dict[str, Any]) -> bool:
    """检测已挂接图块的 question_no_hint 是否与题号严重不匹配。"""
    question_no = question.get("question_no")
    if question_no is None:
        return False
    blocks = question.get("layout_blocks", []) or []
    visual_blocks = [b for b in blocks if str(b.get("label", "") or "").lower() in {"image", "table"}]
    if not visual_blocks:
        return False
    mismatch = 0
    for vb in visual_blocks:
        hint = vb.get("question_no_hint") or vb.get("figure_title_question_no")
        if hint is not None and abs(int(hint) - int(question_no)) > 1:
            mismatch += 1
    return mismatch > 0 and mismatch >= len(visual_blocks) * 0.5


def should_attempt_figure_resolution(
    question: dict[str, Any],
    question_text: str,
    figure_count: int,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    cue_kind = _cue_kind(question_text)
    layout_missing_visual = not _has_visual_block(question)
    ocr_figure_count = int(figure_count or 0)
    visual_mismatch = _visual_blocks_mismatch(question)

    if cue_kind:
        reasons.append(f"题干命中{cue_kind}提示")
    if layout_missing_visual:
        reasons.append("当前题块未挂接 image/table")
    if visual_mismatch:
        reasons.append("已挂接图块的题号提示与当前题号严重不匹配，触发纠偏重判")
    if ocr_figure_count <= 0:
        reasons.append("视觉提取未识别到配图")
    elif layout_missing_visual:
        reasons.append("OCR 报告有配图但版式未挂接 image/table，以版式为准仍尝试补配")
    question_type = str(question.get("question_type", "") or "")
    subject = str(question.get("subject", "") or "")
    if cue_kind and (question_type in {"计算推导题", "主观题"} or subject == "数学"):
        reasons.append("题型/学科高度依赖图表")
    should_trigger = bool(cue_kind) and (layout_missing_visual or visual_mismatch)
    return should_trigger, reasons


def _question_keywords(text: str) -> set[str]:
    source = str(text or "")
    keywords: set[str] = set()
    for token in _CHINESE_TOKEN_RE.findall(source):
        if token not in _TOKEN_STOPWORDS:
            keywords.add(token)
    for token in _LATIN_TOKEN_RE.findall(source):
        keywords.add(token.upper())
    return keywords


def _keyword_overlap_score(question_text: str, candidate: dict[str, Any]) -> int:
    question_keywords = _question_keywords(question_text)
    candidate_text = " ".join(
        [
            str(candidate.get("caption_text", "") or ""),
            str(candidate.get("nearby_text_markdown", "") or ""),
        ]
    )
    candidate_keywords = _question_keywords(candidate_text)
    if not question_keywords or not candidate_keywords:
        return 0
    return len(question_keywords & candidate_keywords)


def _bbox_center(raw_bbox: list[int] | tuple[int, int, int, int]) -> tuple[float, float]:
    if len(raw_bbox) < 4:
        return 0.0, 0.0
    x, y, w, h = [float(v) for v in raw_bbox[:4]]
    return x + w / 2.0, y + h / 2.0


def _same_or_adjacent_page(question: dict[str, Any], candidate: dict[str, Any]) -> int:
    candidate_page = int(candidate.get("page_index", 0) or 0)
    source_indexes = [int(v) for v in question.get("source_indexes", []) or [question.get("source_index", 0)]]
    if candidate_page in source_indexes:
        return 2
    if any(abs(candidate_page - page_idx) == 1 for page_idx in source_indexes):
        return 1
    return 0


def prefilter_visual_candidates(
    question: dict[str, Any],
    question_text: str,
    *,
    max_candidates: int | None = None,
) -> list[dict[str, Any]]:
    cue_kind = _cue_kind(question_text)
    question_bbox = list(question.get("bbox", []) or [])
    question_no = question.get("question_no")
    question_cx, question_cy = _bbox_center(question_bbox)
    ranked: list[tuple[float, dict[str, Any]]] = []
    seen: set[tuple[int, str]] = set()
    for candidate in question.get("visual_candidates", []) or []:
        if not isinstance(candidate, dict):
            continue
        label = str(candidate.get("label", "") or "").lower()
        if label not in _RESOLUTION_VISUAL_LABELS:
            continue
        image_base64 = str(candidate.get("image_base64", "") or "")
        if not image_base64:
            continue
        candidate_page = int(candidate.get("page_index", 0) or 0)
        candidate_id = str(candidate.get("candidate_id", "") or "")
        dedupe_key = (candidate_page, candidate_id)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        page_relation = _same_or_adjacent_page(question, candidate)
        if page_relation == 0:
            continue
        score = 0.0
        score += 50.0 if page_relation == 2 else 18.0
        question_no_hint = candidate.get("question_no_hint")
        if question_no is not None and question_no_hint == question_no:
            score += 90.0
        elif question_no is not None and question_no_hint is not None and question_no_hint != question_no:
            score -= 25.0
        if cue_kind == "table" and label == "table":
            score += 24.0
        elif cue_kind == "figure" and label == "image":
            score += 18.0
        overlap_score = _keyword_overlap_score(question_text, candidate)
        score += overlap_score * 8.0
        candidate_bbox = list(candidate.get("bbox", []) or [])
        candidate_cx, candidate_cy = _bbox_center(candidate_bbox)
        if page_relation == 2 and len(candidate_bbox) >= 4 and len(question_bbox) >= 4:
            vertical_gap = abs(candidate_cy - question_cy)
            horizontal_gap = abs(candidate_cx - question_cx)
            score += max(0.0, 26.0 - vertical_gap / 42.0)
            score += max(0.0, 10.0 - horizontal_gap / 90.0)
        if str(candidate.get("caption_text", "") or "").strip():
            score += 5.0
        ranked.append((score, candidate))

    ranked.sort(key=lambda item: item[0], reverse=True)
    top_n = max(1, int(max_candidates or config.FIGURE_RESOLUTION_MAX_CANDIDATES))
    return [
        {
            **candidate,
            "prefilter_score": round(score, 3),
        }
        for score, candidate in ranked[:top_n]
    ]


def _stringify_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content or "")


def _parse_json(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _existing_visual_summary(question: dict[str, Any]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for block in question.get("layout_blocks", []) or []:
        if not isinstance(block, dict):
            continue
        label = str(block.get("label", "") or "").lower()
        if label not in {"image", "table"}:
            continue
        summary.append(
            {
                "label": label,
                "bbox": block.get("bbox", []),
                "question_no_hint": block.get("question_no_hint") or block.get("figure_title_question_no"),
                "caption_text": str(block.get("caption_text", "") or "")[:80],
            }
        )
    return summary[:6]


def _normalize_candidate_scores(candidates: list[dict[str, Any]], llm_result: dict[str, Any]) -> list[dict[str, Any]]:
    valid_ids = {str(item.get("candidate_id", "") or "") for item in candidates}
    normalized: list[dict[str, Any]] = []
    raw_scores = llm_result.get("candidate_scores", [])
    if isinstance(raw_scores, list):
        for item in raw_scores:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("candidate_id", "") or "").strip()
            if not cid or cid not in valid_ids:
                continue
            try:
                score = float(item.get("score", 0.0) or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            normalized.append(
                {
                    "candidate_id": cid,
                    "score": max(0.0, min(1.0, score)),
                    "evidence": str(item.get("evidence", "") or "").strip(),
                }
            )
    if normalized:
        normalized.sort(key=lambda x: x["score"], reverse=True)
    return normalized


def _normalize_llm_decision(candidates: list[dict[str, Any]], llm_result: dict[str, Any]) -> dict[str, Any]:
    valid_ids = {str(item.get("candidate_id", "") or "") for item in candidates}
    candidate_scores = _normalize_candidate_scores(candidates, llm_result)
    matched = bool(llm_result.get("matched", False))
    candidate_id = str(llm_result.get("candidate_id", "") or "").strip()
    confidence = float(llm_result.get("confidence", 0.0) or 0.0)
    reason = str(llm_result.get("reason", "") or "").strip()
    needs_stitch = bool(llm_result.get("needs_stitch", True))

    # 若模型显式给出逐候选打分，优先使用打分榜首作为候选。
    if candidate_scores:
        top = candidate_scores[0]
        candidate_id = top["candidate_id"]
        if confidence <= 0.0:
            confidence = top["score"]
        # 若 top1 与 top2 区分度很小，降低置信，鼓励保守 abstain。
        if len(candidate_scores) > 1:
            margin = top["score"] - candidate_scores[1]["score"]
            if margin < 0.08:
                confidence = min(confidence, 0.58)
                if not reason:
                    reason = "候选间区分度不足，保守不匹配"

    if candidate_id and candidate_id not in valid_ids:
        candidate_id = ""
        matched = False
        confidence = 0.0
        reason = reason or "模型返回候选不在预筛集合"

    if not matched:
        candidate_id = ""
    if not reason:
        reason = "模型未给出明确匹配证据"
    return {
        "matched": matched,
        "candidate_id": candidate_id,
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": reason,
        "needs_stitch": needs_stitch,
        "candidate_scores": candidate_scores,
    }


def _build_resolution_messages(
    question_text: str,
    question_image_base64: str,
    question: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    payload = {
        "question_id": question.get("question_id", ""),
        "question_no": question.get("question_no"),
        "question_text": question_text,
        "source_indexes": question.get("source_indexes", []),
        "figure_count": question.get("figure_count", 0),
        "cue_kind": _cue_kind(question_text) or "unknown",
        "is_cross_page": bool(question.get("is_cross_page", False)),
        "existing_visual_blocks": _existing_visual_summary(question),
        "candidate_summaries": [
            {
                "candidate_id": item.get("candidate_id", ""),
                "page_index": item.get("page_index", 0),
                "label": item.get("label", ""),
                "bbox": item.get("bbox", []),
                "caption_text": item.get("caption_text", ""),
                "nearby_text_markdown": item.get("nearby_text_markdown", ""),
                "question_no_hint": item.get("question_no_hint"),
                "prefilter_score": item.get("prefilter_score", 0.0),
            }
            for item in candidates
        ],
    }
    content: list[dict[str, Any]] = [{"type": "text", "text": FIGURE_RESOLUTION_USER_PROMPT.format(payload=dumps_payload(payload))}]
    if question_image_base64:
        content.append({"type": "text", "text": "当前题目图片如下："})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{question_image_base64}",
                    "detail": "high",
                },
            }
        )
    for idx, candidate in enumerate(candidates, 1):
        content.append(
            {
                "type": "text",
                "text": (
                    f"候选 {idx}（candidate_id={candidate.get('candidate_id', '')}, "
                    f"page_index={candidate.get('page_index', 0)}, label={candidate.get('label', '')}）\n"
                    f"caption_text: {candidate.get('caption_text', '')}\n"
                    f"nearby_text_markdown: {candidate.get('nearby_text_markdown', '')}\n"
                    f"question_no_hint: {candidate.get('question_no_hint')}\n"
                    f"prefilter_score: {candidate.get('prefilter_score', 0.0)}"
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{candidate.get('image_base64', '')}",
                    "detail": "high",
                },
            }
        )
    return [
        {"role": "system", "content": FIGURE_RESOLUTION_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _call_resolution_llm(
    question_id: str,
    question_text: str,
    question_image_base64: str,
    question: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    client = get_client()
    messages = _build_resolution_messages(question_text, question_image_base64, question, candidates)
    last_error = ""
    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=config.OPENAI_MODEL_VISION,
                messages=messages,
                max_tokens=config.FIGURE_RESOLUTION_MAX_TOKENS,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = _stringify_message_content(response.choices[0].message.content)
            data = _parse_json(raw)
            if data:
                logger.info("%s 示意图补配判定成功（第%s次）", question_id, attempt)
                return data
            last_error = "返回 JSON 为空"
        except Exception as exc:
            last_error = str(exc)
            logger.warning("%s 示意图补配判定第%s次失败: %s", question_id, attempt, exc)
    logger.error("%s 示意图补配判定全部失败，最后原因: %s", question_id, last_error)
    return {}


def resolve_missing_figure(
    question: dict[str, Any],
    question_text: str,
    question_image_base64: str,
    figure_count: int,
) -> dict[str, Any]:
    triggered, trigger_reasons = should_attempt_figure_resolution(question, question_text, figure_count)
    result: dict[str, Any] = {
        "triggered": triggered,
        "trigger_reasons": trigger_reasons,
        "prefiltered_candidates": [],
        "candidate_count": 0,
        "matched": False,
        "confidence": 0.0,
        "reason": "",
        "candidate_id": "",
        "needs_stitch": False,
        "selected_candidate": None,
        "candidate_scores": [],
    }
    if not triggered:
        return result

    candidates = prefilter_visual_candidates(
        question,
        question_text,
        max_candidates=max(config.FIGURE_RESOLUTION_MAX_CANDIDATES, 6),
    )
    result["prefiltered_candidates"] = [
        {
            "candidate_id": item.get("candidate_id", ""),
            "page_index": item.get("page_index", 0),
            "label": item.get("label", ""),
            "bbox": item.get("bbox", []),
            "question_no_hint": item.get("question_no_hint"),
            "prefilter_score": item.get("prefilter_score", 0.0),
        }
        for item in candidates
    ]
    result["candidate_count"] = len(candidates)
    if not candidates:
        result["reason"] = "规则预筛后无可用候选图"
        return result

    llm_result = _call_resolution_llm(
        question.get("question_id", ""),
        question_text,
        question_image_base64,
        question,
        candidates,
    )
    normalized = _normalize_llm_decision(candidates, llm_result)
    matched = bool(normalized.get("matched", False))
    candidate_id = str(normalized.get("candidate_id", "") or "").strip()
    confidence = float(normalized.get("confidence", 0.0) or 0.0)
    if not matched or not candidate_id or confidence < config.FIGURE_RESOLUTION_MIN_CONFIDENCE:
        result["reason"] = str(normalized.get("reason", "") or "模型未给出高置信匹配")
        result["confidence"] = confidence
        result["candidate_scores"] = normalized.get("candidate_scores", [])
        return result

    selected = next((item for item in candidates if str(item.get("candidate_id", "") or "") == candidate_id), None)
    if not selected:
        result["reason"] = "模型返回的 candidate_id 不在预筛结果中"
        result["confidence"] = confidence
        return result

    selected_page = int(selected.get("page_index", 0) or 0)
    source_indexes = [int(v) for v in question.get("source_indexes", []) or [question.get("source_index", 0)]]
    is_cross_page_figure = selected_page not in source_indexes
    needs_stitch = bool(normalized.get("needs_stitch", True)) or is_cross_page_figure

    result.update(
        {
            "matched": True,
            "confidence": confidence,
            "reason": str(normalized.get("reason", "") or ""),
            "candidate_id": candidate_id,
            "needs_stitch": needs_stitch,
            "selected_candidate": selected,
            "candidate_scores": normalized.get("candidate_scores", []),
        }
    )
    return result
