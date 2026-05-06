from typing import Any, Optional


def _normalize_answer(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        normalized = [str(item).strip() for item in value if str(item).strip()]
        return normalized or None
    text = str(value).strip()
    return text or None


def resolve_reference_answer(question: dict) -> Optional[dict]:
    """
    从题目上下文中解析已有标准答案。
    当前实现先兼容潜在的上游字段，未来可在此接入题库或外部答案服务。
    """
    if not question:
        return None

    if isinstance(question.get("reference_answer"), dict):
        answer_obj = question["reference_answer"]
        value = _normalize_answer(answer_obj.get("value"))
        if value is not None:
            return {
                "source": answer_obj.get("source", "ground_truth"),
                "value": value,
                "explanation": str(answer_obj.get("explanation", "") or ""),
            }

    candidate_keys = (
        "correct_answer",
        "standard_answer",
        "reference_answer_text",
        "answer",
        "answers",
    )
    for key in candidate_keys:
        value = _normalize_answer(question.get(key))
        if value is not None:
            return {
                "source": "ground_truth",
                "value": value,
                "explanation": str(question.get("answer_explanation", "") or ""),
            }

    return None
