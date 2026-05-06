"""
单题批改模块
拆分为：预解题 -> 正式批改 -> 错题分析/改进建议
"""
import json
import logging
import re
import time
from threading import BoundedSemaphore
from typing import Any, Optional

from openai import OpenAI

import config
from modules.grading_prompts import (
    ANALYZE_SYSTEM_PROMPT,
    ANALYZE_USER_PROMPT,
    GRADE_SYSTEM_PROMPT,
    GRADE_USER_PROMPT,
    IMPROVEMENT_SYSTEM_PROMPT,
    IMPROVEMENT_USER_PROMPT,
    QUESTION_TYPE_RULES,
    SOLVE_ANSWER_SYSTEM_PROMPT,
    SOLVE_ANSWER_USER_PROMPT,
    SOLVE_EXPLAIN_SYSTEM_PROMPT,
    SOLVE_EXPLAIN_USER_PROMPT,
    SOLVE_SYSTEM_PROMPT,
    SOLVE_USER_PROMPT,
    dumps_payload,
    get_subject_rules,
)

logger = logging.getLogger(__name__)

_client: Optional[OpenAI] = None
_PRE_SOLVE_SEMAPHORE = BoundedSemaphore(max(1, config.PRE_SOLVE_CONCURRENCY))
_GRADE_SEMAPHORE = BoundedSemaphore(max(1, config.GRADE_CONCURRENCY))

VALID_RESULTS = {"正确", "错误", "部分正确"}

DEFAULT_MODEL_SOLUTION = {
    "subject": "未知",
    "question_type": "主观题",
    "answer": "",
    "selected_option": "",
    "final_answer_text": "",
    "explanation": "系统未能生成稳定的参考解析。",
    "knowledge_points": [],
    "is_objective": False,
}

DEFAULT_GRADING_RESULT = {
    "result": "错误",
    "sub_results": ["错误"],
    "score": 0.0,
    "max_score": 1.0,
    "correct_answer": "暂无",
    "explanation": "系统处理异常，请人工批改。",
    "error_reason": "系统未能稳定完成本题批改。",
    "suggestion": "建议老师复核本题。",
    "has_error": True,
    "has_partial": False,
    "reference_source": "unknown",
}

_LATEX_TOKEN_RE = re.compile(
    r"(\\pm|\\frac|\\sqrt|\\times|\\cdot|\\div|\\ge|\\le|\\neq|\\approx|\\sum|\\int|\\left|\\right)"
)


def _normalize_math_delimiters(text: str) -> str:
    """
    兜底修复：将“疑似 LaTeX 数学表达式”补齐 $...$，以便前端 KaTeX 渲染。
    规则尽量保守，避免把长段中文说明整段包进 $...$ 导致渲染失败。
    """
    if not text:
        return ""

    s = str(text)
    # 兼容部分模型输出：\(...\) / \[...\]
    s = re.sub(r"\\\((.*?)\\\)", r"$\1$", s, flags=re.DOTALL)
    s = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", s, flags=re.DOTALL)

    def wrap_line(line: str) -> str:
        raw = str(line)
        stripped = raw.strip()
        if not stripped:
            return raw
        if "$" in stripped:
            return raw

        has_token = bool(_LATEX_TOKEN_RE.search(stripped))
        has_script = "^" in stripped or "_" in stripped
        if not (has_token or has_script):
            return raw

        # 含大量中文时不强行整行包裹（更容易 KaTeX 报错）
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", stripped))
        if has_cjk and len(stripped) > 28:
            return raw

        # 避免把明显的自然语言整行包裹
        if stripped.endswith(("。", "；", "：", "？", "！")) and has_cjk:
            return raw

        return raw.replace(stripped, f"${stripped}$", 1)

    return "\n".join(wrap_line(line) for line in s.splitlines())


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            timeout=config.LLM_TIMEOUT,
        )
    return _client


def to_markdown(
    question_id: str,
    question_text: str,
    student_answer: str,
    options: Optional[list[str]] = None,
    image_base64: str = "",
    is_cross_page: bool = False,
    source_indexes: Optional[list[int]] = None,
) -> str:
    """
    将题目信息结构化为 Markdown，便于持久化与前端查看。
    """
    md_lines = [
        f"## 题目ID: {question_id}",
        "",
    ]
    if is_cross_page:
        page_indexes = ", ".join(str(int(idx) + 1) for idx in (source_indexes or []))
        md_lines += [
            f"> 跨页题：是（来源页：{page_indexes or '未知'}）",
            "",
        ]
    md_lines += [
        "### 题干",
        question_text or "（未能识别题干）",
        "",
    ]
    if options:
        md_lines += ["### 选项"]
        for idx, option in enumerate(options):
            md_lines.append(f"{chr(ord('A') + idx)}. {option}")
        md_lines.append("")
    md_lines += [
        "### 学生答案",
        student_answer if student_answer else "（学生未作答或未能识别）",
        "",
    ]
    if image_base64:
        md_lines += [
            "### 原图",
            f"![题目图片](data:image/jpeg;base64,{image_base64[:50]}...)",
            "",
        ]
    return "\n".join(md_lines)


def solve_question(question_context: dict, question_id: str = "") -> dict:
    """
    预先让模型独立做题，不参考学生答案。
    """
    payload = {
        "question_id": question_context.get("question_id", question_id),
        "question_text": question_context.get("question_text", ""),
        "question_markdown": question_context.get("question_markdown", ""),
        "options": question_context.get("options", []),
        "figure_count": question_context.get("figure_count", 0),
        "figure_refs": question_context.get("figure_refs", []),
        "is_cross_page": bool(question_context.get("is_cross_page", False)),
        "source_indexes": question_context.get("source_indexes", []),
        "split_warnings": question_context.get("split_warnings", []),
    }
    with _PRE_SOLVE_SEMAPHORE:
        # 两段式：先生成参考解析，再基于解析生成参考答案，降低“解析/答案”自相矛盾概率。
        explain_prompt = SOLVE_EXPLAIN_USER_PROMPT.format(payload=dumps_payload(payload))
        explain_messages = _build_messages(
            system_prompt=SOLVE_EXPLAIN_SYSTEM_PROMPT,
            user_prompt=explain_prompt,
            image_base64=question_context.get("image_base64", ""),
        )
        explain_data = _request_json(
            messages=explain_messages,
            model=config.OPENAI_MODEL_VISION if question_context.get("image_base64") else config.OPENAI_MODEL_TEXT,
            max_tokens=1200,
            question_id=question_id,
            action_name="预解题-参考解析",
        )
        if not explain_data:
            return _solve_question_one_shot(question_context, payload, question_id)

        normalized_explain = {
            "subject": str(explain_data.get("subject", "未知") or "未知").strip() or "未知",
            "question_type": str(explain_data.get("question_type", "主观题") or "主观题").strip() or "主观题",
            "explanation": str(explain_data.get("explanation", "") or "").strip(),
            "knowledge_points": explain_data.get("knowledge_points", []),
        }
        if not isinstance(normalized_explain["knowledge_points"], list):
            normalized_explain["knowledge_points"] = [str(normalized_explain["knowledge_points"])]
        normalized_explain["knowledge_points"] = [
            str(item).strip()
            for item in normalized_explain["knowledge_points"]
            if str(item).strip()
        ]
        if not normalized_explain["explanation"]:
            logger.warning("%s 预解题-参考解析返回了空 explanation，回退到一段式预解题", question_id)
            return _solve_question_one_shot(question_context, payload, question_id)

        answer_prompt = SOLVE_ANSWER_USER_PROMPT.format(
            payload=dumps_payload(payload),
            explanation=normalized_explain["explanation"],
        )
        answer_messages = _build_messages(
            system_prompt=SOLVE_ANSWER_SYSTEM_PROMPT,
            user_prompt=answer_prompt,
            image_base64=question_context.get("image_base64", ""),
        )
        answer_data = _request_json(
            messages=answer_messages,
            model=config.OPENAI_MODEL_VISION if question_context.get("image_base64") else config.OPENAI_MODEL_TEXT,
            max_tokens=500,
            question_id=question_id,
            action_name="预解题-参考答案",
        )
        if not answer_data:
            # 让后续流程仍能拿到解析，答案字段给空值兜底
            answer_data = {}

        # 合并为旧接口兼容的结构
        merged = {
            "subject": normalized_explain["subject"],
            "question_type": normalized_explain["question_type"],
            "answer": answer_data.get("answer", "") if isinstance(answer_data, dict) else "",
            "selected_option": answer_data.get("selected_option", "") if isinstance(answer_data, dict) else "",
            "final_answer_text": answer_data.get("final_answer_text", "") if isinstance(answer_data, dict) else "",
            "explanation": normalized_explain["explanation"] or "系统未能生成稳定的参考解析。",
            "knowledge_points": normalized_explain["knowledge_points"],
        }
        return _normalize_model_solution(merged)


def _solve_question_one_shot(question_context: dict, payload: dict, question_id: str) -> dict:
    prompt = SOLVE_USER_PROMPT.format(payload=dumps_payload(payload))
    messages = _build_messages(
        system_prompt=SOLVE_SYSTEM_PROMPT,
        user_prompt=prompt,
        image_base64=question_context.get("image_base64", ""),
    )
    data = _request_json(
        messages=messages,
        model=config.OPENAI_MODEL_VISION if question_context.get("image_base64") else config.OPENAI_MODEL_TEXT,
        max_tokens=1200,
        question_id=question_id,
        action_name="预解题",
    )
    if not data:
        return DEFAULT_MODEL_SOLUTION.copy()
    return _normalize_model_solution(data)
def grade_with_reference(
    question_context: dict,
    reference_answer: dict,
    model_solution: dict,
    question_id: str = "",
) -> dict:
    """
    正式批改：综合题目、学生答案、参考答案与模型预解题结果。
    """
    subject = model_solution.get("subject") or question_context.get("subject") or "未知"
    payload = {
        "question_id": question_context.get("question_id", question_id),
        "subject": subject,
        "question_type": question_context.get("question_type") or model_solution.get("question_type") or "主观题",
        "question_text": question_context.get("question_text", ""),
        "question_markdown": question_context.get("question_markdown", ""),
        "options": question_context.get("options", []),
        "student_answer": question_context.get("student_answer", ""),
        "figure_refs": question_context.get("figure_refs", []),
        "is_cross_page": bool(question_context.get("is_cross_page", False)),
        "source_indexes": question_context.get("source_indexes", []),
        "split_warnings": question_context.get("split_warnings", []),
        "reference_answer": reference_answer,
        "model_solution": model_solution,
    }
    prompt = GRADE_USER_PROMPT.format(
        subject_rules=get_subject_rules(subject),
        question_type_rules=QUESTION_TYPE_RULES,
        payload=dumps_payload(payload),
    )
    messages = _build_messages(
        system_prompt=GRADE_SYSTEM_PROMPT,
        user_prompt=prompt,
        image_base64=question_context.get("image_base64", ""),
    )
    with _GRADE_SEMAPHORE:
        data = _request_json(
            messages=messages,
            model=config.OPENAI_MODEL_VISION if question_context.get("image_base64") else config.OPENAI_MODEL_TEXT,
            max_tokens=1200,
            question_id=question_id,
            action_name="正式批改",
        )
    if not data:
        fallback = DEFAULT_GRADING_RESULT.copy()
        fallback["correct_answer"] = _stringify_answer(reference_answer.get("value"))
        fallback["reference_source"] = reference_answer.get("source", "unknown")
        return fallback
    return _normalize_grading_result(data, reference_answer)


def analyze_mistake(
    question_context: dict,
    reference_answer: dict,
    model_solution: dict,
    grading: dict,
    question_id: str = "",
) -> str:
    payload = _build_analysis_payload(question_context, reference_answer, model_solution, grading)
    prompt = ANALYZE_USER_PROMPT.format(
        subject_rules=get_subject_rules(payload["subject"]),
        payload=dumps_payload(payload),
    )
    with _GRADE_SEMAPHORE:
        text = _request_text(
            messages=[
                {"role": "system", "content": ANALYZE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=config.OPENAI_MODEL_TEXT,
            max_tokens=500,
            question_id=question_id,
            action_name="错题分析",
            default_text="你这道题的作答和参考答案存在明显偏差，建议老师结合题目要求进一步复核具体失分点。",
        )
    return _normalize_math_delimiters(text)


def generate_improvement(
    question_context: dict,
    reference_answer: dict,
    model_solution: dict,
    grading: dict,
    question_id: str = "",
) -> str:
    payload = _build_analysis_payload(question_context, reference_answer, model_solution, grading)
    prompt = IMPROVEMENT_USER_PROMPT.format(
        subject_rules=get_subject_rules(payload["subject"]),
        payload=dumps_payload(payload),
    )
    with _GRADE_SEMAPHORE:
        text = _request_text(
            messages=[
                {"role": "system", "content": IMPROVEMENT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=config.OPENAI_MODEL_TEXT,
            max_tokens=400,
            question_id=question_id,
            action_name="改进建议",
            default_text="你的答案已经接近正确，可以再补齐关键步骤或表达要点，让答案更加完整、规范。",
        )
    return _normalize_math_delimiters(text)


def _build_analysis_payload(
    question_context: dict,
    reference_answer: dict,
    model_solution: dict,
    grading: dict,
) -> dict:
    return {
        "question_id": question_context.get("question_id", ""),
        "subject": question_context.get("subject") or model_solution.get("subject") or "未知",
        "question_type": question_context.get("question_type") or model_solution.get("question_type") or "主观题",
        "question_text": question_context.get("question_text", ""),
        "question_markdown": question_context.get("question_markdown", ""),
        "options": question_context.get("options", []),
        "student_answer": question_context.get("student_answer", ""),
        "figure_refs": question_context.get("figure_refs", []),
        "is_cross_page": bool(question_context.get("is_cross_page", False)),
        "source_indexes": question_context.get("source_indexes", []),
        "split_warnings": question_context.get("split_warnings", []),
        "reference_answer": reference_answer,
        "model_solution": model_solution,
        "grading": {
            "result": grading.get("result", ""),
            "sub_results": grading.get("sub_results", []),
            "error_reason": grading.get("error_reason", ""),
            "suggestion": grading.get("suggestion", ""),
        },
    }


def _build_messages(system_prompt: str, user_prompt: str, image_base64: str = "") -> list[dict]:
    if image_base64:
        return [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}",
                            "detail": "high",
                        },
                    },
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _request_json(
    messages: list[dict],
    model: str,
    max_tokens: int,
    question_id: str,
    action_name: str,
) -> dict:
    client = get_client()
    last_error = ""
    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        request_max_tokens = max_tokens + 200 * (attempt - 1)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=request_max_tokens,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            choice = response.choices[0]
            finish_reason = str(getattr(choice, "finish_reason", "") or "")
            raw = _stringify_message_content(choice.message.content)
            data = _parse_json(raw)
            if data:
                logger.info(
                    "%s %s成功（第%s次，finish_reason=%s）",
                    question_id,
                    action_name,
                    attempt,
                    finish_reason or "unknown",
                )
                return data
            last_error = f"返回内容不是有效 JSON，finish_reason={finish_reason or 'unknown'}"
            logger.warning(
                "%s %s第%s次返回无效 JSON（finish_reason=%s，摘要=%s）",
                question_id,
                action_name,
                attempt,
                finish_reason or "unknown",
                _summarize_text(raw),
            )
        except Exception as e:
            last_error = str(e)
            logger.warning(f"{question_id} {action_name}第{attempt}次失败: {e}")
        if attempt < config.LLM_MAX_RETRIES:
            time.sleep(min(1.5 * attempt, 5))
    logger.error(f"{question_id} {action_name}全部失败，最后原因: {last_error}")
    return {}


def _request_text(
    messages: list[dict],
    model: str,
    max_tokens: int,
    question_id: str,
    action_name: str,
    default_text: str,
) -> str:
    client = get_client()
    last_error = ""
    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.3,
            )
            text = _stringify_message_content(response.choices[0].message.content).strip()
            if text:
                logger.info(f"{question_id} {action_name}成功（第{attempt}次）")
                return text
            last_error = "返回文本为空"
        except Exception as e:
            last_error = str(e)
            logger.warning(f"{question_id} {action_name}第{attempt}次失败: {e}")
        if attempt < config.LLM_MAX_RETRIES:
            time.sleep(min(1.5 * attempt, 5))
    logger.error(f"{question_id} {action_name}全部失败，最后原因: {last_error}")
    return default_text


def _normalize_model_solution(data: dict) -> dict:
    answer = data.get("answer", "")
    if isinstance(answer, list):
        answer = [str(item).strip() for item in answer]
    else:
        answer = str(answer or "").strip()
    knowledge_points = data.get("knowledge_points", [])
    if not isinstance(knowledge_points, list):
        knowledge_points = [str(knowledge_points)]
    subject = str(data.get("subject", "未知") or "未知").strip()
    question_type = str(data.get("question_type", "主观题") or "主观题").strip()
    selected_option = str(data.get("selected_option", "") or "").strip().upper()
    return {
        "subject": subject if subject else "未知",
        "question_type": question_type if question_type else "主观题",
        "answer": answer,
        "selected_option": selected_option,
        "final_answer_text": str(data.get("final_answer_text", "") or "").strip(),
        "explanation": _normalize_math_delimiters(str(data.get("explanation", "") or "")),
        "knowledge_points": [str(item).strip() for item in knowledge_points if str(item).strip()],
        "is_objective": bool(selected_option),
    }


def _normalize_grading_result(data: dict, reference_answer: dict) -> dict:
    sub_results = _normalize_sub_results(data.get("sub_results"))
    if not sub_results:
        sub_results = [_normalize_result(data.get("result"))]
    result = _summarize_result(sub_results)
    max_score = float(len(sub_results))
    score = _calculate_score(sub_results)
    error_reason = str(data.get("error_reason", "") or "")
    suggestion = str(data.get("suggestion", "") or "")
    if result == "正确":
        error_reason = ""
        suggestion = ""
    return {
        "result": result,
        "sub_results": sub_results,
        "score": score,
        "max_score": max_score,
        "correct_answer": _normalize_math_delimiters(str(
            data.get("correct_answer")
            or _stringify_answer(reference_answer.get("value"))
            or "暂无"
        )),
        "explanation": _normalize_math_delimiters(str(
            data.get("explanation")
            or reference_answer.get("explanation")
            or ""
        )),
        "error_reason": _normalize_math_delimiters(error_reason),
        "suggestion": _normalize_math_delimiters(suggestion),
        "has_error": "错误" in sub_results,
        "has_partial": "部分正确" in sub_results,
        "reference_source": reference_answer.get("source", "unknown"),
    }


def _normalize_sub_results(value: Any) -> list[str]:
    if isinstance(value, list):
        results = [_normalize_result(item) for item in value]
        return [item for item in results if item]
    normalized = _normalize_result(value)
    return [normalized] if normalized else []


def _normalize_result(value: Any) -> str:
    text = str(value or "").strip()
    return text if text in VALID_RESULTS else "错误"


def _calculate_score(sub_results: list[str]) -> float:
    score = 0.0
    for item in sub_results:
        if item == "正确":
            score += 1.0
        elif item == "部分正确":
            score += 0.5
    return score


def _summarize_result(sub_results: list[str]) -> str:
    if not sub_results:
        return "错误"
    if all(item == "正确" for item in sub_results):
        return "正确"
    if "错误" in sub_results:
        return "错误"
    return "部分正确"


def _stringify_answer(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "；".join(str(item) for item in value)
    return str(value)


def _stringify_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content or "")


def _clean_json_candidate(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start < 0:
        return ""
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    return ""


def _summarize_text(text: str, limit: int = 220) -> str:
    compact = re.sub(r"\s+", " ", (text or "")).strip()
    if not compact:
        return "empty"
    if len(compact) <= limit:
        return compact
    half = max(40, limit // 2)
    return f"{compact[:half]} ... {compact[-half:]}"


def _parse_json(text: str) -> dict:
    text = _clean_json_candidate(text)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        extracted = _extract_first_json_object(text)
        if not extracted:
            return {}
        try:
            data = json.loads(extracted)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
