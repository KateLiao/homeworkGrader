"""
汇总报告生成模块
基于所有题目的批改结果生成整体分析报告，并按小题维度统计正确率。
"""
import json
import logging
import re
from typing import List, Optional

from openai import OpenAI

import config
from modules.knowledge_mapper import analyze_weak_knowledge

logger = logging.getLogger(__name__)

_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            timeout=config.LLM_TIMEOUT,
        )
    return _client


REPORT_PROMPT = """基于以下学生作业批改结果与结构化知识点统计，生成整体分析报告：

【逐题摘要】
{results}

【知识点统计】
{knowledge_stats}

请输出：
1. 主要错误类型（最多3类，用简短词语描述）
2. 知识点薄弱项（最多3项，优先与结构化知识点统计保持一致）
3. 学习建议（可留空，最终建议由独立学习建议函数生成）

JSON格式输出（不要markdown代码块）：
{{
  "error_types": ["计算错误", "概念混淆"],
  "weak_points": ["一元二次方程", "分数运算"],
  "suggestions": ""
}}"""

LEARNING_SUGGESTION_PROMPT = """你是一位负责给学生写“简短且可执行”学习建议的老师。

请基于以下输入，给出 1 段中文学习建议：

【批改结论（逐题）】
{grading_conclusions}

【错题讲解 / 改进建议（逐题）】
{post_analyses}

【错因分析（逐题）】
{error_reasons}

【薄弱知识点】
{weak_points}

要求：
1. 输出 80~140 字，1 段话；
2. 先点出最优先改进方向，再给出 2~3 个可执行动作；
3. 尽量结合薄弱知识点名称，不要泛泛而谈；
4. 不要输出 JSON、不要分点、不要出现“作为AI”之类表述。"""

DEFAULT_REPORT = {
    "accuracy": "0%",
    "error_types": ["系统异常"],
    "weak_points": [],
    "suggestions": "报告生成失败，请人工分析",
    "weak_knowledge_suggestions": "",
    "weak_knowledge_stats": [],
    "weak_knowledge_graph": {"nodes": [], "edges": []},
    "mapping_coverage": {
        "mapped_questions": 0,
        "high_confidence_questions": 0,
        "total_questions": 0,
    },
    "total_questions": 0,
    "total_items": 0,
    "earned_score": 0.0,
    "correct_count": 0,
    "wrong_count": 0,
    "partial_count": 0,
}


def generate_report(results: List[dict]) -> dict:
    """
    生成整体分析报告。
    """
    if not results:
        return DEFAULT_REPORT.copy()

    local_stats = _local_stats(results)
    knowledge_analysis = analyze_weak_knowledge(results)
    summary_items = []
    for r in results:
        grading = r.get("grading", {})
        knowledge_mapping = r.get("knowledge_mapping", {}) or {}
        summary_items.append({
            "question_id": r.get("question_id"),
            "subject": r.get("subject", ""),
            "question_type": r.get("question_type", ""),
            "question_text": r.get("question_text", "")[:200],
            "student_answer": r.get("student_answer", "")[:100],
            "result": grading.get("result", ""),
            "sub_results": grading.get("sub_results", []),
            "error_reason": grading.get("error_reason", ""),
            "post_analysis": (r.get("post_analysis", {}).get("content", "") or "")[:120],
            "knowledge_points": [
                point.get("name", "")
                for point in (knowledge_mapping.get("primary_points") or [])
                if point.get("name")
            ],
        })

    prompt = REPORT_PROMPT.format(
        results=json.dumps(summary_items, ensure_ascii=False, indent=2),
        knowledge_stats=json.dumps(knowledge_analysis["weak_knowledge_stats"][:5], ensure_ascii=False, indent=2),
    )
    client = get_client()

    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=config.OPENAI_MODEL_TEXT,
                messages=[
                    {"role": "system", "content": "你是一位专业的教育分析师，负责分析学生作业情况。请严格按JSON格式输出。"},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=600,
                temperature=0.1,
                response_format={"type": "json_object"},
            )

            raw = response.choices[0].message.content or "{}"
            data = _parse_json(raw)
            if data:
                logger.info(f"报告生成成功（第{attempt}次）")
                weak_points = knowledge_analysis["weak_points"] or data.get("weak_points", [])
                suggestions = _generate_learning_suggestion(results, weak_points)
                return {
                    "accuracy": local_stats["accuracy"],
                    "error_types": data.get("error_types", []),
                    "weak_points": weak_points,
                    "suggestions": suggestions,
                    "weak_knowledge_suggestions": suggestions,
                    "weak_knowledge_stats": knowledge_analysis["weak_knowledge_stats"],
                    "weak_knowledge_graph": knowledge_analysis["weak_knowledge_graph"],
                    "mapping_coverage": knowledge_analysis["mapping_coverage"],
                    **local_stats,
                }

        except Exception as e:
            logger.warning(f"报告生成第{attempt}次失败: {e}")

    logger.error("报告生成全部失败，使用本地统计结果")
    fallback_suggestion = _generate_learning_suggestion(results, knowledge_analysis["weak_points"])
    return {
        **DEFAULT_REPORT,
        **local_stats,
        "accuracy": local_stats["accuracy"],
        "weak_points": knowledge_analysis["weak_points"],
        "suggestions": fallback_suggestion,
        "weak_knowledge_suggestions": fallback_suggestion,
        "weak_knowledge_stats": knowledge_analysis["weak_knowledge_stats"],
        "weak_knowledge_graph": knowledge_analysis["weak_knowledge_graph"],
        "mapping_coverage": knowledge_analysis["mapping_coverage"],
    }


def _local_stats(results: List[dict]) -> dict:
    """
    本地统计正确率，按小题分值：正确=1，部分正确=0.5，错误=0。
    兼容旧任务：若没有 sub_results，则退化到题目级 result。
    """
    total_questions = len(results)
    total_items = 0
    correct_count = 0
    wrong_count = 0
    partial_count = 0
    earned_score = 0.0

    for result in results:
        grading = result.get("grading", {}) or {}
        sub_results = grading.get("sub_results")
        if not isinstance(sub_results, list) or not sub_results:
            sub_results = [grading.get("result", "错误")]

        total_items += len(sub_results)
        for item in sub_results:
            if item == "正确":
                correct_count += 1
                earned_score += 1.0
            elif item == "部分正确":
                partial_count += 1
                earned_score += 0.5
            else:
                wrong_count += 1

    accuracy_pct = round(earned_score / total_items * 100) if total_items > 0 else 0
    return {
        "total_questions": total_questions,
        "total_items": total_items,
        "earned_score": round(earned_score, 2),
        "correct_count": correct_count,
        "wrong_count": wrong_count,
        "partial_count": partial_count,
        "accuracy": f"{accuracy_pct}%",
    }


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _fallback_suggestions(weak_points: list[str]) -> str:
    if not weak_points:
        return "当前未识别出稳定的薄弱知识点，建议继续积累更多作业样本后再综合分析。"
    top_points = "、".join(weak_points[:3])
    return f"建议优先复习 {top_points} 相关内容，先补前置概念，再针对易错题型做 2~3 题专项练习，巩固解题步骤与表达规范。"


def _generate_learning_suggestion(results: List[dict], weak_points: list[str]) -> str:
    conclusions: list[str] = []
    post_analyses: list[str] = []
    error_reasons: list[str] = []

    for idx, item in enumerate(results, start=1):
        grading = item.get("grading", {}) or {}
        post_analysis = item.get("post_analysis", {}) or {}
        qid = item.get("question_id", f"q{idx}")
        result = str(grading.get("result", "") or "").strip()
        sub_results = grading.get("sub_results") or []
        if result or sub_results:
            conclusions.append(
                f"{qid}: 判定={result or '未知'}"
                + (f"，小题={';'.join(str(x) for x in sub_results[:5])}" if sub_results else "")
            )
        pa_content = str(post_analysis.get("content", "") or "").strip()
        if pa_content:
            post_analyses.append(f"{qid}: {pa_content[:160]}")
        er_content = str(grading.get("error_reason", "") or "").strip()
        if er_content:
            error_reasons.append(f"{qid}: {er_content[:120]}")

    prompt = LEARNING_SUGGESTION_PROMPT.format(
        grading_conclusions=json.dumps(conclusions[:20], ensure_ascii=False, indent=2),
        post_analyses=json.dumps(post_analyses[:20], ensure_ascii=False, indent=2),
        error_reasons=json.dumps(error_reasons[:20], ensure_ascii=False, indent=2),
        weak_points=json.dumps((weak_points or [])[:5], ensure_ascii=False, indent=2),
    )

    try:
        response = get_client().chat.completions.create(
            model=config.OPENAI_MODEL_TEXT,
            messages=[
                {"role": "system", "content": "你是一位有经验的中学学科老师，擅长给出有针对性的学习建议。"},
                {"role": "user", "content": prompt},
            ],
            max_tokens=220,
            temperature=0.2,
        )
        suggestion = str(response.choices[0].message.content or "").strip()
        if suggestion:
            return suggestion
    except Exception as e:
        logger.warning(f"学习建议生成失败: {e}")

    return _fallback_suggestions(weak_points)
