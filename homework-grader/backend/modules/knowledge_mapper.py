"""
知识图谱映射与薄弱知识点分析模块
使用“LLM 语义抽取 + 规则候选召回 + LLM 受限选择”的方式降低幻觉。
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from openai import OpenAI

import config
from modules.grading_prompts import (
    KNOWLEDGE_EXTRACT_SYSTEM_PROMPT,
    KNOWLEDGE_EXTRACT_USER_PROMPT,
    KNOWLEDGE_SELECT_SYSTEM_PROMPT,
    KNOWLEDGE_SELECT_USER_PROMPT,
    dumps_payload,
)

logger = logging.getLogger(__name__)

SUBJECT_DIR_MAP = {
    "语文": "chinese",
    "数学": "math",
    "英语": "english",
    "物理": "physics",
    "化学": "chemistry",
    "生物": "biology",
    "历史": "history",
    "地理": "geography",
    "道法": "politics",
    "道德与法治": "politics",
    "政治": "politics",
}

DEFAULT_KNOWLEDGE_MAPPING = {
    "status": "abstain",
    "subject": "未知",
    "source": "llm_constrained_selection",
    "confidence": "low",
    "primary_kp_ids": [],
    "testing_point_ids": [],
    "candidate_kp_ids": [],
    "primary_points": [],
    "testing_points": [],
    "candidate_points": [],
    "core_concepts": [],
    "methods": [],
    "candidate_terms": [],
    "evidence": [],
    "reasoning_summary": "",
}

EMPTY_KNOWLEDGE_ANALYSIS = {
    "weak_points": [],
    "weak_knowledge_stats": [],
    "weak_knowledge_graph": {"nodes": [], "edges": []},
    "mapping_coverage": {
        "mapped_questions": 0,
        "high_confidence_questions": 0,
        "total_questions": 0,
    },
}

_client: Optional[OpenAI] = None
_graph_cache: dict[str, dict] = {}
_graph_lock = Lock()


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            timeout=config.LLM_TIMEOUT,
        )
    return _client


def map_question_knowledge(
    question_context: dict,
    model_solution: Optional[dict] = None,
    grading: Optional[dict] = None,
    question_id: str = "",
) -> dict:
    subject = _normalize_subject(question_context.get("subject") or (model_solution or {}).get("subject"))
    mapping = deepcopy(DEFAULT_KNOWLEDGE_MAPPING)
    mapping["subject"] = subject or "未知"
    if not subject:
        mapping["reasoning_summary"] = "未能识别学科，无法加载对应知识图谱。"
        return mapping

    subject_corrected_from = question_context.get("subject_corrected_from", "")
    model_subject = _normalize_subject((model_solution or {}).get("subject"))
    subject_conflict = bool(subject_corrected_from) or (
        model_subject and model_subject != subject
    )
    if subject_conflict:
        conflict_detail = subject_corrected_from or model_subject
        logger.info(
            "%s 学科冲突保护: context=%s, model=%s, corrected_from=%s",
            question_id, subject, model_subject, subject_corrected_from,
        )
        mapping["subject_conflict"] = True
        mapping["subject_conflict_detail"] = f"模型推断={conflict_detail}, 使用={subject}"

    graph = _load_subject_graph(subject)
    if not graph:
        mapping["reasoning_summary"] = f"学科 {subject} 暂无可用知识图谱。"
        return mapping

    semantic = _extract_semantics(subject, question_context, model_solution or {}, question_id)
    candidates = _recall_kp_candidates(graph, question_context, model_solution or {}, semantic)
    mapping.update({
        "core_concepts": semantic.get("core_concepts", []),
        "methods": semantic.get("methods", []),
        "candidate_terms": semantic.get("candidate_terms", []),
        "evidence": semantic.get("evidence", []),
        "candidate_kp_ids": [item["id"] for item in candidates],
        "candidate_points": [_serialize_node(item) for item in candidates[:8]],
    })

    if not candidates:
        mapping["reasoning_summary"] = "未召回到可信的知识点候选。"
        return mapping

    selection = _select_candidates(
        subject=subject,
        question_context=question_context,
        model_solution=model_solution or {},
        grading=grading or {},
        semantic=semantic,
        graph=graph,
        candidates=candidates,
        question_id=question_id,
    )
    finalized = _finalize_mapping(graph, mapping, candidates, selection)
    if finalized["status"] == "abstain":
        fallback = _fallback_from_candidates(graph, candidates)
        if fallback:
            finalized = _finalize_mapping(graph, mapping, candidates, fallback)
    if subject_conflict and finalized.get("confidence") == "high":
        finalized["confidence"] = "medium"
        finalized["reasoning_summary"] = (
            (finalized.get("reasoning_summary") or "")
            + f" [学科冲突降权: 模型推断={conflict_detail}, 实际使用={subject}]"
        ).strip()
    return finalized


def analyze_weak_knowledge(results: list[dict]) -> dict:
    if not results:
        return deepcopy(EMPTY_KNOWLEDGE_ANALYSIS)

    stats_by_key: dict[tuple[str, str], dict] = {}
    mapped_questions = 0
    high_confidence_questions = 0

    for question in results:
        mapping = question.get("knowledge_mapping") or {}
        if mapping.get("status") == "mapped":
            mapped_questions += 1
        if mapping.get("status") != "mapped" or mapping.get("confidence") != "high":
            continue

        subject = _normalize_subject(mapping.get("subject") or question.get("subject"))
        primary_points = mapping.get("primary_points") or []
        if not subject or not primary_points:
            continue

        high_confidence_questions += 1
        grading = question.get("grading", {}) or {}
        max_score = float(grading.get("max_score", 1.0) or 1.0)
        earned_score = float(grading.get("score", 0.0) or 0.0)
        lost_score = max(max_score - earned_score, 0.0)
        result = grading.get("result", "错误")
        related_testing = mapping.get("testing_points") or []
        weight = 1.0 / max(len(primary_points), 1)

        for point in primary_points:
            kp_id = str(point.get("id", "")).strip()
            if not kp_id:
                continue
            key = (subject, kp_id)
            if key not in stats_by_key:
                stats_by_key[key] = {
                    "subject": subject,
                    "kp_id": kp_id,
                    "name": point.get("name", ""),
                    "path_title": point.get("path_title", ""),
                    "chapter_titles": set(point.get("chapter_titles", [])),
                    "question_count": 0,
                    "wrong_questions": 0,
                    "partial_questions": 0,
                    "total_score": 0.0,
                    "earned_score": 0.0,
                    "lost_score": 0.0,
                    "related_question_ids": set(),
                    "testing_points": {},
                }
            stat = stats_by_key[key]
            stat["question_count"] += 1
            stat["total_score"] += max_score * weight
            stat["earned_score"] += earned_score * weight
            stat["lost_score"] += lost_score * weight
            stat["related_question_ids"].add(question.get("question_id", ""))
            if result == "错误":
                stat["wrong_questions"] += 1
            elif result == "部分正确":
                stat["partial_questions"] += 1

            for testing_point in related_testing:
                testing_id = str(testing_point.get("id", "")).strip()
                if not testing_id:
                    continue
                entry = stat["testing_points"].setdefault(
                    testing_id,
                    {
                        "id": testing_id,
                        "name": testing_point.get("name", ""),
                        "path_title": testing_point.get("path_title", ""),
                        "hit_count": 0,
                    },
                )
                entry["hit_count"] += 1

    stats = []
    for (_, _), raw in stats_by_key.items():
        total_score = raw["total_score"] or 1.0
        accuracy = round(raw["earned_score"] / total_score * 100)
        lost_rate = round(raw["lost_score"] / total_score, 4)
        testing_points = sorted(
            raw["testing_points"].values(),
            key=lambda item: (-item["hit_count"], item["name"]),
        )
        stats.append({
            "subject": raw["subject"],
            "kp_id": raw["kp_id"],
            "name": raw["name"],
            "path_title": raw["path_title"],
            "chapter_titles": sorted(item for item in raw["chapter_titles"] if item),
            "question_count": raw["question_count"],
            "wrong_questions": raw["wrong_questions"],
            "partial_questions": raw["partial_questions"],
            "accuracy": f"{accuracy}%",
            "earned_score": round(raw["earned_score"], 2),
            "total_score": round(raw["total_score"], 2),
            "lost_score": round(raw["lost_score"], 2),
            "lost_rate": lost_rate,
            "related_question_ids": sorted(item for item in raw["related_question_ids"] if item),
            "testing_points": testing_points[:4],
        })

    weak_stats = [
        item for item in sorted(
            stats,
            key=lambda entry: (
                -entry["lost_rate"],
                -entry["wrong_questions"],
                -entry["question_count"],
                entry["name"],
            ),
        )
        if item["lost_score"] > 0
    ]
    weak_stats = weak_stats[:6]

    return {
        "weak_points": [item["name"] for item in weak_stats[:3]],
        "weak_knowledge_stats": weak_stats,
        "weak_knowledge_graph": _build_weak_graph(weak_stats),
        "mapping_coverage": {
            "mapped_questions": mapped_questions,
            "high_confidence_questions": high_confidence_questions,
            "total_questions": len(results),
        },
    }


def _finalize_mapping(graph: dict, base_mapping: dict, candidates: list[dict], selection: dict) -> dict:
    mapping = deepcopy(base_mapping)
    candidate_ids = {item["id"] for item in candidates}
    allowed_testing_ids = {
        item["id"]
        for candidate in candidates
        for item in graph["testing_by_parent"].get(candidate["id"], [])
    }

    abstain = bool(selection.get("abstain"))
    primary_kp_ids = [
        str(item).strip()
        for item in selection.get("primary_kp_ids", [])
        if str(item).strip() in candidate_ids
    ][:2]
    testing_point_ids = [
        str(item).strip()
        for item in selection.get("testing_point_ids", [])
        if str(item).strip() in allowed_testing_ids
    ][:3]
    confidence = str(selection.get("confidence", "low") or "low").strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"

    if abstain or not primary_kp_ids:
        mapping["status"] = "abstain"
        mapping["confidence"] = confidence
        mapping["reasoning_summary"] = str(
            selection.get("reasoning_summary") or mapping.get("reasoning_summary") or "证据不足，暂不做知识点归属。"
        ).strip()
        return mapping

    mapping.update({
        "status": "mapped",
        "confidence": confidence,
        "primary_kp_ids": primary_kp_ids,
        "testing_point_ids": testing_point_ids,
        "primary_points": [_serialize_node(graph["nodes_by_id"][item]) for item in primary_kp_ids if item in graph["nodes_by_id"]],
        "testing_points": [_serialize_node(graph["nodes_by_id"][item]) for item in testing_point_ids if item in graph["nodes_by_id"]],
        "evidence": _normalize_string_list(selection.get("evidence"), limit=4) or mapping.get("evidence", []),
        "reasoning_summary": str(selection.get("reasoning_summary", "") or "").strip(),
    })
    return mapping


def _fallback_from_candidates(graph: dict, candidates: list[dict]) -> dict:
    if not candidates:
        return {}
    top = candidates[0]
    if top.get("recall_score", 0.0) < 10.0:
        return {}
    testing_candidates = graph["testing_by_parent"].get(top["id"], [])
    return {
        "abstain": False,
        "primary_kp_ids": [top["id"]],
        "testing_point_ids": [item["id"] for item in testing_candidates[:1]],
        "confidence": "medium",
        "evidence": [f"候选召回命中：{top['name']}"],
        "reasoning_summary": "LLM 未返回稳定映射结果，使用高匹配候选作为兜底。",
    }


def _extract_semantics(subject: str, question_context: dict, model_solution: dict, question_id: str) -> dict:
    payload = {
        "subject": subject,
        "question_type": question_context.get("question_type") or model_solution.get("question_type", ""),
        "question_text": question_context.get("question_text", ""),
        "question_markdown": question_context.get("question_markdown", ""),
        "options": question_context.get("options", []),
        "student_answer": question_context.get("student_answer", ""),
        "model_explanation": model_solution.get("explanation", ""),
        "existing_knowledge_points": model_solution.get("knowledge_points", []),
    }
    prompt = KNOWLEDGE_EXTRACT_USER_PROMPT.format(payload=dumps_payload(payload))
    data = _request_json(
        messages=[
            {"role": "system", "content": KNOWLEDGE_EXTRACT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=config.OPENAI_MODEL_TEXT,
        max_tokens=700,
        action_name="知识点语义抽取",
        question_id=question_id,
    )
    if not data:
        return _fallback_semantic(payload, model_solution)
    return {
        "core_concepts": _normalize_string_list(data.get("core_concepts"), limit=3),
        "methods": _normalize_string_list(data.get("methods"), limit=3),
        "candidate_terms": _normalize_string_list(data.get("candidate_terms"), limit=8),
        "evidence": _normalize_string_list(data.get("evidence"), limit=4),
    }


def _fallback_semantic(payload: dict, model_solution: dict) -> dict:
    seed_terms = []
    seed_terms.extend(_normalize_string_list((model_solution or {}).get("knowledge_points"), limit=6))
    seed_terms.extend(_extract_terms_from_text(payload.get("question_text", ""), limit=4))
    seed_terms.extend(_extract_terms_from_text(payload.get("question_markdown", ""), limit=4))
    return {
        "core_concepts": seed_terms[:2],
        "methods": [],
        "candidate_terms": seed_terms[:8],
        "evidence": _normalize_string_list(payload.get("existing_knowledge_points"), limit=2),
    }


def _select_candidates(
    subject: str,
    question_context: dict,
    model_solution: dict,
    grading: dict,
    semantic: dict,
    graph: dict,
    candidates: list[dict],
    question_id: str,
) -> dict:
    candidate_payload = []
    for candidate in candidates[:8]:
        testing_candidates = graph["testing_by_parent"].get(candidate["id"], [])[:5]
        candidate_payload.append({
            "id": candidate["id"],
            "name": candidate["name"],
            "path_title": candidate["path_title"],
            "chapter_titles": candidate.get("chapter_titles", []),
            "testing_points": [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "path_title": item["path_title"],
                }
                for item in testing_candidates
            ],
        })

    payload = {
        "subject": subject,
        "question_type": question_context.get("question_type") or model_solution.get("question_type", ""),
        "question_text": question_context.get("question_text", ""),
        "question_markdown": question_context.get("question_markdown", ""),
        "options": question_context.get("options", []),
        "model_explanation": model_solution.get("explanation", ""),
        "grading_result": grading.get("result", ""),
        "semantic_features": semantic,
        "candidate_nodes": candidate_payload,
    }
    prompt = KNOWLEDGE_SELECT_USER_PROMPT.format(payload=dumps_payload(payload))
    data = _request_json(
        messages=[
            {"role": "system", "content": KNOWLEDGE_SELECT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=config.OPENAI_MODEL_TEXT,
        max_tokens=900,
        action_name="知识点受限映射",
        question_id=question_id,
    )
    return data or {}


def _load_subject_graph(subject: str) -> Optional[dict]:
    normalized_subject = _normalize_subject(subject)
    if not normalized_subject:
        return None
    with _graph_lock:
        if normalized_subject in _graph_cache:
            return _graph_cache[normalized_subject]

    subject_dir = SUBJECT_DIR_MAP.get(normalized_subject)
    if not subject_dir:
        return None

    output_dir = config.BASE_DIR.parent / "output" / subject_dir
    graph_path = output_dir / "knowledge_network_full.json"
    chapter_path = output_dir / "mappings" / "keypoint_to_chapter.json"
    if not graph_path.exists():
        logger.warning("知识图谱文件不存在: %s", graph_path)
        return None

    try:
        data = json.loads(graph_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("读取知识图谱失败: %s", exc)
        return None

    chapter_index = defaultdict(list)
    if chapter_path.exists():
        try:
            chapter_rows = json.loads(chapter_path.read_text(encoding="utf-8"))
            for row in chapter_rows:
                kp_id = str(row.get("kp_id", "")).strip()
                if kp_id:
                    chapter_index[kp_id].append(str(row.get("full_path_title", "") or row.get("section_title", "")).strip())
        except Exception as exc:
            logger.warning("读取知识点章节映射失败: %s", exc)

    nodes_by_id = {}
    children_by_parent = defaultdict(list)
    for raw in data.get("nodes", []):
        node_id = str(raw.get("id", "")).strip()
        if not node_id:
            continue
        node = {
            "id": node_id,
            "name": str(raw.get("name", "") or "").strip(),
            "type": str(raw.get("type", "") or "").strip(),
            "parent_id": str(raw.get("parent_id", "") or "").strip(),
            "depth": int(raw.get("depth", 0) or 0),
            "tier": str(raw.get("tier", "") or "").strip(),
            "chapter_titles": chapter_index.get(node_id, []),
        }
        nodes_by_id[node_id] = node
        if node["parent_id"]:
            children_by_parent[node["parent_id"]].append(node)

    for node in nodes_by_id.values():
        path_names = []
        current = node
        guard = 0
        while current and guard < 10:
            path_names.append(current["name"])
            parent_id = current.get("parent_id", "")
            current = nodes_by_id.get(parent_id)
            guard += 1
        path_names.reverse()
        node["path_names"] = path_names
        node["path_title"] = " / ".join(item for item in path_names if item)

    testing_by_parent = defaultdict(list)
    prereq_incoming = defaultdict(list)
    prereq_outgoing = defaultdict(list)
    for edge in data.get("edges", []):
        source = str(edge.get("source", "")).strip()
        target = str(edge.get("target", "")).strip()
        relation = str(edge.get("relation", "")).strip()
        if not source or not target:
            continue
        if relation == "PREREQ":
            prereq_incoming[target].append(source)
            prereq_outgoing[source].append(target)

    for parent_id, children in children_by_parent.items():
        testing_by_parent[parent_id] = [
            child for child in children if child.get("type") == "TESTING_POINT"
        ]

    graph = {
        "subject": normalized_subject,
        "nodes_by_id": nodes_by_id,
        "knowledge_points": [node for node in nodes_by_id.values() if node.get("type") == "KNOWLEDGE_POINT"],
        "testing_by_parent": testing_by_parent,
        "prereq_incoming": prereq_incoming,
        "prereq_outgoing": prereq_outgoing,
    }
    with _graph_lock:
        _graph_cache[normalized_subject] = graph
    return graph


def _recall_kp_candidates(graph: dict, question_context: dict, model_solution: dict, semantic: dict) -> list[dict]:
    base_text = " ".join(
        str(item or "")
        for item in [
            question_context.get("question_text", ""),
            " ".join(question_context.get("options", []) or []),
            model_solution.get("explanation", ""),
            " ".join(model_solution.get("knowledge_points", []) or []),
            " ".join(semantic.get("core_concepts", []) or []),
            " ".join(semantic.get("methods", []) or []),
            " ".join(semantic.get("candidate_terms", []) or []),
        ]
    )
    normalized_terms = [
        item for item in {
            _normalize_match_text(term)
            for term in (semantic.get("candidate_terms", []) or []) + (model_solution.get("knowledge_points", []) or [])
        }
        if item
    ]
    normalized_text = _normalize_match_text(base_text)

    scored = []
    for node in graph["knowledge_points"]:
        node_name = _normalize_match_text(node["name"])
        path_title = _normalize_match_text(node.get("path_title", ""))
        chapter_titles = " ".join(node.get("chapter_titles", []))
        normalized_chapters = _normalize_match_text(chapter_titles)
        score = 0.0

        if node_name and node_name in normalized_text:
            score += 8.0
        if path_title and path_title in normalized_text:
            score += 4.0
        if normalized_chapters and normalized_chapters in normalized_text:
            score += 3.0

        for term in normalized_terms:
            if term == node_name:
                score += 12.0
            elif term and (term in node_name or node_name in term):
                score += 7.0
            elif term and (term in path_title or path_title in term):
                score += 4.0
            score += _char_overlap_score(term, node_name) * 4.0
            score += _char_overlap_score(term, path_title) * 2.0
            score += _char_overlap_score(term, normalized_chapters) * 1.5

        if score <= 0:
            continue
        candidate = dict(node)
        candidate["recall_score"] = round(score, 4)
        scored.append(candidate)

    scored.sort(key=lambda item: (-item["recall_score"], item["depth"], item["name"]))
    return scored[:12]


def _build_weak_graph(weak_stats: list[dict]) -> dict:
    nodes = []
    edges = []
    added_nodes = set()
    added_edges = set()

    def add_node(subject: str, raw_id: str, role: str, graph: dict):
        node = graph["nodes_by_id"].get(raw_id)
        if not node:
            return
        uid = f"{subject}:{raw_id}"
        if uid in added_nodes:
            return
        nodes.append({
            "id": uid,
            "raw_id": raw_id,
            "subject": subject,
            "label": node["name"],
            "path_title": node.get("path_title", ""),
            "type": node.get("type", ""),
            "role": role,
        })
        added_nodes.add(uid)

    def add_edge(subject: str, source: str, target: str, relation: str):
        uid = (f"{subject}:{source}", f"{subject}:{target}", relation)
        if uid in added_edges:
            return
        edges.append({
            "source": uid[0],
            "target": uid[1],
            "relation": relation,
        })
        added_edges.add(uid)

    for stat in weak_stats[:3]:
        subject = _normalize_subject(stat.get("subject"))
        graph = _load_subject_graph(subject)
        if not graph:
            continue

        kp_id = stat.get("kp_id", "")
        add_node(subject, kp_id, "weak", graph)

        for prereq_id in graph["prereq_incoming"].get(kp_id, [])[:2]:
            add_node(subject, prereq_id, "prereq", graph)
            add_edge(subject, prereq_id, kp_id, "PREREQ")

        for testing_point in stat.get("testing_points", [])[:2]:
            testing_id = str(testing_point.get("id", "")).strip()
            if not testing_id:
                continue
            add_node(subject, testing_id, "testing", graph)
            add_edge(subject, kp_id, testing_id, "CONTAINS")

    return {"nodes": nodes, "edges": edges}


def _serialize_node(node: dict) -> dict:
    return {
        "id": node.get("id", ""),
        "name": node.get("name", ""),
        "type": node.get("type", ""),
        "path_title": node.get("path_title", ""),
        "chapter_titles": node.get("chapter_titles", []),
        "recall_score": node.get("recall_score"),
    }


def _normalize_subject(subject: Any) -> str:
    text = str(subject or "").strip()
    if not text:
        return ""
    if text in SUBJECT_DIR_MAP:
        return "道法" if text in {"道德与法治", "政治"} else text
    aliases = {
        "思想品德": "道法",
    }
    return aliases.get(text, "")


def _normalize_string_list(value: Any, limit: int = 10) -> list[str]:
    if isinstance(value, list):
        items = value
    elif value is None:
        items = []
    else:
        items = [value]
    normalized = []
    for item in items:
        text = str(item or "").strip()
        if text and text not in normalized:
            normalized.append(text)
        if len(normalized) >= limit:
            break
    return normalized


def _extract_terms_from_text(text: str, limit: int = 4) -> list[str]:
    cleaned = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", " ", str(text or ""))
    terms = []
    for chunk in cleaned.split():
        if len(chunk) < 2:
            continue
        if chunk not in terms:
            terms.append(chunk)
        if len(terms) >= limit:
            break
    return terms


def _normalize_match_text(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text or "")).lower()


def _char_overlap_score(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    left_set = set(left)
    right_set = set(right)
    union_size = len(left_set | right_set)
    if union_size == 0:
        return 0.0
    return len(left_set & right_set) / union_size


def _request_json(
    messages: list[dict],
    model: str,
    max_tokens: int,
    action_name: str,
    question_id: str,
) -> dict:
    client = get_client()
    last_error = ""
    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw = _stringify_message_content(response.choices[0].message.content)
            data = _parse_json(raw)
            if data:
                logger.info("%s %s成功（第%s次）", question_id, action_name, attempt)
                return data
            last_error = "返回内容不是有效 JSON"
        except Exception as exc:
            last_error = str(exc)
            logger.warning("%s %s第%s次失败: %s", question_id, action_name, attempt, exc)
        if attempt < config.LLM_MAX_RETRIES:
            time.sleep(min(1.2 * attempt, 4))
    logger.error("%s %s全部失败，最后原因: %s", question_id, action_name, last_error)
    return {}


def _stringify_message_content(content: Any) -> str:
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
