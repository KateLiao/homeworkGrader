"""
主处理 Pipeline
支持多图合并任务、并发单题处理与渐进式结果落盘。
"""
import base64
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

import config
from modules.answer_provider import resolve_reference_answer
from modules.figure_resolver import resolve_missing_figure
from modules.grading_engine import (
    analyze_mistake,
    generate_improvement,
    grade_with_reference,
    solve_question,
    to_markdown,
)
from modules.image_processor import (
    crop_questions,
    detect_questions,
    image_to_base64,
    stitch_question_with_figure,
)
from modules.knowledge_mapper import map_question_knowledge
from modules.ocr_engine import extract_text
from modules.question_merger import merge_cross_page_questions
from modules.report_engine import generate_report
from modules.task_events import publish

logger = logging.getLogger(__name__)
_FIGURE_DEBUG_LOCK = Lock()
_UNANSWERED_HINT_RE = re.compile(
    r"(未作答|未能识别|空白|空题|不会|不会做|没写|未填写|无作答|未回答|没有作答)"
)


def _task_path(task_id: str) -> Path:
    return config.TASKS_DIR / f"{task_id}.json"


def _save_task(task_data: dict) -> None:
    task_data["updated_at"] = datetime.now().isoformat()
    path = _task_path(task_data["task_id"])
    path.write_text(json.dumps(task_data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_task(task_id: str) -> Optional[dict]:
    path = _task_path(task_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_tasks() -> list:
    tasks = []
    for f in config.TASKS_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            tasks.append({
                "task_id": data["task_id"],
                "status": data["status"],
                "created_at": data["created_at"],
                "question_count": len(data.get("questions", [])),
                "source_image_count": data.get("source_image_count", 0),
            })
        except Exception:
            pass
    tasks.sort(key=lambda x: x["created_at"], reverse=True)
    return tasks


def create_task(task_id: str) -> dict:
    task = {
        "task_id": task_id,
        "status": "processing",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "progress_msg": "任务已创建",
        "split_done": False,
        "report_done": False,
        "questions": [],
        "report": {},
        "source_images": [],
        "source_image_count": 0,
    }
    _save_task(task)
    publish(task_id, "task_created", {"task_id": task_id, "status": "processing"})
    return task


def summarize_question(question: dict, include_image: bool = False) -> dict:
    data = {
        "question_id": question.get("question_id", ""),
        "source_index": question.get("source_index", 0),
        "source_indexes": question.get("source_indexes", []),
        "bbox": question.get("bbox", []),
        "bbox_parts": question.get("bbox_parts", []),
        "anchor_text": question.get("anchor_text", ""),
        "question_no": question.get("question_no"),
        "anchor_type": question.get("anchor_type", ""),
        "candidate_order": question.get("candidate_order"),
        "reading_index": question.get("reading_index"),
        "status": question.get("status", "pending"),
        "question_text": question.get("question_text", ""),
        "subject": question.get("subject", ""),
        "question_type": question.get("question_type", ""),
        "options": question.get("options", []),
        "student_answer": question.get("student_answer", ""),
        "figure_count": question.get("figure_count", 0),
        "markdown": question.get("markdown", ""),
        "reference_answer": question.get("reference_answer", {}),
        "model_solution": question.get("model_solution", {}),
        "grading": question.get("grading", {}),
        "post_analysis": question.get("post_analysis", {}),
        "knowledge_mapping": question.get("knowledge_mapping", {}),
        "is_cross_page": question.get("is_cross_page", False),
        "merged_from_question_ids": question.get("merged_from_question_ids", []),
        "merge_reason": question.get("merge_reason", ""),
        "merge_confidence": question.get("merge_confidence", 0.0),
        "stream_updated_at": question.get("stream_updated_at", ""),
        "layout_blocks": question.get("layout_blocks", []),
        "layout_blocks_parts": question.get("layout_blocks_parts", []),
        "image_part_count": int(question.get("image_part_count", 0) or 0),
        "assembled_markdown": question.get("assembled_markdown", ""),
        "layout_debug_dir": question.get("layout_debug_dir", ""),
        "page_candidate_id": question.get("page_candidate_id", ""),
        "question_markdown": question.get("question_markdown", ""),
        "figure_refs": question.get("figure_refs", []),
        "page_markdown_source": question.get("page_markdown_source", ""),
        "splitter_source": question.get("splitter_source", ""),
        "split_confidence": question.get("split_confidence", 0.0),
        "split_warnings": question.get("split_warnings", []),
        "resolved_figure_candidate_id": question.get("resolved_figure_candidate_id", ""),
        "resolved_figure_confidence": question.get("resolved_figure_confidence", 0.0),
        "resolved_figure_reason": question.get("resolved_figure_reason", ""),
        "resolved_figure_bbox": question.get("resolved_figure_bbox", []),
        "resolved_figure_page_index": question.get("resolved_figure_page_index"),
        "figure_resolution": question.get("figure_resolution", {}),
    }
    if include_image:
        data["image_base64"] = question.get("image_base64", "")
        data["bbox_image_base64"] = question.get("bbox_image_base64", "")
    return _sanitize_question_for_student(data)


def _is_unanswered(student_answer: str) -> bool:
    text = str(student_answer or "").strip()
    if not text:
        return True
    normalized = text.replace("（", "(").replace("）", ")").strip().lower()
    if normalized in {"-", "--", "无", "n/a", "na", "none"}:
        return True
    if _UNANSWERED_HINT_RE.search(text):
        compact = re.sub(r"[（(].*?[）)]", "", text).strip()
        return len(compact) <= 16
    return False


def _sanitize_question_for_student(question: dict) -> dict:
    sanitized = deepcopy(question)
    unanswered = bool(sanitized.get("is_unanswered", False))
    if not unanswered:
        unanswered = _is_unanswered(sanitized.get("student_answer", ""))
        sanitized["is_unanswered"] = unanswered
    sanitized["allow_reference_display"] = not unanswered
    if not unanswered:
        return sanitized

    hidden_text = "（学生未作答，已隐藏）"
    grading = sanitized.get("grading", {}) or {}
    if isinstance(grading, dict):
        grading["correct_answer"] = hidden_text
        grading["explanation"] = hidden_text
        sanitized["grading"] = grading

    reference_answer = sanitized.get("reference_answer", {}) or {}
    if isinstance(reference_answer, dict):
        reference_answer["value"] = hidden_text
        reference_answer["explanation"] = hidden_text
        reference_answer["selected_option"] = ""
        reference_answer["final_answer_text"] = ""
        sanitized["reference_answer"] = reference_answer

    model_solution = sanitized.get("model_solution", {}) or {}
    if isinstance(model_solution, dict):
        model_solution["answer"] = hidden_text
        model_solution["selected_option"] = ""
        model_solution["final_answer_text"] = ""
        model_solution["explanation"] = hidden_text
        sanitized["model_solution"] = model_solution

    post_analysis = sanitized.get("post_analysis", {}) or {}
    if isinstance(post_analysis, dict):
        post_analysis["type"] = "none"
        post_analysis["content"] = ""
        sanitized["post_analysis"] = post_analysis

    return sanitized


def build_task_response(task: dict, include_images: bool = False) -> dict:
    return {
        "task_id": task.get("task_id"),
        "status": task.get("status"),
        "created_at": task.get("created_at"),
        "progress": task.get("progress_msg", ""),
        "split_done": task.get("split_done", False),
        "report_done": task.get("report_done", False),
        "question_count": len(task.get("questions", [])),
        "source_image_count": task.get("source_image_count", 0),
        "source_images": task.get("source_images", []),
        "questions": [summarize_question(q, include_image=include_images) for q in task.get("questions", [])],
        "report": task.get("report", {}),
        "original_image_base64": task.get("original_image_base64", ""),
    }


def _copy_page_visual_candidates(raw_candidates: list[dict], source_index: int) -> list[dict]:
    candidates: list[dict] = []
    for candidate in raw_candidates or []:
        if not isinstance(candidate, dict):
            continue
        copied = dict(candidate)
        copied["page_index"] = source_index
        copied["source_index"] = source_index
        candidates.append(copied)
    return candidates


def _attach_visual_candidates_to_questions(questions: list[dict], source_images: list[dict]) -> list[dict]:
    source_map = {
        int(item.get("source_index", 0) or 0): item
        for item in source_images
        if isinstance(item, dict)
    }
    enriched: list[dict] = []
    for question in questions:
        current = deepcopy(question)
        source_indexes = [
            int(value) for value in (current.get("source_indexes", []) or [current.get("source_index", 0)])
        ]
        candidate_pool: list[dict] = []
        seen: set[tuple[int, str]] = set()
        for page_index, source_image in source_map.items():
            if not any(abs(page_index - idx) <= 1 for idx in source_indexes):
                continue
            for candidate in source_image.get("visual_candidates", []) or []:
                if not isinstance(candidate, dict):
                    continue
                dedupe_key = (
                    int(candidate.get("page_index", page_index) or page_index),
                    str(candidate.get("candidate_id", "") or ""),
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                candidate_pool.append(dict(candidate))
        current["visual_candidates"] = candidate_pool
        current["visual_candidate_count"] = len(candidate_pool)
        enriched.append(current)
    return enriched


def _write_base64_image(path: Path, image_base64: str) -> None:
    if not image_base64:
        return
    path.write_bytes(base64.b64decode(image_base64))


def _write_question_figure_resolution_debug(question: dict, payload: dict, enhanced_image_base64: str = "") -> None:
    debug_dir = str(question.get("layout_debug_dir", "") or "").strip()
    if not debug_dir:
        return
    path = Path(debug_dir) / "question_figure_resolution.json"
    with _FIGURE_DEBUG_LOCK:
        existing: dict = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        existing[str(question.get("question_id", "") or "")] = payload
        path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        if enhanced_image_base64:
            image_path = Path(debug_dir) / f"{question.get('question_id', 'question')}_enhanced.jpg"
            _write_base64_image(image_path, enhanced_image_base64)


def _enforce_dominant_subject(questions: list[dict]) -> None:
    """推断试卷主学科并修正冲突题目的 subject 和 knowledge_mapping。

    规则：统计所有非"未知"的 subject，若某学科占比 ≥50% 且至少 2 题，
    则将其余学科偏离的题目修正为主学科并重新映射知识点。
    """
    from collections import Counter
    subject_counts: Counter = Counter()
    for q in questions:
        subj = str(q.get("subject", "") or "").strip()
        if subj and subj != "未知":
            subject_counts[subj] += 1
    if not subject_counts:
        return
    dominant_subject, dominant_count = subject_counts.most_common(1)[0]
    total_valid = sum(subject_counts.values())
    if dominant_count < 2 or dominant_count / total_valid < 0.5:
        return
    for q in questions:
        old_subject = str(q.get("subject", "") or "").strip()
        if old_subject and old_subject != "未知" and old_subject != dominant_subject:
            logger.info(
                "主学科约束: %s subject '%s' -> '%s'",
                q.get("question_id", ""), old_subject, dominant_subject,
            )
            q["subject"] = dominant_subject
            q["subject_corrected_from"] = old_subject
            ctx = {
                "subject": dominant_subject,
                "question_text": q.get("question_text", ""),
                "question_type": q.get("question_type", ""),
                "options": q.get("options", []),
                "student_answer": q.get("student_answer", ""),
            }
            q["knowledge_mapping"] = map_question_knowledge(
                question_context=ctx,
                model_solution=q.get("model_solution"),
                grading=q.get("grading"),
                question_id=q.get("question_id", ""),
            )


def run_pipeline(
    task_id: str,
    image_payloads,
    on_progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    支持多图输入的完整处理 Pipeline。
    """
    def progress(msg: str):
        logger.info(f"[{task_id}] {msg}")
        if on_progress:
            on_progress(msg)

    def save_task_and_publish(event: Optional[str] = None, data: Optional[dict] = None):
        with save_lock:
            _save_task(task)
        if event:
            publish(task_id, event, data or {"task_id": task_id})

    task = load_task(task_id) or create_task(task_id)
    save_lock = Lock()

    if isinstance(image_payloads, (bytes, bytearray)):
        image_payloads = [{"bytes": bytes(image_payloads), "file_name": "uploaded-1"}]

    normalized_images = []
    for idx, payload in enumerate(image_payloads, 1):
        if isinstance(payload, dict):
            image_bytes = payload.get("bytes", b"")
            file_name = payload.get("file_name", f"uploaded-{idx}")
        else:
            image_bytes = payload
            file_name = f"uploaded-{idx}"
        normalized_images.append({
            "bytes": image_bytes,
            "file_name": file_name,
            "source_index": idx - 1,
        })

    try:
        progress("正在切分题目...")
        task["progress_msg"] = "正在切分题目..."
        source_images = []
        prepared_questions = []

        for image_idx, image_payload in enumerate(normalized_images, 1):
            image_bytes = image_payload["bytes"]
            source_index = image_payload["source_index"]
            progress(f"正在切分第 {image_idx}/{len(normalized_images)} 张图片...")
            img, detected = detect_questions(image_bytes)
            source_b64 = image_to_base64(image_bytes)
            page_h, page_w = img.shape[:2]
            page_meta = detected[0] if detected else {}
            page_visual_candidates = _copy_page_visual_candidates(
                page_meta.get("page_visual_candidates", []) or [],
                source_index,
            )
            source_images.append({
                "source_index": source_index,
                "file_name": image_payload["file_name"],
                "image_base64": source_b64,
                "page_width": page_w,
                "page_height": page_h,
                "layout_debug_dir": page_meta.get("layout_debug_dir", ""),
                "visual_candidates": page_visual_candidates,
                "visual_candidate_count": len(page_visual_candidates),
            })
            questions_with_images = crop_questions(img, detected)
            for local_idx, question in enumerate(questions_with_images, 1):
                page_candidate_id = str(question.get("question_id", "") or f"q{local_idx}")
                question_id = f"p{source_index + 1}_{page_candidate_id}"
                prepared_questions.append({
                    "question_id": question_id,
                    "page_candidate_id": page_candidate_id,
                    "source_index": source_index,
                    "source_indexes": [source_index],
                    "bbox": question.get("bbox", []),
                    "bbox_parts": [question.get("bbox", [])],
                    "status": "pending",
                    "anchor_text": question.get("anchor_text", ""),
                    "question_no": question.get("question_no"),
                    "anchor_type": question.get("anchor_type", ""),
                    "candidate_order": question.get("candidate_order", local_idx - 1),
                    "reading_index": question.get("reading_index"),
                    "question_text": question.get("question_text", ""),
                    "subject": question.get("subject", ""),
                    "question_type": question.get("question_type", ""),
                    "options": question.get("options", []),
                    "student_answer": question.get("student_answer", ""),
                    "figure_count": question.get("figure_count", 0),
                    "image_base64": question.get("image_base64", ""),
                    "bbox_image_base64": question.get("bbox_image_base64", ""),
                    "markdown": "",
                    "question_markdown": "",
                    "assembled_markdown": question.get("assembled_markdown", ""),
                    "layout_debug_dir": question.get("layout_debug_dir", ""),
                    "figure_refs": [],
                    "page_markdown_source": "",
                    "splitter_source": "",
                    "split_confidence": 0.0,
                    "split_warnings": [],
                    "reference_answer": {},
                    "model_solution": {},
                    "grading": {},
                    "post_analysis": {},
                    "knowledge_mapping": {},
                    "layout_blocks": [
                        {**block, "source_index": source_index}
                        for block in (question.get("layout_blocks", []) or [])
                        if isinstance(block, dict)
                    ],
                    "layout_blocks_parts": [[
                        {**block, "source_index": source_index}
                        for block in (question.get("layout_blocks", []) or [])
                        if isinstance(block, dict)
                    ]],
                    "image_part_count": len(question.get("image_parts", []) or []),
                    "is_cross_page": False,
                    "merged_from_question_ids": [],
                    "merge_reason": "",
                    "merge_confidence": 0.0,
                    "stream_updated_at": datetime.now().isoformat(),
                })

        prepared_questions = merge_cross_page_questions(prepared_questions, source_images)
        prepared_questions = _attach_visual_candidates_to_questions(prepared_questions, source_images)
        task["source_images"] = source_images
        task["source_image_count"] = len(source_images)
        task["original_image_base64"] = source_images[0]["image_base64"] if len(source_images) == 1 else ""
        task["questions"] = prepared_questions
        task["split_done"] = True
        task["progress_msg"] = f"切分完成，共 {len(prepared_questions)} 道题，正在开始批改..."
        save_task_and_publish(
            "split_done",
            {
                "task_id": task_id,
                "status": task["status"],
                "split_done": True,
                "source_image_count": task["source_image_count"],
                "questions": [summarize_question(q, include_image=True) for q in prepared_questions],
            },
        )

        if not prepared_questions:
            task["report"] = generate_report([])
            task["status"] = "done"
            task["report_done"] = True
            task["progress_msg"] = "未检测到题目"
            save_task_and_publish("report_done", build_task_response(task, include_images=True))
            return task

        progress("正在并发批改单题...")
        task["progress_msg"] = "正在并发批改单题..."
        save_task_and_publish()

        with ThreadPoolExecutor(max_workers=max(1, config.QUESTION_CONCURRENCY)) as executor:
            futures = {
                executor.submit(_process_question, deepcopy(question)): idx
                for idx, question in enumerate(prepared_questions)
            }
            completed = 0
            for future in as_completed(futures):
                idx = futures[future]
                question_result = future.result()
                completed += 1
                task["questions"][idx] = question_result
                task["progress_msg"] = f"已完成 {completed}/{len(prepared_questions)} 道题"
                save_task_and_publish(
                    "question_done",
                    {
                        "task_id": task_id,
                        "completed_questions": completed,
                        "total_questions": len(prepared_questions),
                        "question": summarize_question(question_result, include_image=True),
                    },
                )

        gradable_questions = [q for q in task["questions"] if q.get("status") != "not_a_question"]
        non_question_count = len(task["questions"]) - len(gradable_questions)
        if non_question_count > 0:
            logger.info("[Pipeline] 过滤了 %d 个非题目内容", non_question_count)
        _enforce_dominant_subject(gradable_questions)

        progress("正在生成整体分析报告...")
        task["progress_msg"] = "正在生成整体分析报告..."
        save_task_and_publish()
        task["report"] = generate_report(gradable_questions)
        task["report_done"] = True
        task["status"] = "done"
        task["progress_msg"] = "处理完成"
        save_task_and_publish("report_done", build_task_response(task, include_images=True))
        progress("Pipeline 完成！")
        return task

    except Exception as e:
        logger.exception(f"[{task_id}] Pipeline 异常: {e}")
        task["status"] = "failed"
        task["progress_msg"] = f"处理失败: {str(e)}"
        save_task_and_publish(
            "task_failed",
            {
                "task_id": task_id,
                "status": "failed",
                "message": task["progress_msg"],
            },
        )
        raise


def _process_question(question: dict) -> dict:
    question_result = deepcopy(question)
    qid = question_result["question_id"]
    preferred_image_base64 = str(
        question_result.get("image_base64")
        or question_result.get("bbox_image_base64")
        or ""
    )
    splitter_source = str(question_result.get("splitter_source", "") or "")
    # 题干与作答以「合成题图」视觉提取为准，不再使用整页 markdown 映射结果（避免文不对图）
    question_markdown = ""

    is_question = True
    if question_result.get("question_text") and not question_result.get("is_cross_page"):
        question_text = question_result.get("question_text", "")
        student_answer = question_result.get("student_answer", "")
        options = question_result.get("options", [])
        figure_count = question_result.get("figure_count", 0)
        logger.info(f"{qid} 复用多模态兜底结果，跳过单题 OCR")
    else:
        ocr_result = extract_text(preferred_image_base64, qid)
        question_text = ocr_result["question_text"]
        student_answer = ocr_result["student_answer"]
        options = ocr_result.get("options", [])
        figure_count = ocr_result.get("figure_count", 0)
        is_question = ocr_result.get("is_question", True)
        logger.info(f"{qid} 使用合成题图视觉提取题干与作答")

    if not is_question:
        logger.info("%s OCR 判定为非题目内容，跳过批改流程", qid)
        question_result.update({
            "status": "not_a_question",
            "question_text": question_text,
            "student_answer": student_answer,
            "options": options,
            "figure_count": figure_count,
            "markdown": "",
            "question_markdown": "",
            "image_base64": preferred_image_base64,
            "bbox_image_base64": question_result.get("bbox_image_base64", ""),
            "stream_updated_at": datetime.now().isoformat(),
        })
        return question_result

    figure_resolution_result = resolve_missing_figure(
        question_result,
        question_text,
        preferred_image_base64,
        figure_count,
    )
    enhanced_image_base64 = ""
    selected_candidate = figure_resolution_result.get("selected_candidate") or {}
    if figure_resolution_result.get("matched") and figure_resolution_result.get("needs_stitch") and selected_candidate:
        enhanced_image_base64 = stitch_question_with_figure(
            preferred_image_base64,
            str(selected_candidate.get("image_base64", "") or ""),
        )
        if enhanced_image_base64:
            preferred_image_base64 = enhanced_image_base64
            question_result["image_base64"] = preferred_image_base64
            ocr_result = extract_text(preferred_image_base64, f"{qid}_figure")
            question_text = ocr_result["question_text"]
            student_answer = ocr_result["student_answer"]
            options = ocr_result.get("options", [])
            figure_count = ocr_result.get("figure_count", 0)
            figure_resolution_result["reocr_performed"] = True
            logger.info("%s 缺图题补配成功，已拼接示意图并重跑 OCR", qid)

    figure_resolution_summary = {
        "triggered": bool(figure_resolution_result.get("triggered", False)),
        "trigger_reasons": figure_resolution_result.get("trigger_reasons", []),
        "candidate_count": int(figure_resolution_result.get("candidate_count", 0) or 0),
        "prefiltered_candidates": figure_resolution_result.get("prefiltered_candidates", []),
        "matched": bool(figure_resolution_result.get("matched", False)),
        "candidate_id": str(figure_resolution_result.get("candidate_id", "") or ""),
        "confidence": float(figure_resolution_result.get("confidence", 0.0) or 0.0),
        "reason": str(figure_resolution_result.get("reason", "") or ""),
        "needs_stitch": bool(figure_resolution_result.get("needs_stitch", False)),
        "reocr_performed": bool(figure_resolution_result.get("reocr_performed", False)),
    }
    _write_question_figure_resolution_debug(
        question_result,
        figure_resolution_summary,
        enhanced_image_base64=enhanced_image_base64,
    )

    markdown = to_markdown(
        qid,
        question_text,
        student_answer,
        options=options,
        image_base64=preferred_image_base64,
        is_cross_page=bool(question_result.get("is_cross_page", False)),
        source_indexes=question_result.get("source_indexes", []),
    )
    question_context = {
        "question_id": qid,
        "question_text": question_text,
        "question_markdown": question_markdown,
        "options": options,
        "student_answer": student_answer,
        "figure_count": figure_count,
        "image_base64": preferred_image_base64,
        "markdown": markdown,
        "figure_refs": question_result.get("figure_refs", []),
        "subject": question_result.get("subject", ""),
        "question_type": question_result.get("question_type", ""),
        "is_cross_page": bool(question_result.get("is_cross_page", False)),
        "source_indexes": question_result.get("source_indexes", []),
        "merge_reason": question_result.get("merge_reason", ""),
        "split_warnings": question_result.get("split_warnings", []),
        "splitter_source": splitter_source,
    }
    question_result["is_unanswered"] = _is_unanswered(student_answer)

    model_solution = solve_question(question_context, qid)
    reference_answer = resolve_reference_answer(question_result)
    if not reference_answer:
        reference_answer = {
            "source": "model_pre_solve",
            "value": model_solution.get("answer", ""),
            "explanation": model_solution.get("explanation", ""),
            "selected_option": model_solution.get("selected_option", ""),
            "final_answer_text": model_solution.get("final_answer_text", ""),
        }

    question_context["subject"] = question_context["subject"] or model_solution.get("subject", "未知")
    question_context["question_type"] = (
        question_context["question_type"] or model_solution.get("question_type", "主观题")
    )

    grading = grade_with_reference(question_context, reference_answer, model_solution, qid)
    post_analysis = {"type": "none", "content": ""}
    if grading.get("has_error"):
        post_analysis = {
            "type": "mistake_analysis",
            "content": analyze_mistake(
                question_context,
                reference_answer,
                model_solution,
                grading,
                qid,
            ),
        }
        status = "analyzed"
    elif grading.get("has_partial"):
        post_analysis = {
            "type": "improvement",
            "content": generate_improvement(
                question_context,
                reference_answer,
                model_solution,
                grading,
                qid,
            ),
        }
        status = "analyzed"
    else:
        status = "graded"

    knowledge_mapping = map_question_knowledge(
        question_context=question_context,
        model_solution=model_solution,
        grading=grading,
        question_id=qid,
    )

    question_result.update({
        "status": status,
        "anchor_text": question_result.get("anchor_text", ""),
        "question_no": question_result.get("question_no"),
        "anchor_type": question_result.get("anchor_type", ""),
        "candidate_order": question_result.get("candidate_order"),
        "reading_index": question_result.get("reading_index"),
        "question_text": question_text,
        "subject": question_context["subject"],
        "question_type": question_context["question_type"],
        "options": options,
        "student_answer": student_answer,
        "figure_count": figure_count,
        "markdown": markdown,
        "question_markdown": question_markdown,
        "reference_answer": reference_answer,
        "model_solution": model_solution,
        "grading": grading,
        "post_analysis": post_analysis,
        "knowledge_mapping": knowledge_mapping,
        "bbox_image_base64": question_result.get("bbox_image_base64", ""),
        "assembled_markdown": question_result.get("assembled_markdown", ""),
        "layout_blocks": question_result.get("layout_blocks", []),
        "layout_blocks_parts": question_result.get("layout_blocks_parts", []),
        "image_part_count": int(question_result.get("image_part_count", 0) or 0),
        "page_candidate_id": question_result.get("page_candidate_id", ""),
        "figure_refs": question_result.get("figure_refs", []),
        "is_cross_page": bool(question_result.get("is_cross_page", False)),
        "source_indexes": question_result.get("source_indexes", []),
        "bbox_parts": question_result.get("bbox_parts", []),
        "merged_from_question_ids": question_result.get("merged_from_question_ids", []),
        "merge_reason": question_result.get("merge_reason", ""),
        "merge_confidence": question_result.get("merge_confidence", 0.0),
        "page_markdown_source": question_result.get("page_markdown_source", ""),
        "splitter_source": splitter_source,
        "split_confidence": question_result.get("split_confidence", 0.0),
        "split_warnings": question_result.get("split_warnings", []),
        "image_base64": preferred_image_base64,
        "stream_updated_at": datetime.now().isoformat(),
        "resolved_figure_candidate_id": str(figure_resolution_result.get("candidate_id", "") or ""),
        "resolved_figure_confidence": float(figure_resolution_result.get("confidence", 0.0) or 0.0),
        "resolved_figure_reason": str(figure_resolution_result.get("reason", "") or ""),
        "resolved_figure_bbox": list((selected_candidate or {}).get("bbox", []) or []),
        "resolved_figure_page_index": (selected_candidate or {}).get("page_index"),
        "figure_resolution": figure_resolution_summary,
    })
    return question_result
