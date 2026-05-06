from modules import figure_resolver


def test_should_attempt_figure_resolution_requires_figure_or_table_cue():
    question = {
        "layout_blocks": [{"label": "text", "text": "14. 如图，求∠BDC。", "bbox": [0, 0, 100, 20]}],
        "question_type": "计算推导题",
        "subject": "数学",
    }

    should_trigger, reasons = figure_resolver.should_attempt_figure_resolution(
        question,
        "14. 如图，求∠BDC。",
        0,
    )

    assert should_trigger is True
    assert any("题干命中figure提示" == item for item in reasons)
    assert any("当前题块未挂接 image/table" == item for item in reasons)


def test_should_attempt_figure_resolution_triggers_when_ocr_falsely_reports_figure_count():
    """版式未挂接图块时，不应因 OCR 误判 figure_count>0 而跳过补配。"""
    question = {
        "layout_blocks": [{"label": "text", "text": "14. 如图，求∠BDC。", "bbox": [0, 0, 100, 20]}],
    }
    should_trigger, reasons = figure_resolver.should_attempt_figure_resolution(
        question,
        "14. 如图，求∠BDC。",
        2,
    )
    assert should_trigger is True
    assert any("以版式为准仍尝试补配" in item for item in reasons)


def test_prefilter_visual_candidates_prefers_same_question_number_and_page():
    question = {
        "question_id": "p2_q8",
        "question_no": 15,
        "bbox": [20, 300, 700, 220],
        "source_index": 1,
        "source_indexes": [1],
        "visual_candidates": [
            {
                "candidate_id": "visual_far_wrong",
                "page_index": 2,
                "label": "image",
                "bbox": [40, 40, 120, 120],
                "question_no_hint": 14,
                "caption_text": "（第14题）",
                "nearby_text_markdown": "14. 如图，在△ABC中，求∠BDC。",
                "image_base64": "ZmFrZQ==",
            },
            {
                "candidate_id": "visual_best",
                "page_index": 1,
                "label": "image",
                "bbox": [40, 40, 120, 120],
                "question_no_hint": 15,
                "caption_text": "（第15题）",
                "nearby_text_markdown": "15. 如图，已知直线AB，CD被直线EF所截。",
                "image_base64": "ZmFrZQ==",
            },
        ],
    }

    ranked = figure_resolver.prefilter_visual_candidates(
        question,
        "15. 如图，已知直线AB，CD被直线EF所截。",
    )

    assert ranked
    assert ranked[0]["candidate_id"] == "visual_best"
    assert ranked[0]["prefilter_score"] > ranked[1]["prefilter_score"]


def test_resolve_missing_figure_uses_llm_result_when_confident(monkeypatch):
    question = {
        "question_id": "p2_q8",
        "question_no": 15,
        "bbox": [20, 300, 700, 220],
        "source_index": 1,
        "source_indexes": [1],
        "layout_blocks": [{"label": "text", "text": "15. 如图，已知直线AB，CD被直线EF所截。", "bbox": [20, 300, 700, 20]}],
        "visual_candidates": [
            {
                "candidate_id": "visual_best",
                "page_index": 1,
                "label": "image",
                "bbox": [40, 40, 120, 120],
                "question_no_hint": 15,
                "caption_text": "（第15题）",
                "nearby_text_markdown": "15. 如图，已知直线AB，CD被直线EF所截。",
                "image_base64": "ZmFrZQ==",
            },
        ],
    }

    monkeypatch.setattr(
        figure_resolver,
        "_call_resolution_llm",
        lambda *args, **kwargs: {
            "matched": True,
            "candidate_id": "visual_best",
            "confidence": 0.91,
            "reason": "题号与图注一致",
            "needs_stitch": True,
        },
    )

    result = figure_resolver.resolve_missing_figure(
        question,
        "15. 如图，已知直线AB，CD被直线EF所截。",
        "ZmFrZQ==",
        0,
    )

    assert result["triggered"] is True
    assert result["matched"] is True
    assert result["candidate_id"] == "visual_best"
    assert result["selected_candidate"]["candidate_id"] == "visual_best"


def test_normalize_llm_decision_prefers_candidate_scores_top1():
    candidates = [
        {"candidate_id": "visual_a"},
        {"candidate_id": "visual_b"},
    ]
    llm_result = {
        "matched": True,
        "candidate_id": "visual_a",
        "confidence": 0.9,
        "reason": "初始判断",
        "needs_stitch": True,
        "candidate_scores": [
            {"candidate_id": "visual_b", "score": 0.92, "evidence": "字母标记一致"},
            {"candidate_id": "visual_a", "score": 0.41, "evidence": "仅距离较近"},
        ],
    }
    normalized = figure_resolver._normalize_llm_decision(candidates, llm_result)
    assert normalized["matched"] is True
    assert normalized["candidate_id"] == "visual_b"
    assert normalized["confidence"] == 0.9
    assert normalized["candidate_scores"][0]["candidate_id"] == "visual_b"
