import numpy as np

from modules.layout_paddle_cloud import (
    _annotate_figure_title_visual_bindings,
    _attach_visual_blocks,
    _build_major_question_candidates,
    _build_visual_candidates,
    _build_candidate,
    _build_candidates_from_blocks,
    _assign_text_reading_order,
    _clean_blocks,
    _normalize_questions,
)


def _text_block(text: str, y: int, order: int) -> dict:
    return {
        "label": "text",
        "text": text,
        "bbox": [100, y, 700, 24],
        "block_order": order,
        "reading_index": float(order),
    }


def test_build_major_question_candidates_keeps_subquestions_inside_same_major_question():
    blocks = [
        _text_block("17. 某记者调查学生和家长对中学生带手机的态度。", 100, 1),
        _text_block("根据以上图表信息，解答下列问题：", 140, 2),
        _text_block("(1)统计表中的 A=280", 180, 3),
        _text_block("(2)统计图中表示家长赞成的圆心角是多少？", 220, 4),
        _text_block("(3)恰好是持反对态度的学生的概率是多少？", 260, 5),
        _text_block("18. 小明和小红玩一个随机数游戏。", 360, 6),
        _text_block("(1)此游戏是否公平？请说明理由。", 400, 7),
    ]

    candidates = _build_major_question_candidates(blocks, page_w=1000, page_h=1600)

    assert len(candidates) == 2
    assert candidates[0]["question_no"] == 17
    assert [item["text"] for item in candidates[0]["layout_blocks"]] == [
        "17. 某记者调查学生和家长对中学生带手机的态度。",
        "根据以上图表信息，解答下列问题：",
        "(1)统计表中的 A=280",
        "(2)统计图中表示家长赞成的圆心角是多少？",
        "(3)恰好是持反对态度的学生的概率是多少？",
    ]
    assert candidates[1]["question_no"] == 18


def test_build_major_question_candidates_preserves_leading_continuation_candidate():
    blocks = [
        _text_block("解：由上页可知抛物线经过点 A、B。", 60, 1),
        _text_block("继续计算可得顶点坐标为 (1, -3)。", 100, 2),
        _text_block("18. 已知一次函数与反比例函数图象交于两点。", 220, 3),
    ]

    candidates = _build_major_question_candidates(blocks, page_w=1000, page_h=1600)

    assert len(candidates) == 2
    assert candidates[0]["is_continuation_candidate"] is True
    assert candidates[1]["question_no"] == 18


def test_build_visual_candidates_collects_context_texts_and_question_hint():
    img = np.zeros((800, 600, 3), dtype=np.uint8)
    cleaned_blocks = [
        {
            "label": "image",
            "text": "",
            "bbox": [120, 220, 200, 160],
            "block_order": 3,
        }
    ]
    ordered_text_blocks = [
        _text_block("15. 如图，已知直线AB，CD被直线EF所截。", 120, 1),
        _text_block("点P是平面内位于直线EF右侧的一个动点。", 160, 2),
        _text_block("（第15题）", 395, 4),
        _text_block("结果用含α，β的式子表示。", 430, 5),
    ]

    candidates = _build_visual_candidates(cleaned_blocks, ordered_text_blocks, img)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["candidate_id"] == "visual_1"
    assert candidate["label"] == "image"
    assert candidate["question_no_hint"] == 15
    assert "15. 如图" in candidate["nearby_text_markdown"]
    assert "结果用含α" in candidate["nearby_text_markdown"]
    assert candidate["image_base64"]


def test_figure_title_bindings_pair_row_of_images_to_question_numbers():
    """同一行多张小图 + 各自下方 figure_title，应对应不同题号（不全部吸附到第一题）。"""
    cleaned_blocks = [
        {"label": "text", "text": "13. 题干在上。", "bbox": [100, 1700, 800, 40], "block_order": 1},
        {"label": "image", "text": "", "bbox": [100, 1780, 420, 360], "block_order": 2},
        {"label": "figure_title", "text": "（第13题）", "bbox": [240, 2150, 120, 32], "block_order": 3},
        {"label": "image", "text": "", "bbox": [1180, 1780, 380, 360], "block_order": 4},
        {"label": "figure_title", "text": "（第14题）", "bbox": [1300, 2150, 120, 32], "block_order": 5},
        {"label": "image", "text": "", "bbox": [2100, 1780, 400, 360], "block_order": 6},
        {"label": "figure_title", "text": "（第15题）", "bbox": [2230, 2150, 120, 32], "block_order": 7},
    ]
    _annotate_figure_title_visual_bindings(cleaned_blocks)
    imgs = [b for b in cleaned_blocks if b.get("label") == "image"]
    assert [b.get("figure_title_question_no") for b in imgs] == [13, 14, 15]
    assert all(b.get("figure_title_paired_block") for b in imgs)

    c13 = _build_candidate([cleaned_blocks[0]], is_continuation_candidate=False)
    c13["question_no"] = 13
    c14 = _build_candidate(
        [{"label": "text", "text": "14. 如图", "bbox": [100, 2300, 400, 30], "block_order": 8}],
    )
    c14["question_no"] = 14
    c15 = _build_candidate(
        [{"label": "text", "text": "15. 如图", "bbox": [100, 2500, 400, 30], "block_order": 9}],
    )
    c15["question_no"] = 15
    candidates = [c13, c14, c15]
    visuals = [dict(b) for b in cleaned_blocks if b.get("label") == "image"]
    out = _attach_visual_blocks(candidates, visuals)
    labels_per = []
    for c in out:
        lbs = [str(x.get("label", "")).lower() for x in (c.get("layout_blocks") or [])]
        labels_per.append(lbs)
    assert "image" in labels_per[0] and "figure_title" in labels_per[0]
    assert sum(1 for lb in labels_per[0] if lb == "image") == 1
    assert sum(1 for lb in labels_per[1] if lb == "image") == 1
    assert sum(1 for lb in labels_per[2] if lb == "image") == 1


def test_clean_blocks_redistributes_text_to_empty_bbox_blocks():
    """Paddle returns one text block with all questions' text and subsequent
    empty text blocks with correct bboxes.  Text should be redistributed to
    the empty blocks, keeping Paddle's original bboxes intact."""
    blocks = [
        {
            "label": "text",
            "text": "1. 第一题题干\nA. 选项\n2. 第二题题干\nA. 选项\n3. 第三题题干",
            "bbox": [80, 120, 700, 80],
            "block_order": 3,
        },
        {
            "label": "text",
            "text": "",
            "bbox": [80, 200, 800, 100],
            "block_order": 4,
        },
        {
            "label": "text",
            "text": "",
            "bbox": [80, 310, 750, 120],
            "block_order": 5,
        },
    ]
    cleaned = _clean_blocks(blocks, page_w=1080, page_h=1480)
    text_blocks = [b for b in cleaned if str(b.get("label", "")) == "text" and b.get("text")]
    assert len(text_blocks) == 3
    assert text_blocks[0]["text"].startswith("1.")
    assert text_blocks[1]["text"].startswith("2.")
    assert text_blocks[2]["text"].startswith("3.")
    # bboxes must be the original Paddle bboxes, not artificially cut
    assert text_blocks[0]["bbox"][3] == 80   # original height, not ~27
    assert text_blocks[1]["bbox"][3] == 100
    assert text_blocks[2]["bbox"][3] == 120


def test_clean_blocks_fallback_splits_when_no_empty_blocks():
    """When there are no empty blocks to redistribute into, the old per-block
    line-ratio splitting should still kick in as a fallback."""
    merged = {
        "label": "text",
        "text": "1. 第一题题干\nA. 选项\n2. 第二题题干\nA. 选项\n3. 第三题题干",
        "bbox": [80, 120, 700, 180],
        "block_order": 3,
    }
    cleaned = _clean_blocks([merged], page_w=1080, page_h=1480)
    text_blocks = [b for b in cleaned if str(b.get("label", "")) == "text"]
    assert len(text_blocks) == 3
    assert text_blocks[0]["text"].startswith("1.")
    assert text_blocks[1]["text"].startswith("2.")
    assert text_blocks[2]["text"].startswith("3.")


def test_normalize_questions_keeps_small_bbox_with_strong_anchor():
    """When _split_multi_anchor_text_block produces candidates with tiny bboxes,
    _normalize_questions should not drop them if they have a strong question anchor."""
    candidates = [
        {
            "candidate_id": "q1",
            "bbox": [78, 151, 633, 17],
            "question_no": 1,
            "anchor_type": "strong",
            "reading_index": 1.0,
            "layout_blocks": [
                {"label": "text", "text": "1. 下列运算正确的是 (D)", "bbox": [78, 151, 633, 17], "block_order": 3}
            ],
        },
        {
            "candidate_id": "q2",
            "bbox": [78, 168, 633, 17],
            "question_no": 2,
            "anchor_type": "strong",
            "reading_index": 2.0,
            "layout_blocks": [
                {"label": "text", "text": "2. 歼-20 航速约 3427000m", "bbox": [78, 168, 633, 17], "block_order": 3}
            ],
        },
        {
            "candidate_id": "q3",
            "bbox": [78, 186, 866, 324],
            "question_no": 3,
            "anchor_type": "strong",
            "reading_index": 3.0,
            "layout_blocks": [
                {"label": "text", "text": "3. 如图，直线AB...", "bbox": [78, 186, 633, 17], "block_order": 3}
            ],
        },
    ]
    questions = _normalize_questions(candidates, page_w=1080, page_h=1480)
    assert len(questions) == 3
    assert questions[0]["question_no"] == 1
    assert questions[1]["question_no"] == 2
    assert questions[2]["question_no"] == 3


def test_display_formula_is_kept_in_question_candidate_flow():
    cleaned_blocks = [
        {"label": "text", "text": "15. 计算：", "bbox": [80, 100, 500, 40], "block_order": 1},
        {"label": "display_formula", "text": "(1) a^2 + b^2", "bbox": [90, 150, 450, 120], "block_order": 2},
        {"label": "text", "text": "16. 化简：", "bbox": [80, 320, 500, 40], "block_order": 3},
    ]
    ordered = _assign_text_reading_order(cleaned_blocks, page_w=1080, page_h=1480)
    candidates = _build_candidates_from_blocks(cleaned_blocks, ordered, page_w=1080, page_h=1480)
    assert len(candidates) == 2
    first_labels = [str(item.get("label", "")).lower() for item in candidates[0]["layout_blocks"]]
    assert "display_formula" in first_labels
