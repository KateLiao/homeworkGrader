"""assemble_question_image：bbox fallback 与多栏检测"""

import base64

import numpy as np
import pytest

from modules import image_processor as ip


def _decode_dims(b64: str) -> tuple[int, int]:
    from io import BytesIO

    from PIL import Image

    img = Image.open(BytesIO(base64.b64decode(b64)))
    return img.width, img.height


@pytest.fixture
def white_page() -> np.ndarray:
    """足够容纳测试 bbox 的白底 BGR 图。"""
    return np.full((900, 1200, 3), 255, dtype=np.uint8)


def test_low_block_coverage_prefers_bbox(white_page: np.ndarray):
    question = {
        "bbox": [100, 100, 400, 300],
        "layout_blocks": [
            {"label": "text", "text": "a", "bbox": [100, 100, 380, 40], "reading_index": 0.0},
            {"label": "text", "text": "b", "bbox": [100, 160, 380, 40], "reading_index": 1.0},
        ],
    }
    out = ip.assemble_question_image(white_page, question)
    assert out["bbox_image_base64"]
    assert out["image_base64"] == out["bbox_image_base64"]
    # 竖拼会更高（两块叠起来）；bbox 为单块 400x300
    w, h = _decode_dims(out["image_base64"])
    assert w == 400 and h == 300


def test_multicolumn_horizontal_gap_prefers_bbox(white_page: np.ndarray):
    """左右两栏大块、面积和接近 bbox，但仍应走整框裁图。"""
    question = {
        "bbox": [50, 50, 1000, 400],
        "layout_blocks": [
            {"label": "text", "text": "L", "bbox": [50, 50, 400, 400], "reading_index": 0.0},
            {"label": "text", "text": "R", "bbox": [600, 50, 400, 400], "reading_index": 1.0},
        ],
    }
    out = ip.assemble_question_image(white_page, question)
    assert out["image_base64"] == out["bbox_image_base64"]
    w, h = _decode_dims(out["image_base64"])
    assert w == 1000 and h == 400


def test_high_coverage_single_column_stitches(white_page: np.ndarray):
    """竖向三块铺满大部分 bbox，且无同行大水平缝 → 竖拼。"""
    question = {
        "bbox": [10, 10, 500, 500],
        "layout_blocks": [
            {"label": "text", "text": "1", "bbox": [10, 10, 480, 140], "reading_index": 0.0},
            {"label": "text", "text": "2", "bbox": [10, 170, 480, 140], "reading_index": 1.0},
            {"label": "text", "text": "3", "bbox": [10, 330, 480, 140], "reading_index": 2.0},
        ],
    }
    out = ip.assemble_question_image(white_page, question)
    assert out["image_base64"] != out["bbox_image_base64"]
    w, h = _decode_dims(out["image_base64"])
    # 三块竖拼高度约为 140*3 + 间隙，小于 bbox 高度 500 属正常
    assert h >= 420 and w >= 480


def test_q9_like_layout_prefers_bbox(white_page: np.ndarray):
    """对齐真实调试样本 q9：三块 + 同行大缝 + 面积覆盖不足。"""
    question = {
        "bbox": [254, 316, 2625, 456],
        "layout_blocks": [
            {
                "label": "text",
                "text": "(1)",
                "bbox": [254, 316, 1058, 84],
                "reading_index": 9.0,
            },
            {
                "label": "text",
                "text": "work",
                "bbox": [350, 395, 1002, 377],
                "reading_index": 10.0,
            },
            {
                "label": "text",
                "text": "line1",
                "bbox": [1671, 405, 1208, 110],
                "reading_index": 11.0,
            },
        ],
    }
    # 整图放大以容纳 bbox
    page = np.full((900, 2900, 3), 255, dtype=np.uint8)
    out = ip.assemble_question_image(page, question)
    assert out["image_base64"] == out["bbox_image_base64"]

