"""
多模态大模型整页拆题兜底模块

当 Paddle 版面分析与传统 CV 均无法得到可信的题目分割时，
调用多模态大模型（Vision LLM）对整页试卷图像进行：
  1. 版面切割：按题号识别每道题的物理边界（近似 bbox）
  2. 题干与选项分离：选择题的选项剥离至独立数组，题干保持完整句子
  3. LaTeX 化：数学表达式统一转为标准 LaTeX（行内 $...$，独立段落 $$...$$）
  4. 视觉雷达标记：统计配图数量，在文本中插入 [FIGURE_N] 锚点

返回结构与普通切题一致：[{question_id, bbox, question_text, options,
                          student_answer, figure_count}]
其中 bbox 为模型估算的近似坐标，供前端高亮区域用；
    options 为空列表（非选择题）或字符串列表（选择题，已去除 A/B/C/D 标号）

注意：此模块仅做"拆题 + 初步内容提取"，不做批改。
后续单题 OCR（ocr_engine.extract_text）在此基础上进一步精化。
"""
import base64
import json
import logging
import re
from io import BytesIO
from typing import List, Optional

import numpy as np
from PIL import Image

import config
from modules.ocr_engine import get_client

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 整页拆题提示词（工业级，按用户规格）
# ─────────────────────────────────────────────────────────────────────────────
MM_LAYOUT_PROMPT = """\
# Role
你是一个工业级的多模态数学OCR与版面分析引擎。你的核心任务是：
精准识别输入的试卷截图，切割多道独立题目，提取并彻底分离
【题干】、【选项】（若为选择题）与【解答】。
将纯文本转化为标准的LaTeX代码，并运用"视觉雷达"标记配图占位与数量。

# Workflow（处理流）

1. **版面切割**：根据题号自动识别每一道题目的物理边界，
   估算其在图像中的矩形区域坐标（x, y, width, height，单位为像素）。

2. **题干与选项分离（核心剥离）**：
   - 探测该题是否为选择题（包含 A、B、C、D 选项）。
   - 若是，请将 4 个选项的具体内容提取到单独的数组中，
     并**从题干文本中彻底删除这些选项内容**，使题干以提问句号或括号"()"完美收尾。
   - 提取选项内容时，**必须剔除**原有的选项标号（如"A."、"B."等），
     仅保留纯粹的数学表达式或文本。
   - 非选择题：options 返回空数组 []。

3. **LaTeX 化**：数学表达式严格包裹。
   - 行内公式：$...$
   - 独立段落公式：$$...$$
   - 纯文字无公式时正常输出，不强行加 LaTeX 标记。

4. **视觉雷达标记**：扫描该题目的物理区域，判断是否包含任何
   非文本的配图（如图表、几何体、坐标系）。
   - 若有，精确记录数量（figure_count），并在文本对应处打上占位锚点
     [FIGURE_1]、[FIGURE_2] 等。
   - 无配图时 figure_count = 0。

5. **学生解答识别**：识别该题区域内的手写部分（通常为铅笔/圆珠笔笔迹）
   作为 student_answer。若无手写内容则返回空字符串。

# 输出格式
严格输出以下 JSON，不要有任何其他文字或 markdown 代码块：
{
  "questions": [
    {
      "question_id": "q1",
      "bbox_approx": [x, y, width, height],
      "question_text": "题干（已剥离选项，含LaTeX与图锚点）",
      "options": ["选项A内容", "选项B内容", "选项C内容", "选项D内容"],
      "student_answer": "手写解答（含LaTeX，无则为空字符串）",
      "figure_count": 0
    }
  ]
}

注意：
- question_id 按出现顺序命名，如 q1、q2、q3...
- bbox_approx 中 x/y 为左上角坐标，width/height 为宽高，单位像素。
  若无法精确估算，可给出粗略近似值，不要省略该字段。
- 每道题必须单独成一个 JSON 对象，不要合并多题。
- 若整张图只有一道题，questions 数组也只有一个元素。
"""


def _img_to_base64(img_bgr: np.ndarray) -> str:
    """将 BGR numpy 图像转为 JPEG base64 字符串"""
    import cv2
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode()


def _parse_mm_response(raw: str) -> Optional[List[dict]]:
    """解析多模态模型返回的 JSON，健壮处理 markdown 代码块"""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # 提取最外层 JSON 对象
    match = re.search(r'\{[\s\S]*\}', text)
    if not match:
        return None
    try:
        data = json.loads(match.group())
        questions = data.get("questions", [])
        if not isinstance(questions, list) or not questions:
            return None
        return questions
    except (json.JSONDecodeError, ValueError):
        return None


def _normalize_question(q: dict, idx: int, img_h: int, img_w: int) -> dict:
    """规范化单题结构，确保所有字段存在且类型正确"""
    question_id = q.get("question_id") or f"q{idx + 1}"

    # bbox 兜底：若模型给出的坐标超界或不完整，用全图裁剪
    bbox_raw = q.get("bbox_approx", [])
    try:
        x, y, w, h = [int(v) for v in bbox_raw[:4]]
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        w = max(1, min(w, img_w - x))
        h = max(1, min(h, img_h - y))
        bbox = [x, y, w, h]
    except (TypeError, ValueError, IndexError):
        # 若没有坐标则均分
        step = img_h // max(idx + 1, 1)
        y_start = idx * step
        bbox = [0, y_start, img_w, min(step, img_h - y_start)]

    options = q.get("options", [])
    if not isinstance(options, list):
        options = []

    return {
        "question_id": question_id,
        "bbox": bbox,
        "question_text": str(q.get("question_text", "") or ""),
        "options": [str(o) for o in options],
        "student_answer": str(q.get("student_answer", "") or ""),
        "figure_count": int(q.get("figure_count", 0) or 0),
    }


def recover_questions(img_bgr: np.ndarray) -> List[dict]:
    """
    使用多模态 Vision LLM 对整页试卷图像执行拆题。

    Args:
        img_bgr: OpenCV BGR 格式图像

    Returns:
        标准化题目列表，每项包含：
        {question_id, bbox, question_text, options, student_answer, figure_count}

    Raises:
        RuntimeError: 若模型调用全部失败
    """
    h, w = img_bgr.shape[:2]
    image_b64 = _img_to_base64(img_bgr)
    client = get_client()

    for attempt in range(1, config.LLM_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=config.OPENAI_MODEL_VISION,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}",
                                    "detail": "high",
                                },
                            },
                            {
                                "type": "text",
                                "text": MM_LAYOUT_PROMPT,
                            },
                        ],
                    }
                ],
                max_tokens=config.MM_RECOVER_MAX_TOKENS,
            )

            raw = response.choices[0].message.content or "{}"
            questions_raw = _parse_mm_response(raw)

            if questions_raw:
                result = [
                    _normalize_question(q, idx, h, w)
                    for idx, q in enumerate(questions_raw)
                ]
                logger.info(f"多模态兜底拆题成功（第{attempt}次），识别 {len(result)} 道题")
                return result

            logger.warning(f"多模态兜底第{attempt}次返回无效 JSON，重试...")

        except Exception as e:
            logger.warning(f"多模态兜底第{attempt}次调用失败: {e}")

    raise RuntimeError("多模态整页拆题全部失败，请检查 API Key 与网络")
