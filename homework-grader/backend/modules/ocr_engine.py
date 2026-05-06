"""
OCR 识别模块
使用 GPT-4o Vision 识别题目图像中的文字（支持印刷体+手写体）
"""
import json
import logging
import re
from typing import Optional

from openai import OpenAI

import config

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


OCR_PROMPT = """\
# Role
你是一个工业级的多模态数学OCR与版面分析引擎，专门处理从试卷/练习册中裁剪出的区域。

# 任务
图片是从试卷或练习册中裁剪出的一个区域，可能包含一道实际题目，也可能是非题目内容。
请按以下 Workflow 处理后，严格按 JSON 格式输出，不要有任何其他文字或 markdown 代码块。

# Workflow

0. **有效性判断（首先执行）**：判断图像中是否包含一道需要学生实际解答的题目。
   - 若图像内容仅为章节标题（如"第1节 长度与时间的测量"）、练习分类标题（如"题型分组基础练"）、
     题型分区标题（如"一、选择题"）、页眉页脚或其他非题目内容，直接设 is_question=false，
     其余字段填空值即可。
   - 若确实包含需要解答的题目（有题干、需要填写/选择/计算/作答等），设 is_question=true 并继续。

1. **题干与选项分离（核心剥离）**：
   - 探测该题是否为选择题（包含 A、B、C、D 选项）。
   - 若是，将 4 个选项提取到 options 数组，并**从 question_text 中彻底删除选项内容**，
     使题干以提问句号或括号"()"完美收尾。
   - 提取选项时**必须剔除**选项标号（"A."、"B."等），仅保留纯粹内容。
   - 非选择题：options 返回空数组 []。

2. **LaTeX 化**：所有数学表达式严格包裹：
   - 行内公式：$...$
   - 独立段落公式：$$...$$
   - 纯文字无公式时正常输出，不强行加 LaTeX 标记。

3. **视觉雷达标记**：扫描图像，检测非文本配图（图表、几何体、坐标系等）。
   - 若有，记录 figure_count 数量，并在题干对应位置插入 [FIGURE_1]、[FIGURE_2] 占位锚点。
   - 无配图：figure_count = 0。

4. **学生解答识别**：识别手写部分（铅笔/圆珠笔笔迹）作为 student_answer。
   - 手写数学公式同样用 LaTeX 表示。
   - 无手写内容则返回空字符串。

# 输出格式（严格 JSON，无其他内容）
{
  "is_question": true,
  "question_text": "题干（已剥离选项，含LaTeX与图锚点，包含题号）",
  "options": ["选项A内容", "选项B内容", "选项C内容", "选项D内容"],
  "student_answer": "手写解答（含LaTeX，无则为空字符串）",
  "figure_count": 0
}"""


def extract_text(image_base64: str, question_id: str) -> dict:
    """
    使用 GPT-4o Vision 识别题目图像

    Args:
        image_base64: 题目图像的 base64 编码
        question_id: 题目ID（用于日志）

    Returns:
        {question_text: str, student_answer: str}
    """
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
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high"
                                }
                            },
                            {
                                "type": "text",
                                "text": OCR_PROMPT
                            }
                        ]
                    }
                ],
                max_tokens=1000,
            )

            raw = response.choices[0].message.content or "{}"
            data = _parse_json(raw)
            if data:
                logger.info(f"{question_id} OCR 成功（第{attempt}次）")
                options = data.get("options", [])
                if not isinstance(options, list):
                    options = []
                return {
                    "question_text": data.get("question_text", ""),
                    "options": [str(o) for o in options],
                    "student_answer": data.get("student_answer", ""),
                    "figure_count": int(data.get("figure_count", 0) or 0),
                    "is_question": bool(data.get("is_question", True)),
                }

        except Exception as e:
            logger.warning(f"{question_id} OCR 第{attempt}次失败: {e}")

    logger.error(f"{question_id} OCR 全部失败，使用占位符")
    return {
        "question_text": "[OCR识别失败，请人工核对]",
        "options": [],
        "student_answer": "",
        "figure_count": 0,
        "is_question": True,
    }


def _parse_json(text: str) -> dict:
    """健壮的JSON解析，支持带markdown代码块的情况"""
    text = text.strip()
    # 去掉 markdown 代码块
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}
