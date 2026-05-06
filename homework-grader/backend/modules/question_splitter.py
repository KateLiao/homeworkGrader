"""
页内拆题：曾使用 Paddle 整页 markdown 与 LLM 映射到各候选题。
为避免题干/作答与「合成题图」不一致，已不再使用该路径。
题干、选项、学生作答统一由 pipeline 中对合成题图调用视觉模型 `extract_text` 提取。
"""


def enrich_questions_with_page_split(questions: list[dict], source_images: list[dict]) -> list[dict]:
    """兼容旧调用点：直接返回，不修改题目。"""
    return questions
