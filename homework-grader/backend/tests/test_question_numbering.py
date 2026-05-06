from modules.question_numbering import extract_question_anchor, split_markdown_sections


def test_extract_question_anchor_supports_common_exam_formats():
    assert extract_question_anchor("1. 计算下列各题", prefer_line_start=True)["question_no"] == 1
    assert extract_question_anchor("（2）求函数值", prefer_line_start=True)["question_no"] == 2
    assert extract_question_anchor("第3题 如图所示", prefer_line_start=True)["question_no"] == 3
    assert extract_question_anchor("④ 下列说法正确的是", prefer_line_start=True)["question_no"] == 4


def test_extract_question_anchor_marks_chinese_heading_as_weak():
    anchor = extract_question_anchor("一、解答题", prefer_line_start=True)
    assert anchor is not None
    assert anchor["question_no"] == 1
    assert anchor["anchor_type"] == "weak"


def test_split_markdown_sections_supports_multiple_marker_styles():
    markdown_text = "\n".join(
        [
            "1. 第一题内容",
            "（2）第二题内容",
            "第3题 第三题内容",
            "④ 第四题内容",
        ]
    )

    sections = split_markdown_sections(markdown_text)

    assert [section["question_no"] for section in sections] == [1, 2, 3, 4]
    assert sections[1]["section_text"].startswith("（2）")
