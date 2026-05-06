import re
from typing import Any

_CIRCLED_DIGITS = {
    "①": 1,
    "②": 2,
    "③": 3,
    "④": 4,
    "⑤": 5,
    "⑥": 6,
    "⑦": 7,
    "⑧": 8,
    "⑨": 9,
    "⑩": 10,
    "⑪": 11,
    "⑫": 12,
    "⑬": 13,
    "⑭": 14,
    "⑮": 15,
    "⑯": 16,
    "⑰": 17,
    "⑱": 18,
    "⑲": 19,
    "⑳": 20,
}

_CHINESE_DIGITS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
    "十三": 13,
    "十四": 14,
    "十五": 15,
    "十六": 16,
    "十七": 17,
    "十八": 18,
    "十九": 19,
    "二十": 20,
}

_LINE_START_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "explicit_question",
        re.compile(r"^\s*第?\s*(\d{1,3})\s*题(?:[\s\.．、:：）)]|$)"),
    ),
    (
        "arabic_punct",
        re.compile(r"^\s*(\d{1,3})\s*[\.．、:：](?!\d)"),
    ),
    (
        "bracket_arabic",
        re.compile(r"^\s*[（(]\s*(\d{1,3})\s*[)）]"),
    ),
    (
        "circled_digit",
        re.compile(r"^\s*([①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳])"),
    ),
    (
        "chinese_punct",
        re.compile(r"^\s*([一二三四五六七八九十]{1,3})\s*[、.]"),
    ),
]

_INLINE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "explicit_question",
        "strong",
        re.compile(r"第?\s*(\d{1,3})\s*题(?:[\s\.．、:：）)]|$)"),
    ),
    (
        "arabic_punct",
        "strong",
        re.compile(r"(?<!\d)(\d{1,3})\s*[\.．、:：](?!\d)"),
    ),
    (
        "bracket_arabic",
        "strong",
        re.compile(r"[（(]\s*(\d{1,3})\s*[)）]"),
    ),
    (
        "circled_digit",
        "strong",
        re.compile(r"([①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳])"),
    ),
    (
        "chinese_punct",
        "weak",
        re.compile(r"(^|\s)([一二三四五六七八九十]{1,3})\s*[、.]"),
    ),
]

_MARKDOWN_SECTION_PATTERN = re.compile(
    r"(?m)^\s*(?:第?\s*(\d{1,3})\s*题(?:[\s\.．、:：）)]|$)|(\d{1,3})\s*[\.．、:：](?!\d)|[（(]\s*(\d{1,3})\s*[)）]|([①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]))"
)


def _question_no_from_token(pattern_name: str, token: str) -> int | None:
    text = str(token or "").strip()
    if not text:
        return None
    if pattern_name == "circled_digit":
        return _CIRCLED_DIGITS.get(text)
    if pattern_name == "chinese_punct":
        return _CHINESE_DIGITS.get(text)
    try:
        number = int(text)
    except ValueError:
        return None
    return number if 0 < number <= 999 else None


def extract_question_anchor(text: str, *, prefer_line_start: bool = False) -> dict[str, Any] | None:
    content = str(text or "").strip()
    if not content:
        return None

    line_scope = content.splitlines()[0][:80]
    if prefer_line_start:
        for pattern_name, pattern in _LINE_START_PATTERNS:
            match = pattern.search(line_scope)
            if not match:
                continue
            token = next((group for group in match.groups() if group), match.group(0))
            question_no = _question_no_from_token(pattern_name, token)
            return {
                "question_no": question_no,
                "marker_text": match.group(0).strip(),
                "anchor_type": "strong" if pattern_name != "chinese_punct" else "weak",
                "pattern": pattern_name,
            }

    scope = content[:120]
    for pattern_name, anchor_type, pattern in _INLINE_PATTERNS:
        match = pattern.search(scope)
        if not match:
            continue
        groups = [group for group in match.groups() if group and group.strip()]
        token = groups[-1] if groups else match.group(0)
        question_no = _question_no_from_token(pattern_name, token)
        return {
            "question_no": question_no,
            "marker_text": match.group(0).strip(),
            "anchor_type": anchor_type,
            "pattern": pattern_name,
        }
    return None


def extract_question_no(text: str, *, prefer_line_start: bool = False) -> int | None:
    anchor = extract_question_anchor(text, prefer_line_start=prefer_line_start)
    if anchor:
        return anchor.get("question_no")
    return None


def split_markdown_sections(markdown_text: str) -> list[dict[str, Any]]:
    content = str(markdown_text or "").strip()
    if not content:
        return []

    matches = list(_MARKDOWN_SECTION_PATTERN.finditer(content))
    sections: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        section_text = content[start:end].strip()
        if not section_text:
            continue

        marker_text = match.group(0).strip()
        question_no = None
        if match.group(1):
            question_no = _question_no_from_token("explicit_question", match.group(1))
        elif match.group(2):
            question_no = _question_no_from_token("arabic_punct", match.group(2))
        elif match.group(3):
            question_no = _question_no_from_token("bracket_arabic", match.group(3))
        elif match.group(4):
            question_no = _question_no_from_token("circled_digit", match.group(4))

        sections.append(
            {
                "question_no": question_no,
                "marker_text": marker_text,
                "section_text": section_text,
                "section_index": index,
            }
        )
    return sections
