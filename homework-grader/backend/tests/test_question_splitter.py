from modules.question_splitter import enrich_questions_with_page_split


def test_enrich_questions_with_page_split_is_noop():
    q = [{"question_id": "p1_q1", "question_text": "keepme"}]
    source_images = [{"source_index": 0}]
    out = enrich_questions_with_page_split(q, source_images)
    assert out is q
    assert out[0]["question_text"] == "keepme"
