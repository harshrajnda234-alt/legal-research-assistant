"""Extended answer tests: validation edge cases, citation resolution, HTML rendering."""

from app.answer import (
    ModelOutputError,
    decode_model_json,
    normalize_marker,
    render_answer_html,
    resolve_citation,
    resolved_index,
    validate_payload,
)
from app.retrieval import SearchHit, SectionRecord


def make_hit(
    number: str = "8",
    slug: str = "dpdp-act-2023",
    section_id: int = 42,
    doc_type: str = "act",
    short_name: str = "DPDP Act",
) -> SearchHit:
    section = SectionRecord(
        id=section_id,
        document_id=2,
        document_slug=slug,
        document_title="The Digital Personal Data Protection Act, 2023",
        short_name=short_name,
        doc_type=doc_type,
        number=number,
        heading="General obligations of Data Fiduciary",
        body="In the event of a personal data breach, the Data Fiduciary shall intimate the Board.",
        parent="Chapter II: OBLIGATIONS OF DATA FIDUCIARY",
        kind="section",
    )
    return SearchHit(
        section=section,
        score=0.99,
        similarity=0.81,
        bm25_score=8.3,
        embedding_rank=1,
        bm25_rank=1,
    )


def test_payload_missing_answer_field() -> None:
    payload = {"citations": [], "supported": False}
    try:
        validate_payload(payload, [make_hit()])
    except ModelOutputError as error:
        assert "answer" in str(error)
    else:
        raise AssertionError("missing answer field was accepted")


def test_payload_answer_not_string() -> None:
    payload = {"answer": 42, "citations": [], "supported": True}
    try:
        validate_payload(payload, [make_hit()])
    except ModelOutputError as error:
        assert "string" in str(error)
    else:
        raise AssertionError("non-string answer was accepted")


def test_payload_citations_not_array() -> None:
    payload = {
        "answer": "The Board must be intimated [DPDP Act s. 8].",
        "citations": "not-an-array",
        "supported": True,
    }
    try:
        validate_payload(payload, [make_hit()])
    except ModelOutputError as error:
        assert "array" in str(error)
    else:
        raise AssertionError("non-array citations was accepted")


def test_payload_citation_item_not_string_or_dict_is_dropped() -> None:
    payload = {
        "answer": "x [DPDP Act s. 8].",
        "citations": [42],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [make_hit()])
    assert supported is False
    assert answer == ""
    assert citations == []
    assert dropped == 1


def test_citation_dict_missing_doc_is_dropped() -> None:
    payload = {
        "answer": "x [DPDP Act s. 8].",
        "citations": [{"section": "8"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [make_hit()])
    assert supported is False
    assert answer == ""
    assert citations == []
    assert dropped == 1


def test_citation_dict_missing_section_is_dropped() -> None:
    payload = {
        "answer": "x [DPDP Act s. 8].",
        "citations": [{"doc": "dpdp-act-2023"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [make_hit()])
    assert supported is False
    assert answer == ""
    assert citations == []
    assert dropped == 1


def test_citation_string_with_hash_resolves() -> None:
    hit = make_hit()
    payload = {
        "answer": "x [DPDP Act s. 8].",
        "citations": ["DPDP Act#8"],
        "supported": True,
    }
    supported, _, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert citations[0].id == 42
    assert dropped == 0


def test_subsection_citation_in_array_resolves_to_base_section() -> None:
    hit = make_hit(number="8", section_id=42)
    payload = {
        "answer": "Intimation under subsection 6 [DPDP Act s. 8(6)].",
        "citations": [{"doc": "DPDP Act", "section": "8(6)"}],
        "supported": True,
    }
    supported, _, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert citations[0].number == "8"
    assert dropped == 0


def test_multiple_markers_match_multiple_citations() -> None:
    hit1 = make_hit(number="7", slug="dpdp-rules-2025", section_id=189, doc_type="rules", short_name="DPDP Rules")
    hit2 = make_hit(number="8", slug="dpdp-act-2023", section_id=42, doc_type="act", short_name="DPDP Act")
    payload = {
        "answer": "Notify the Principal [DPDP Rules r. 7]. Notify the Board [DPDP Act s. 8].",
        "citations": [
            {"doc": "DPDP Rules", "section": "7"},
            {"doc": "DPDP Act", "section": "8"},
        ],
        "supported": True,
    }
    supported, _, citations, dropped = validate_payload(payload, [hit1, hit2])
    assert supported is True
    assert {c.id for c in citations} == {189, 42}
    assert dropped == 0


def test_answer_substantive_text_check_allows_minimum() -> None:
    payload = {
        "answer": "The Board must be notified. [DPDP Act s. 8].",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    supported, _, _, dropped = validate_payload(payload, [make_hit()])
    assert supported is True
    assert dropped == 0


def test_answer_only_markers_and_punctuation_rejected() -> None:
    payload = {
        "answer": "[DPDP Act s. 8] . , ; :",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    try:
        validate_payload(payload, [make_hit()])
    except ModelOutputError as error:
        assert "substantive" in str(error)
    else:
        raise AssertionError("marker-plus-punctuation answer was accepted")


def test_case_insensitive_document_slug_in_marker() -> None:
    payload = {
        "answer": "Notify the Board [DPDP ACT s. 8].",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    supported, _, _, dropped = validate_payload(payload, [make_hit()])
    assert supported is True
    assert dropped == 0


def test_whitespace_in_section_number_normalised() -> None:
    payload = {
        "answer": "Notify the Board [DPDP Act s.  8 ].",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    supported, _, _, dropped = validate_payload(payload, [make_hit()])
    assert supported is True
    assert dropped == 0


def test_resolve_citation_without_hash_returns_none() -> None:
    hit = make_hit()
    allowed = resolved_index([hit])
    # A slug is now an accepted alias for its short name, so use a truly
    # unknown document string instead.
    assert resolve_citation("nonexistent-doc", "8", allowed) is None
    # A document that is not in the retrieved set must not resolve.
    assert resolve_citation("GDPR", "8", allowed) is None


def test_resolve_citation_unknown_document_returns_none() -> None:
    hit = make_hit()
    allowed = resolved_index([hit])
    assert resolve_citation("other-doc", "8", allowed) is None


def test_normalize_marker_variants() -> None:
    assert normalize_marker("DPDP Act s. 8") == ("dpdp act", "8")
    assert normalize_marker("IT Act s. 66 C") == ("it act", "66c")
    assert normalize_marker("DPDP Rules r. 7") == ("dpdp rules", "7")
    assert normalize_marker("dpdp act s. 8(6)") == ("dpdp act", "8")
    assert normalize_marker("garbage") == ("garbage", "")


def test_decode_model_json_invalid_json() -> None:
    try:
        decode_model_json("{not json}")
    except ModelOutputError as error:
        assert "valid JSON" in str(error)
    else:
        raise AssertionError("invalid JSON was accepted")


def test_decode_model_json_non_dict() -> None:
    try:
        decode_model_json('["answer", "citations"]')
    except ModelOutputError as error:
        assert "not an object" in str(error)
    else:
        raise AssertionError("JSON array was accepted")


def test_decode_model_json_with_fence() -> None:
    payload = decode_model_json(
        '```json\n{"answer": "x", "citations": [], "supported": true}\n```'
    )
    assert payload["supported"] is True


def test_render_answer_html_multiple_markers() -> None:
    hit1 = make_hit(number="7", slug="dpdp-rules-2025", section_id=189, doc_type="rules", short_name="DPDP Rules")
    hit2 = make_hit(number="8", slug="dpdp-act-2023", section_id=42, doc_type="act", short_name="DPDP Act")
    rendered = render_answer_html(
        "Notify Principal [DPDP Rules r. 7]. Notify Board [DPDP Act s. 8].",
        [hit1.section, hit2.section],
    )
    assert 'href="/section/189"' in rendered
    assert 'href="/section/42"' in rendered
    assert "DPDP Rules r. 7" in rendered
    assert "DPDP Act s. 8" in rendered


def test_render_answer_html_escapes_model_text() -> None:
    hit = make_hit()
    rendered = render_answer_html(
        "<script>alert('xss')</script> [DPDP Act s. 8].",
        [hit.section],
    )
    assert "&lt;script&gt;" in rendered
    assert "<script>" not in rendered
    assert 'href="/section/42"' in rendered


def test_render_answer_html_unknown_marker_left_as_is() -> None:
    hit = make_hit()
    rendered = render_answer_html(
        "Unknown [Other Doc s. 99].", [hit.section]
    )
    assert "[Other Doc s. 99]" in rendered


def test_multiple_citations_from_same_document_resolve_and_link() -> None:
    hit66c = make_hit(
        number="66C", slug="it-act-2000", section_id=66,
        short_name="IT Act",
    )
    hit66d = make_hit(
        number="66D", slug="it-act-2000", section_id=67,
        short_name="IT Act",
    )
    payload = {
        "answer": (
            "Identity theft is punished [IT Act s. 66C]. "
            "Personation is punished [IT Act s. 66D]."
        ),
        "citations": [
            {"doc": "IT Act", "section": "66C"},
            {"doc": "IT Act", "section": "66D"},
        ],
        "supported": True,
    }
    supported, _, citations, dropped = validate_payload(
        payload, [hit66c, hit66d]
    )
    assert supported is True
    assert [section.id for section in citations] == [66, 67]
    assert dropped == 0
    rendered = render_answer_html(payload["answer"], citations)
    assert 'href="/section/66"' in rendered
    assert 'href="/section/67"' in rendered


def test_full_document_title_marker_becomes_a_link() -> None:
    hit = make_hit()
    marker = "[The Digital Personal Data Protection Act 2023 s. 8]"
    payload = {
        "answer": f"The Board must be intimated {marker}.",
        "citations": [
            {"doc": "The Digital Personal Data Protection Act, 2023", "section": "8"}
        ],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert dropped == 0
    rendered = render_answer_html(answer, citations)
    assert 'href="/section/42"' in rendered
    assert "[" not in rendered


def test_schedule_marker_resolves_and_links() -> None:
    schedule = SectionRecord(
        id=99,
        document_id=2,
        document_slug="dpdp-act-2023",
        document_title="The Digital Personal Data Protection Act, 2023",
        short_name="DPDP Act",
        doc_type="act",
        number="Schedule",
        heading="",
        body="The Schedule lists penalties.",
        parent="Schedule",
        kind="schedule",
    )
    hit = SearchHit(
        section=schedule,
        score=0.99,
        similarity=0.81,
        bm25_score=8.3,
        embedding_rank=1,
        bm25_rank=1,
    )
    payload = {
        "answer": "Penalties are listed [DPDP Act, Schedule].",
        "citations": [{"doc": "DPDP Act", "section": "Schedule"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert dropped == 0
    assert citations[0].id == 99
    rendered = render_answer_html(answer, citations)
    assert 'href="/section/99"' in rendered
    assert "DPDP Act, Schedule" in rendered
    assert normalize_marker("DPDP Act, Schedule") == ("dpdp act", "schedule")


def test_marker_section_word_trailing_period_and_leading_the_resolve() -> None:
    hit = make_hit(
        number="66F",
        slug="it-act-2000",
        section_id=82,
        short_name="IT Act",
    )
    payload = {
        "answer": "Cyber terrorism is punished [IT Act Section 66F.].",
        "citations": [{"doc": "The IT Act 2000", "section": "Section 66F."}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert dropped == 0
    assert citations[0].id == 82
    rendered = render_answer_html(answer, citations)
    assert 'href="/section/82"' in rendered
    assert "IT Act s. 66F" in rendered
    assert "[" not in rendered


def test_leading_the_short_name_marker_links() -> None:
    hit = make_hit(
        number="66C",
        slug="it-act-2000",
        section_id=79,
        short_name="IT Act",
    )
    payload = {
        "answer": "Identity theft is punished [The IT Act 2000 s. 66C].",
        "citations": [{"doc": "The IT Act 2000", "section": "66C"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert dropped == 0
    assert 'href="/section/79"' in render_answer_html(answer, citations)
