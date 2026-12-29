from app.answer import (
    ModelOutputError,
    decode_model_json,
    normalize_marker,
    render_answer_html,
    resolve_citation,
    resolved_index,
    section_label,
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


def test_valid_payload_returns_cited_section() -> None:
    hit = make_hit()
    payload = {
        "answer": "The Data Fiduciary must intimate the Board [DPDP Act s. 8].",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert answer.startswith("The Data Fiduciary")
    assert [section.id for section in citations] == [42]
    assert dropped == 0


def test_subsection_marker_resolves_to_parent_section() -> None:
    hit = make_hit()
    payload = {
        "answer": "Intimation is required under subsection 6 [DPDP Act s. 8(6)].",
        "citations": [{"doc": "DPDP Act", "section": "8(6)"}],
        "supported": True,
    }
    supported, _, citations, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert citations[0].number == "8"
    assert dropped == 0


def test_section_number_spacing_tolerant() -> None:
    hit = make_hit()
    payload = {
        "answer": "The Board must be intimated [DPDP Act s. 66 C].",
        "citations": [{"doc": "DPDP Act", "section": "66C"}],
        "supported": True,
    }
    hit66 = make_hit(number="66C", section_id=66)
    supported, _, citations, dropped = validate_payload(payload, [hit66])
    assert supported is True
    assert dropped == 0


def test_case_insensitive_document_in_marker() -> None:
    hit = make_hit()
    payload = {
        "answer": "Notify the Board [dpdp act s. 8].",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    supported, _, _, dropped = validate_payload(payload, [hit])
    assert supported is True
    assert dropped == 0


def test_citation_not_retrieved_is_dropped() -> None:
    hit = make_hit(number="8", section_id=42)
    payload = {
        "answer": "A fabricated citation [DPDP Act s. 99].",
        "citations": [{"doc": "DPDP Act", "section": "99"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is False
    assert answer == ""
    assert citations == []
    assert dropped == 1


def test_section_exists_but_not_retrieved_is_dropped() -> None:
    hit8 = make_hit(number="8", section_id=42)
    hit9 = make_hit(number="9", slug="dpdp-act-2023", section_id=43)
    payload = {
        "answer": "The Board must be intimated [DPDP Act s. 9].",
        "citations": [{"doc": "DPDP Act", "section": "9"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit8])
    assert supported is False
    assert answer == ""
    assert citations == []
    assert dropped == 1


def test_marker_only_answer_is_rejected() -> None:
    hit = make_hit()
    payload = {
        "answer": "[DPDP Act s. 8]",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    try:
        validate_payload(payload, [make_hit()])
    except ModelOutputError as error:
        assert "substantive" in str(error)
    else:
        raise AssertionError("marker-only answer was accepted")


def test_citation_without_marker_is_dropped_refusal() -> None:
    hit = make_hit()
    payload = {
        "answer": "The Board must be intimated.",
        "citations": [{"doc": "DPDP Act", "section": "8"}],
        "supported": True,
    }
    supported, answer, citations, dropped = validate_payload(payload, [hit])
    assert supported is False
    assert answer == ""
    assert citations == []
    assert dropped == 1


def test_citation_without_marker_is_dropped() -> None:
    hit = make_hit()
    payload = {
        "answer": "The Board must be intimated [DPDP Act s. 8].",
        "citations": [
            {"doc": "DPDP Act", "section": "8"},
            {"doc": "DPDP Act", "section": "9"},
        ],
        "supported": True,
    }
    hit8 = make_hit(number="8", section_id=42)
    hit9 = make_hit(number="9", slug="dpdp-act-2023", section_id=43)
    supported, answer, citations, dropped = validate_payload(
        payload, [hit8, hit9]
    )
    assert supported is True
    assert [c.id for c in citations] == [42]
    assert dropped == 1  # s. 9 cited but never marked in the text


def test_unsupported_payload_is_a_refusal() -> None:
    payload = {
        "answer": "GDPR fines are issued by the Irish DPC.",
        "citations": [{"doc": "GDPR", "section": "83"}],
        "supported": False,
    }
    supported, answer, citations, dropped = validate_payload(payload, [make_hit()])
    assert supported is False
    assert answer == ""
    assert citations == []


def test_supported_flag_must_be_boolean() -> None:
    payload = {"answer": "x", "citations": [], "supported": "yes"}
    try:
        validate_payload(payload, [make_hit()])
    except ModelOutputError as error:
        assert "true or false" in str(error)
    else:
        raise AssertionError("string supported flag was accepted")


def test_fenced_json_is_decoded() -> None:
    payload = decode_model_json(
        '```json\n{"answer": "", "citations": [], "supported": false}\n```'
    )
    assert payload["supported"] is False


def test_render_escapes_html_and_links_citations() -> None:
    hit = make_hit()
    rendered = render_answer_html(
        "Intimate the Board [DPDP Act s. 8]. <script>alert(1)</script>",
        [hit.section],
    )
    assert '<a class="citation" href="/section/42">DPDP Act s. 8</a>' in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>" not in rendered


def test_normalize_marker() -> None:
    assert normalize_marker("DPDP Act s. 8") == ("dpdp act", "8")
    assert normalize_marker("IT Act s. 66 C") == ("it act", "66c")
    assert normalize_marker("DPDP Rules r. 7") == ("dpdp rules", "7")
    assert normalize_marker("dpdp act s. 8(6)") == ("dpdp act", "8")


def test_resolve_citation_unknown_document() -> None:
    hit = make_hit()
    allowed = resolved_index([hit])
    assert resolve_citation("other-doc", "8", allowed) is None


def test_section_label_format() -> None:
    hit = make_hit(doc_type="act", short_name="IT Act", number="66C")
    assert section_label(hit.section) == "IT Act s. 66C"
    hit2 = make_hit(doc_type="rules", short_name="DPDP Rules", number="7")
    assert section_label(hit2.section) == "DPDP Rules r. 7"
