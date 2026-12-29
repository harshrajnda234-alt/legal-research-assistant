"""Day 2 Step 3: answer pipeline tests with a FAKE LLM client (no network).

Patches app.answer._call_model_raw so no model endpoint is needed.  Covers:
valid answer, invented section, corpus section that was not retrieved,
sub-section reference, bad JSON (retry then refusal), JSON in code fences,
and all citations dropped.
Also covers the grounding check: unrelated statute, retrieved but irrelevant
section, and normal in-scope answer that must still pass.
"""

from pathlib import Path

from app.answer import (
    ModelOutputError,
    ModelUnavailable,
    answer_question,
    REFUSAL_MODEL_ERROR,
    REFUSAL_NO_VALID_CITATION,
    REFUSAL_LOW_SCORE,
    REFUSAL_UNGROUNDED,
)
from app.db import init_db
from app.retrieval import Retriever, SearchHit, SectionRecord
from app.answer import decode_model_json
from app.settings import (
    AppSettings, EmbeddingSettings, LLMSettings, RetrievalSettings,
)


def _section(number="8", slug="dpdp-act-2023", section_id=42,
             doc_type="act", short_name="DPDP Act") -> SectionRecord:
    return SectionRecord(
        id=section_id, document_id=2, document_slug=slug,
        document_title="The Digital Personal Data Protection Act, 2023",
        short_name=short_name, doc_type=doc_type, number=number,
        heading="General obligations of Data Fiduciary",
        body="In the event of a personal data breach, the Data Fiduciary shall intimate the Board.",
        parent="Chapter II: OBLIGATIONS OF DATA FIDUCIARY", kind="section",
    )


def _library_sections() -> dict[int, SectionRecord]:
    """All documents known to the library, keyed by section id."""
    return {
        1: SectionRecord(
            id=1, document_id=1, document_slug="it-act-2000",
            document_title="The Information Technology Act, 2000",
            short_name="IT Act", doc_type="act", number="1",
            heading="Short title, extent, commencement and application",
            body="This Act may be called the Information Technology Act, 2000.",
            parent=None, kind="section",
        ),
        2: SectionRecord(
            id=2, document_id=2, document_slug="dpdp-act-2023",
            document_title="The Digital Personal Data Protection Act, 2023",
            short_name="DPDP Act", doc_type="act", number="8",
            heading="General obligations of Data Fiduciary",
            body="In the event of a personal data breach, the Data Fiduciary shall intimate the Board.",
            parent=None, kind="section",
        ),
        3: SectionRecord(
            id=3, document_id=3, document_slug="spdi-rules-2011",
            document_title="The Information Technology (Reasonable Security Practices and Procedures and Sensitive Personal Data or Information) Rules, 2011",
            short_name="SPDI Rules", doc_type="rules", number="8",
            heading="Reasonable security practices and procedures",
            body="A body corporate shall implement reasonable security practices.",
            parent=None, kind="section",
        ),
        4: SectionRecord(
            id=4, document_id=4, document_slug="dpdp-rules-2025",
            document_title="The Digital Personal Data Protection Rules, 2025",
            short_name="DPDP Rules", doc_type="rules", number="7",
            heading="Intimation of personal data breach",
            body="In the event of a personal data breach, the Data Fiduciary shall intimate the Board and each affected Data Principal.",
            parent=None, kind="section",
        ),
    }


def _hit(section=None, score=0.99, similarity=0.81) -> SearchHit:
    section = section or _section()
    return SearchHit(
        section=section, score=score, similarity=similarity,
        bm25_score=8.3, embedding_rank=1, bm25_rank=1,
    )


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        project_root=Path("."), database=tmp_path / "test.db",
        reports_dir=tmp_path / "reports", registry=Path("corpus/documents.yaml"),
        host="127.0.0.1", port=8000,
        embeddings=EmbeddingSettings(model="x", batch_size=1, chunk_tokens=400, chars_per_token=4),
        llm=LLMSettings(base_url="http://x", api_key="k", model="m",
                        temperature=0, timeout_seconds=10),
        retrieval=RetrievalSettings(top_k=5, candidate_k=30, rrf_k=60,
                                    min_score=0.75, min_similarity=0.70),
    )


class FakeRetriever:
    def __init__(self, hits, sections=None):
        self.hits = hits
        self.sections = sections or {}

    def search(self, question):
        return self.hits


def _run(question, hits, first, tmp_path, second=None, sections=None):
    settings = _settings(tmp_path)
    connection = init_db(settings.database)
    retriever = FakeRetriever(hits, sections=sections)
    from app import answer as answer_module

    original = answer_module._call_model_raw
    calls = {"n": 0}

    def fake_raw(question, hits, settings, extra=None):
        calls["n"] += 1
        if calls["n"] == 1:
            if isinstance(first, type) and issubclass(first, Exception):
                raise first("boom")
            payload = first
            if isinstance(payload, str):
                payload = decode_model_json(payload)
            return payload
        if second is not None:
            if isinstance(second, BaseException):
                raise second
            payload = second
            if isinstance(payload, str):
                payload = decode_model_json(payload)
            return payload
        raise ModelOutputError("no second payload provided")

    answer_module._call_model_raw = fake_raw
    try:
        result = answer_question(question, retriever, settings, connection)
    finally:
        answer_module._call_model_raw = original
        connection.close()
    return result, calls["n"]


def _model_payload(answer, citations, supported=True):
    return {"answer": answer, "citations": citations, "supported": supported}


def test_valid_answer(tmp_path):
    hit = _hit()
    result, calls = _run(
        "What are the obligations?", [hit],
        _model_payload("The Board must be intimated [DPDP Act s. 8].",
                       [{"doc": "DPDP Act", "section": "8"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.refusal_code is None
    assert [c.id for c in result.citations] == [42]
    assert result.dropped_citations == 0
    assert calls == 1


def test_invented_section_is_refused(tmp_path):
    hit = _section(number="8", section_id=42)
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("There is a fine [DPDP Act s. 99].",
                       [{"doc": "DPDP Act", "section": "99"}]),
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_NO_VALID_CITATION
    assert result.citations == []
    assert result.dropped_citations == 1
def test_section_not_retrieved_is_refused(tmp_path):
    retrieved = _section(number="8", section_id=42)
    not_retrieved = _section(number="9", section_id=43)
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(retrieved)],
        _model_payload("See [DPDP Act s. 9].", [{"doc": "DPDP Act", "section": "9"}]),
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_NO_VALID_CITATION
    assert result.dropped_citations == 1


def test_subsection_reference_resolves_to_parent(tmp_path):
    hit = _section(number="8", section_id=42)
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See subsection [DPDP Act s. 8(6)].",
                       [{"doc": "DPDP Act", "section": "8(6)"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "8"
    assert result.dropped_citations == 0


def test_bad_json_retried_then_refused(tmp_path):
    hit = _section(number="8", section_id=42)
    result, calls = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        ModelOutputError,
        tmp_path,
        second=ModelOutputError("still bad"),
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_MODEL_ERROR
    assert calls == 2  # original + one retry


def test_bad_json_retried_then_valid(tmp_path):
    hit = _section(number="8", section_id=42)
    valid = _model_payload("The Board must be intimated [DPDP Act s. 8].",
                           [{"doc": "DPDP Act", "section": "8"}])
    result, calls = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        ModelOutputError,
        tmp_path,
        second=valid,
    )
    assert result.supported is True
    assert result.citations[0].number == "8"
    assert calls == 2


def test_json_in_code_fences(tmp_path):
    hit = _section(number="8", section_id=42)
    fenced = '```json\n{"answer": "The Board [DPDP Act s. 8].", "citations": [{"doc": "DPDP Act", "section": "8"}], "supported": true}\n```'
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        fenced,
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "8"


def test_all_citations_dropped_is_refusal(tmp_path):
    hit8 = _section(number="8", section_id=42)
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit8)],
        _model_payload("See [DPDP Act s. 99] and [DPDP Act s. 7].",
                       [{"doc": "DPDP Act", "section": "99"},
                        {"doc": "DPDP Act", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_NO_VALID_CITATION
    assert result.citations == []
    assert result.dropped_citations == 2


def test_citation_marked_but_section_not_retrieved_is_dropped(tmp_path):
    hit8 = _section(number="8", section_id=42)
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit8)],
        _model_payload("See [DPDP Act s. 8] and [DPDP Act s. 9].",
                       [{"doc": "DPDP Act", "section": "8"},
                        {"doc": "DPDP Act", "section": "9"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.dropped_citations == 1
    assert result.citations[0].number == "8"


def test_model_unavailable_is_refused(tmp_path):
    hit = _section(number="8", section_id=42)
    result, calls = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        ModelUnavailable,
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_MODEL_ERROR
    assert calls == 1


def test_low_score_refusal(tmp_path):
    hit = _section(number="8", section_id=42)
    settings = _settings(tmp_path)
    connection = init_db(settings.database)
    retriever = FakeRetriever([_hit(hit, score=0.5, similarity=0.5)])
    result = answer_question("What must a data fiduciary do on a personal data breach?", retriever, settings, connection)
    assert result.supported is False
    assert result.refusal_code == REFUSAL_LOW_SCORE
    connection.close()


def _rules_section(number="7", section_id=189) -> SectionRecord:
    return _section(
        number=number, slug="dpdp-rules-2025", section_id=section_id,
        doc_type="rules", short_name="DPDP Rules",
    )


def test_document_name_case_insensitive(tmp_path):
    hit = _rules_section()
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [dpdp rules s. 7].",
                       [{"doc": "dpdp rules", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


def test_document_name_slug_accepted(tmp_path):
    hit = _rules_section()
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [dpdp-rules-2025 r. 7].",
                       [{"doc": "dpdp-rules-2025", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


def test_document_name_with_year_accepted(tmp_path):
    hit = _rules_section()
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [DPDP Rules 2025 r. 7].",
                       [{"doc": "DPDP Rules 2025", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


def test_marker_r_dot_vs_s_dot(tmp_path):
    hit = _rules_section()
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [DPDP Rules s. 7].",
                       [{"doc": "DPDP Rules", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


def test_document_name_spacing_tolerant(tmp_path):
    hit = _rules_section()
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [DPDP  Rules r. 7].",
                       [{"doc": "DPDP  Rules", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


def test_section_number_spacing_tolerant(tmp_path):
    hit = _rules_section()
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [DPDP Rules r. 7 ].",
                       [{"doc": "DPDP Rules", "section": " 7 "}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


def test_document_name_not_in_retrieved_still_refused(tmp_path):
    """Alias tolerance must never accept a section that was not retrieved."""
    hit = _section(number="8", section_id=42)  # DPDP Act s. 8
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?", [_hit(hit)],
        _model_payload("See [DPDP Rules r. 7].",
                       [{"doc": "DPDP Rules", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_NO_VALID_CITATION
    assert result.citations == []
    assert result.dropped_citations == 1


# ---- Grounding check tests ----


def _it_act_section(number="66C", section_id=79) -> SectionRecord:
    return SectionRecord(
        id=section_id, document_id=1, document_slug="it-act-2000",
        document_title="The Information Technology Act, 2000",
        short_name="IT Act", doc_type="act", number=number,
        heading="Punishment for identity theft",
        body="Whoever dishonestly or fraudulently makes use of the electronic "
             "signature, password or any other unique identification feature of "
             "any other person shall be punished with imprisonment of either "
             "description for a term which may extend to three years and shall "
             "also be liable to fine which may extend to one lakh rupees.",
        parent=None, kind="section",
    )


def _it_act_69a() -> SectionRecord:
    return SectionRecord(
        id=137, document_id=1, document_slug="it-act-2000",
        document_title="The Information Technology Act, 2000",
        short_name="IT Act", doc_type="act", number="69A",
        heading="Power to issue directions for blocking public access",
        body="Where the Central Government is satisfied that it is necessary "
             "in the interest of sovereignty and integrity of India, it may "
             "direct any agency or intermediary to block access by the public.",
        parent=None, kind="section",
    )


def _dpdp_rules_r7() -> SectionRecord:
    return SectionRecord(
        id=189, document_id=3, document_slug="dpdp-rules-2025",
        document_title="The Digital Personal Data Protection Rules, 2025",
        short_name="DPDP Rules", doc_type="rules", number="7",
        heading="Intimation of personal data breach",
        body="In the event of a personal data breach, the Data Fiduciary "
             "shall intimate the Board and each affected Data Principal.",
        parent=None, kind="section",
    )


def test_unrelated_statute_is_refused_ungrounded(tmp_path):
    """Question about Income Tax Act, cited IT Act s. 66C (no word overlap)."""
    hit = _hit(_it_act_section())
    result, _ = _run(
        "What is the penalty for tax evasion under the Income Tax Act?",
        [hit],
        _model_payload("The penalty is imprisonment [IT Act s. 66C].",
                       [{"doc": "IT Act", "section": "66C"}]),
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_UNGROUNDED
    assert result.citations == []


def test_retrieved_but_irrelevant_section_is_refused_ungrounded(tmp_path):
    """Question about data breach, cited IT Act s. 69A (no word overlap)."""
    hit = _hit(_it_act_69a())
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?",
        [hit],
        _model_payload("The government may block access [IT Act s. 69A].",
                       [{"doc": "IT Act", "section": "69A"}]),
        tmp_path,
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_UNGROUNDED
    assert result.citations == []


def test_normal_in_scope_answer_still_passes(tmp_path):
    """Question about data breach, cited DPDP Rules r. 7 (word overlap)."""
    hit = _hit(_dpdp_rules_r7())
    result, _ = _run(
        "What must a data fiduciary do on a personal data breach?",
        [hit],
        _model_payload("Intimate the Board [DPDP Rules r. 7].",
                       [{"doc": "DPDP Rules", "section": "7"}]),
        tmp_path,
    )
    assert result.supported is True
    assert result.refusal_code is None
    assert result.citations[0].number == "7"
    assert result.dropped_citations == 0


# ---- Named-statute and grounding tests ----


def test_income_tax_act_not_in_library_is_refused_ungrounded(tmp_path):
    """Question names Income Tax Act which is not in the library."""
    hit = _hit(_dpdp_rules_r7())
    result, _ = _run(
        "What is the penalty for tax evasion under the Income Tax Act?",
        [hit],
        _model_payload("The penalty is under IT Act s. 28.",
                       [{"doc": "IT Act", "section": "28"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_UNGROUNDED
    assert "income tax act" in (result.refusal_reason or "").lower()
    assert result.citations == []


def test_indian_penal_code_not_in_library_is_refused_ungrounded(tmp_path):
    """Question names Indian Penal Code which is not in the library."""
    hit = _hit(_dpdp_rules_r7())
    result, _ = _run(
        "What is the punishment for murder under the Indian Penal Code?",
        [hit],
        _model_payload("Murder is punished under IPC s. 302.",
                       [{"doc": "IPC", "section": "302"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_UNGROUNDED
    assert "indian penal code" in (result.refusal_reason or "").lower()


def test_gdpr_not_in_library_is_refused_ungrounded(tmp_path):
    """Question names GDPR which is not in the library."""
    hit = _hit(_dpdp_rules_r7())
    result, _ = _run(
        "What is the GDPR fine for Google?",
        [hit],
        _model_payload("GDPR fines can be very high.",
                       [{"doc": "GDPR", "section": "83"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_UNGROUNDED
    assert "gdpr" in (result.refusal_reason or "").lower()


def test_companies_act_not_in_library_is_refused_ungrounded(tmp_path):
    """Question names Companies Act which is not in the library."""
    hit = _hit(_dpdp_rules_r7())
    result, _ = _run(
        "What are the penalties under the Companies Act for late filing?",
        [hit],
        _model_payload("Penalties under Companies Act s. 448.",
                       [{"doc": "Companies Act", "section": "448"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is False
    assert result.refusal_code == REFUSAL_UNGROUNDED
    assert "companies act" in (result.refusal_reason or "").lower()


def test_it_act_named_in_question_still_passes(tmp_path):
    """Question names IT Act which IS in the library — must not be refused."""
    hit = _hit(_it_act_section())
    result, _ = _run(
        "What is the punishment for identity theft under the IT Act?",
        [hit],
        _model_payload("Imprisonment up to three years and fine up to one lakh rupees [IT Act s. 66C].",
                       [{"doc": "IT Act", "section": "66C"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is True
    assert result.refusal_code is None
    assert result.citations[0].number == "66C"


def test_dpdp_act_named_in_question_still_passes(tmp_path):
    """Question names DPDP Act which IS in the library — must not be refused."""
    hit = _hit(_section(number="8", section_id=42))
    result, _ = _run(
        "What are the general obligations of a data fiduciary under the DPDP Act?",
        [hit],
        _model_payload("Take appropriate security safeguards [DPDP Act s. 8].",
                       [{"doc": "DPDP Act", "section": "8"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is True
    assert result.refusal_code is None
    assert result.citations[0].number == "8"


def test_spdi_rules_named_in_question_still_passes(tmp_path):
    """Question names SPDI Rules which IS in the library — must not be refused."""
    spdi = SectionRecord(
        id=3, document_id=3, document_slug="spdi-rules-2011",
        document_title="The Information Technology (Reasonable Security Practices and Procedures and Sensitive Personal Data or Information) Rules, 2011",
        short_name="SPDI Rules", doc_type="rules", number="8",
        heading="Reasonable security practices and procedures",
        body="A body corporate shall implement reasonable security practices and procedures for protecting sensitive personal data or information.",
        parent=None, kind="section",
    )
    hit = _hit(spdi)
    result, _ = _run(
        "What are the reasonable security practices under the SPDI Rules?",
        [hit],
        _model_payload("Implement reasonable security practices [SPDI Rules r. 8].",
                       [{"doc": "SPDI Rules", "section": "8"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is True
    assert result.refusal_code is None
    assert result.citations[0].number == "8"


def test_information_technology_act_2000_full_title_still_passes(tmp_path):
    """Question uses full title 'Information Technology Act 2000' which IS in the library."""
    hit = _hit(_it_act_section())
    result, _ = _run(
        "What is the punishment for identity theft under the Information Technology Act 2000?",
        [hit],
        _model_payload("Imprisonment up to three years [IT Act s. 66C].",
                       [{"doc": "IT Act", "section": "66C"}]),
        tmp_path,
        sections=_library_sections(),
    )
    assert result.supported is True
    assert result.refusal_code is None
    assert result.citations[0].number == "66C"


def test_boilerplate_words_do_not_count_toward_overlap(tmp_path):
    """Question with only boilerplate + one real word vs section with no overlap."""
    hit = _hit(_dpdp_rules_r7())
    result, _ = _run(
        "What is the penalty under the Act?",
        [hit],
        _model_payload("The penalty is under the Act [DPDP Rules r. 7].",
                       [{"doc": "DPDP Rules", "section": "7"}]),
        tmp_path,
        sections=_library_sections(),
    )
    # "penalty" is boilerplate, "act" is boilerplate → question has 0 remaining
    # content words, so grounding check passes trivially
    assert result.supported is True
    assert result.refusal_code is None
