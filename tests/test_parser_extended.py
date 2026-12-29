"""Extended parser tests: chapter titles, OCR artifacts, schedules, edge cases."""

from app.parser import (
    CHAPTER_START,
    SECTION_START,
    find_suspicious_gaps,
    parse_pdf,
    parse_text,
)


def test_chapter_title_with_ocr_letter_between_chapter_and_number() -> None:
    """CHAPTERa IV (OCR artifact) should still be recognised as a chapter."""
    match = CHAPTER_START.match("CHAPTERa IV")
    assert match is not None
    assert match.group("number") == "IV"


def test_chapter_title_with_bracket_prefix() -> None:
    assert CHAPTER_START.match("[CHAPTER XII") is not None
    assert CHAPTER_START.match("2[CHAPTER XII") is not None


def test_chapter_title_with_lettered_suffix() -> None:
    assert CHAPTER_START.match("CHAPTER XIIA") is not None
    assert CHAPTER_START.match("CHAPTER XIIA") is not None


def test_chapter_title_with_decimal_number() -> None:
    assert CHAPTER_START.match("CHAPTER 1") is not None


def test_chapter_title_rejects_body_line() -> None:
    assert CHAPTER_START.match("3. Authentication of electronic records.") is None
    assert CHAPTER_START.match("CHAPTER II: DIGITAL SIGNATURE") is None


def test_section_start_with_bracket_prefix() -> None:
    assert SECTION_START.match("3[43A. Compensation for failure") is not None
    assert SECTION_START.match("66C. Punishment for identity theft") is not None


def test_section_start_rejects_subsection_line() -> None:
    assert SECTION_START.match("(1) The Board shall intimate") is None


def test_find_suspicious_gaps_single_section() -> None:
    assert find_suspicious_gaps(["1"]) == []


def test_find_suspicious_gaps_no_gap_with_lettered() -> None:
    assert find_suspicious_gaps(["1", "2", "3A", "4", "5"]) == []


def test_find_suspicious_gaps_with_lettered_and_missing() -> None:
    assert find_suspicious_gaps(["1", "2", "3A", "4", "6"]) == [
        "4 -> 6 (missing 5)"
    ]


def test_find_suspicious_gaps_multiple_gaps() -> None:
    assert find_suspicious_gaps(["1", "3", "7"]) == [
        "1 -> 3 (missing 2)",
        "3 -> 7 (missing 4, 5, 6)",
    ]


def test_find_suspicious_gaps_lettered_section_not_a_gap() -> None:
    assert find_suspicious_gaps(["43", "43A", "44"]) == []


def test_section_not_swallowed_as_chapter_title() -> None:
    """When CHAPTER II is immediately followed by a section line (no title),
    the section must not be consumed as a chapter title."""
    result = parse_text(
        "CHAPTER II\n"
        "3. Authentication of electronic records.–Subject to this section.\n"
        "4. Legal recognition.–Where any law provides.\n"
    )
    numbers = {s.number for s in result.sections}
    assert numbers == {"3", "4"}
    by_number = {s.number: s for s in result.sections}
    assert by_number["3"].parent == "Chapter II"
    assert by_number["4"].parent == "Chapter II"


def test_section_not_swallowed_as_chapter_title_with_title() -> None:
    """Normal chapter with title on its own line still works."""
    result = parse_text(
        "CHAPTER II\nDIGITAL SIGNATURE AND ELECTRONIC SIGNATURE\n"
        "3. Authentication of electronic records.–Subject to this section.\n"
    )
    by_number = {s.number: s for s in result.sections}
    assert by_number["3"].parent == "Chapter II: DIGITAL SIGNATURE AND ELECTRONIC SIGNATURE"


def test_chapter_title_line_consumed_even_if_it_looks_like_section_number() -> None:
    """If the line after CHAPTER is not a section start, it's the title."""
    result = parse_text(
        "CHAPTER II\n"
        "DIGITAL SIGNATURE AND ELECTRONIC SIGNATURE\n"
        "3. Authentication.–Body.\n"
    )
    by_number = {s.number: s for s in result.sections}
    assert by_number["3"].parent == "Chapter II: DIGITAL SIGNATURE AND ELECTRONIC SIGNATURE"


def test_lettered_section_heading_cleaned() -> None:
    result = parse_text(
        "43A. Compensation for failure to protect data.–Where a body corporate is negligent.\n"
    )
    section = result.sections[0]
    assert section.number == "43A"
    assert section.heading == "Compensation for failure to protect data"
    assert section.body.startswith("Where a body corporate")


def test_omitted_section_body_is_retained() -> None:
    result = parse_text(
        "50. Qualifications for appointment.––\n"
        "Omitted by s. 169, ibid. (w.e.f. 26-5-2017).\n"
        "51. Term of office.–Body here.\n"
    )
    by_number = {s.number: s for s in result.sections}
    assert by_number["50"].body.startswith("Omitted by s. 169")
    assert by_number["51"].body == "Body here."


def test_the_schedule_without_number() -> None:
    result = parse_text(
        "THE SCHEDULE\n[See section 1]\nDOCUMENTS\n"
        "1. First document.\n"
    )
    schedules = [s for s in result.sections if s.kind == "schedule"]
    assert len(schedules) == 1
    assert schedules[0].number == "Schedule"
    assert "DOCUMENTS" in schedules[0].body


def test_named_schedule_with_bracket_prefix() -> None:
    result = parse_text(
        "[THE FIRST SCHEDULE]\n[See section 1]\nDOCUMENTS\n"
    )
    schedules = [s for s in result.sections if s.kind == "schedule"]
    assert len(schedules) == 1
    assert schedules[0].number == "First Schedule"


def test_wrapped_heading_joins_until_dash() -> None:
    result = parse_text(
        "70B. Indian Computer Emergency Response Team to serve as national agency for incident\n"
        "response.–(1) The Central Government shall appoint an agency.\n"
    )
    section = result.sections[0]
    assert section.heading == "Indian Computer Emergency Response Team to serve as national agency for incident response"
    assert section.body.startswith("(1) The Central Government")


def test_section_body_preserves_subsections() -> None:
    result = parse_text(
        "8. General obligations.–(1) A Data Fiduciary shall be responsible.\n"
        "(2) A Data Fiduciary may engage a Data Processor.\n"
        "(6) In the event of a breach, intimate the Board.\n"
    )
    section = result.sections[0]
    assert "(1) A Data Fiduciary shall be responsible." in section.body
    assert "(2) A Data Fiduciary may engage a Data Processor." in section.body
    assert "(6) In the event of a breach, intimate the Board." in section.body


def test_empty_body_generates_warning() -> None:
    result = parse_text("5. Short title.–\n")
    assert any("no body text" in w for w in result.warnings)


def test_duplicate_section_numbers_generate_warning() -> None:
    result = parse_text(
        "5. First.–Body one.\n"
        "5. Second.–Body two.\n"
    )
    assert any("duplicate" in w.lower() for w in result.warnings)


def test_parse_text_returns_section_numbers() -> None:
    result = parse_text("1. First.–Body.\n2. Second.–Body.\n")
    assert result.section_numbers == ["1", "2"]


def test_real_pdf_chapter_parents() -> None:
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    it_act = parse_pdf(root / "corpus/raw/IT_Act_2000.pdf", 7, 43)
    by_number = {s.number: s for s in it_act.sections}
    assert by_number["35"].parent == "Chapter VII: ELECTRONIC SIGNATURE CERTIFICATES"
    assert by_number["79"].parent == (
        "Chapter XII: INTERMEDIARIES NOT TO BE LIABLE IN CERTAIN CASES"
    )
    assert by_number["79A"].parent == "Chapter XIIA: EXAMINER OF ELECTRONIC EVIDENCE"
    assert by_number["80"].parent == "Chapter XIII: MISCELLANEOUS"
    assert it_act.suspicious_gaps == []
    assert it_act.warnings == []
