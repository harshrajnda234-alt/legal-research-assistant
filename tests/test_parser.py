from pathlib import Path

from app.parser import find_suspicious_gaps, parse_lines, parse_pdf, parse_text


def test_lettered_section_and_omitted_text() -> None:
    result = parse_text(
        "66A. [Punishment for sending offensive messages through communication service, etc.]–\n"
        "Omitted by the Jan Vishwas (Amendment of Provisions) Act, 2023 (18 of 2023), s. 2 and Schedule.\n"
        "66B. Punishment for dishonestly receiving stolen computer resource or communication device.–\n"
        "Whoever dishonestly receives or retains any stolen computer resource knowing it to be stolen.\n"
    )
    assert result.section_numbers == ["66A", "66B"]
    first = result.sections[0]
    assert first.number == "66A"
    assert first.heading == "Punishment for sending offensive messages through communication service, etc"
    assert first.body.startswith("Omitted by the Jan Vishwas")


def test_amendment_bracket_before_section_number() -> None:
    result = parse_text(
        "3[43A. Compensation for failure to protect data.–Where a body corporate, possessing, dealing\n"
        "or handling any sensitive personal data or information in a computer resource which it owns,\n"
        "controls or operates, is negligent in implementing reasonable security practices, it shall be liable.\n"
    )
    section = result.sections[0]
    assert section.number == "43A"
    assert section.heading == "Compensation for failure to protect data"
    assert section.body.startswith("Where a body corporate")


def test_wrapped_heading_finishes_at_dash() -> None:
    result = parse_text(
        "70B. Indian Computer Emergency Response Team to serve as national agency for incident\n"
        "response.–(1) The Central Government shall, by notification in the Official Gazette, appoint an agency.\n"
        "(2) The agency shall be called the Indian Computer Emergency Response Team.\n"
    )
    section = result.sections[0]
    assert section.heading.endswith("incident response")
    assert section.body.startswith("(1) The Central Government")
    assert "(2) The agency shall be called" in section.body


def test_wrapped_heading_until_next_section() -> None:
    result = parse_text(
        "8. General obligations of Data Fiduciary.–(1) A Data Fiduciary shall be responsible.\n"
        "(2) A Data Fiduciary may engage a Data Processor only under a valid contract.\n"
        "(6) In the event of a personal data breach, the Data Fiduciary shall intimate the Board.\n"
        "9. Notice.–Every request for consent shall be accompanied by a notice.\n"
    )
    assert result.section_numbers == ["8", "9"]
    assert result.sections[0].heading == "General obligations of Data Fiduciary"
    assert "In the event of a personal data breach" in result.sections[0].body
    assert result.sections[1].body.startswith("Every request for consent")


def test_chapter_and_schedule_parents() -> None:
    result = parse_text(
        "CHAPTER II\nDIGITAL SIGNATURE AND ELECTRONIC SIGNATURE\n"
        "3. Authentication of electronic records.–Subject to the provisions of this section.\n"
        "CHAPTER III\nELECTRONIC GOVERNANCE\n"
        "4. Legal recognition of electronic records.–Where any law provides.\n"
        "THE FIRST SCHEDULE\n[See section 1]\nDOCUMENTS\n"
    )
    parents = {section.number: section.parent for section in result.sections}
    assert parents["3"] == "Chapter II: DIGITAL SIGNATURE AND ELECTRONIC SIGNATURE"
    assert parents["4"] == "Chapter III: ELECTRONIC GOVERNANCE"
    assert result.schedule_numbers == ["First Schedule"]
    assert result.sections[-1].kind == "schedule"


def test_chapter_heading_after_amendment_bracket_and_with_suffix() -> None:
    result = parse_text(
        "78. Power to investigate offences.–Notwithstanding anything.\n"
        "[CHAPTER XII\n"
        "INTERMEDIARIES NOT TO BE LIABLE IN CERTAIN CASES\n"
        "79. Exemption from liability of intermediary in certain cases.–An intermediary shall not be liable.\n"
        "CHAPTER XIIA\n"
        "EXAMINER OF ELECTRONIC EVIDENCE\n"
        "79A. Central Government to notify Examiner of Electronic Evidence.–The Central Government may.\n"
        "CHAPTER XIII\n"
        "MISCELLANEOUS\n"
        "80. Power of police officer and other officers to enter, search, etc.–Notwithstanding anything.\n"
    )
    parents = {section.number: section.parent for section in result.sections}
    assert parents["79"] == "Chapter XII: INTERMEDIARIES NOT TO BE LIABLE IN CERTAIN CASES"
    assert parents["79A"] == "Chapter XIIA: EXAMINER OF ELECTRONIC EVIDENCE"
    assert parents["80"] == "Chapter XIII: MISCELLANEOUS"
    assert "CHAPTER" not in result.sections[0].body
    assert "CHAPTER" not in result.sections[1].body


def test_chapter_title_with_amendment_brackets() -> None:
    result = parse_text(
        "CHAPTER VII\n"
        "[ELECTRONIC SIGNATURE] CERTIFICATES\n"
        "35. Certifying authority to issue Electronic Signature Certificate.–The authority may.\n"
    )
    assert result.sections[0].parent == "Chapter VII: ELECTRONIC SIGNATURE CERTIFICATES"


def test_numeric_gap_detection_ignores_lettered_sections() -> None:
    assert find_suspicious_gaps(["1", "2", "3A", "4", "6"]) == [
        "4 -> 6 (missing 5)"
    ]
    assert find_suspicious_gaps(["1", "2", "3A", "4", "5"]) == []


def test_section_page_is_recorded() -> None:
    result = parse_lines(
        [
            ("3. Authentication of electronic records.–Subject to this section.", 7),
            ("4. Legal recognition of electronic records.–Where any law provides.", 8),
        ]
    )
    by_number = {section.number: section for section in result.sections}
    assert by_number["3"].page == 7
    assert by_number["4"].page == 8


def test_parse_text_keeps_pages_none() -> None:
    result = parse_text("3. Authentication.–Body.\n")
    assert result.sections[0].page is None


def test_wrapped_words_and_compounds() -> None:
    result = parse_text(
        "5. Collection of information.–A body corporate collecting information shall ensure that the\n"
        "instru-\n"
        "ment used is valid and the co-\n"
        "operative society is informed.\n"
    )
    body = result.sections[0].body
    assert "instrument used" in body
    assert "co-operative society" in body


def test_rule_heading_without_space_after_number() -> None:
    result = parse_text(
        "17.Appointment of Chairperson and other Members.–The Central Government shall appoint.\n"
    )
    section = result.sections[0]
    assert section.number == "17"
    assert section.heading == "Appointment of Chairperson and other Members"
    assert section.body.startswith("The Central Government shall appoint")


def test_mentions_of_section_numbers_without_period_are_not_headings() -> None:
    result = parse_text(
        "7. Intimation of personal data breach.–The Board shall be intimated.\n"
        "The notice under section 8 shall be given without delay.\n"
    )
    assert result.section_numbers == ["7"]
    assert "section 8 shall" in result.sections[0].body


def test_real_pdf_regression() -> None:
    root = Path(__file__).resolve().parent.parent
    it_act = parse_pdf(root / "corpus/raw/IT_Act_2000.pdf", 7, 43)
    assert it_act.section_count == 125
    assert it_act.suspicious_gaps == []
    identity = next(section for section in it_act.sections if section.number == "66C")
    assert identity.heading == "Punishment for identity theft"
    assert "unique identification feature" in identity.body.lower()

    by_number = {section.number: section for section in it_act.sections}
    assert by_number["35"].parent == "Chapter VII: ELECTRONIC SIGNATURE CERTIFICATES"
    assert by_number["78"].body.endswith("offence under this Act.")
    assert by_number["79"].parent == (
        "Chapter XII: INTERMEDIARIES NOT TO BE LIABLE IN CERTAIN CASES"
    )
    assert by_number["79"].body.endswith("in his capacity as an intermediary.")
    assert by_number["79A"].parent == "Chapter XIIA: EXAMINER OF ELECTRONIC EVIDENCE"

    dpdp = parse_pdf(root / "corpus/raw/DPDP_Act_2023.pdf", 5, 24)
    assert dpdp.section_count == 44
    breach = next(section for section in dpdp.sections if section.number == "8")
    assert "personal data breach" in breach.body
    penalties = next(section for section in dpdp.sections if section.number == "33")
    assert penalties.heading == "Penalties"
