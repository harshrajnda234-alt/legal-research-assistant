"""Turn the official PDFs into clean sections.

The PDFs are human-readable gazette/India Code prints, not machine-friendly
feeds.  This module keeps the parser deliberately line-oriented: statutory
headings start at the left margin, and everything until the next heading is
body text.  Anything that does not fit that shape is reported rather than
silently guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Iterable

import pdfplumber


SECTION_START = re.compile(
    r"^\s*(?:\d{1,2}\s*\[)?\s*\[?\s*(?P<number>\d{1,3}[A-Z]{0,2})\.\s*(?P<rest>.*)$"
)
CHAPTER_START = re.compile(
    r"^\s*(?:\d{1,2}\s*)?\[?\s*CHAPTER[^0-9IVXLC ]*\s*(?P<number>[IVXLC]+[A-Z]?|\d+)\s*\]?\s*$",
    re.IGNORECASE,
)
# Schedule headings are printed in capitals.  Keeping this case-sensitive
# avoids treating a body sentence beginning "First Schedule ..." as a heading.
NAMED_SCHEDULE = re.compile(
    r"^\s*\[?\s*(?:THE\s+)?(?P<name>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH)"
    r"\s+SCHEDULE\.?\]?"
)
THE_SCHEDULE = re.compile(r"^\s*\[?\s*THE\s+SCHEDULE\.?\]?")
STOP_MARKERS = ("STATEMENT OF OBJECTS AND REASONS", "NOTES ON CLAUSES")
FOOTNOTE_START = re.compile(
    r"^\s*\d{1,2}\.\s+(?:"
    r"Ins\.|Subs\.|Omitted|Added|Rep\.|Section\s+\d|"
    r"\d{1,2}(?:st|nd|rd|th)\s+.*(?:vide\s+notification|notification)"
    r")",
    re.IGNORECASE,
)
GAZETTE_HEADER = re.compile(
    r"THE\s+GAZETTE\s+OF\s+INDIA|PART\s+II\s*[—–-]\s*SEC|"
    r"भारत\s+का\s+रा|भाग\s+II|GI/\d|India\s*Code",
    re.IGNORECASE,
)
PAGE_NUMBER = re.compile(r"^\s*\d{1,3}\s*$")
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
WATERMARK_FONTS = ("Helvetica-Bold",)


@dataclass(frozen=True)
class ParsedSection:
    """One citable unit: a section, a rule, or a whole schedule."""

    number: str
    heading: str
    body: str
    parent: str | None
    ordinal: int
    page: int | None = None
    kind: str = "section"


@dataclass
class ParseResult:
    sections: list[ParsedSection]
    section_numbers: list[str]
    schedule_numbers: list[str]
    suspicious_gaps: list[str]
    warnings: list[str]
    pages: tuple[int, int] | None = None

    @property
    def section_count(self) -> int:
        return sum(1 for section in self.sections if section.kind == "section")

    @property
    def schedule_count(self) -> int:
        return sum(1 for section in self.sections if section.kind == "schedule")

    def report(self) -> dict:
        return {
            "pages": list(self.pages) if self.pages else None,
            "section_count": self.section_count,
            "schedule_count": self.schedule_count,
            "section_numbers": self.section_numbers,
            "schedule_numbers": self.schedule_numbers,
            "suspicious_gaps": self.suspicious_gaps,
            "warnings": self.warnings,
        }


@dataclass
class _Pending:
    number: str
    kind: str
    parent: str | None
    page: int | None
    heading_lines: list[str] = field(default_factory=list)
    body_lines: list[str] = field(default_factory=list)
    in_body: bool = False

    def add_line(self, line: str) -> None:
        """Feed one line, moving from the (possibly wrapped) heading to body."""
        if self.in_body:
            self.body_lines.append(line)
            return

        combined = " ".join([*self.heading_lines, line]).strip()
        split = _split_heading(combined)
        if split is not None:
            heading, body = split
            self.heading_lines = [heading]
            self.body_lines = [body] if body else []
            self.in_body = True
        else:
            self.heading_lines.append(line)

    def finish(self, ordinal: int) -> ParsedSection:
        heading = _clean_heading(" ".join(self.heading_lines))
        body = _join_lines(self.body_lines)
        return ParsedSection(
            number=self.number,
            heading=heading,
            body=body,
            parent=self.parent,
            ordinal=ordinal,
            page=self.page,
            kind=self.kind,
        )


def _split_heading(text: str) -> tuple[str, str] | None:
    """Split a heading from its body at a typographic separator."""
    positions = [pos for pos in (text.find("—"), text.find("–"), text.find(".-")) if pos >= 0]
    omitted = text.find(" Omitted by ")
    if omitted >= 0:
        positions.append(omitted)
    if not positions:
        return None
    pos = min(positions)
    if text[pos : pos + 2] == ".-":
        return text[:pos], text[pos + 2 :]
    return text[:pos], text[pos + 1 :]


def _clean_heading(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\d+\[([^\]]*)\]", r"\1", text)
    text = re.sub(r"^\d+\s*\[", "", text)
    text = re.sub(r"^\[", "", text)
    text = re.sub(r"\]$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .;:–—")


def _clean_chapter_title(text: str) -> str:
    """Chapter headings are metadata; strip amendment brackets around titles."""
    text = _clean_heading(text)
    text = re.sub(r"\d*\s*\[", "", text)
    text = text.replace("[", "").replace("]", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .;:–—")


def _join_lines(lines: Iterable[str]) -> str:
    """Join wrapped lines, undoing PDF hyphenation without losing compounds."""
    out = ""
    for raw in lines:
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if not out:
            out = line
        elif out.endswith("-") and line[:1].islower():
            prefix = re.search(r"([A-Za-z]+)-$", out)
            keep_hyphen = prefix and prefix.group(1).lower() in {
                "sub", "co", "e", "non", "self", "pre", "post", "re", "multi",
                "inter", "intra", "anti", "semi", "quasi", "well", "cross",
            }
            out = out[:-1] + ("-" if keep_hyphen else "") + line
        else:
            out += " " + line
    return re.sub(r"\s+", " ", out).strip(" -–—")


def _is_watermark(char: dict) -> bool:
    """The India Code PDF prints a large grey diagonal watermark as text."""
    return (
        char.get("size", 0) > 20
        and any(font in char.get("fontname", "") for font in WATERMARK_FONTS)
        and isinstance(char.get("non_stroking_color"), tuple)
        and 0.35 <= char["non_stroking_color"][0] <= 0.8
    )


def _line_size(chars: list[dict]) -> float:
    sizes = [char["size"] for char in chars if char["text"].strip()]
    return float(sorted(sizes)[len(sizes) // 2]) if sizes else 0.0


def _without_superscript_prefix(text: str, chars: list[dict]) -> str:
    """Drop a footnote marker glued to a section number, e.g. ``266A``."""
    if not text[:1].isdigit() or len(chars) < 2:
        return text
    body_sizes = [char["size"] for char in chars[1:] if char["text"].strip()]
    if body_sizes and chars[0]["size"] < 0.85 * sorted(body_sizes)[len(body_sizes) // 2]:
        return text[1:].lstrip()
    return text


def _page_lines(page: pdfplumber.page.Page) -> list[str]:
    """Extract readable lines, dropping page furniture and footnote blocks."""
    filtered = page.filter(lambda obj: obj.get("object_type") != "char" or not _is_watermark(obj))
    visual = filtered.extract_text_lines()

    # Gazette headers are sometimes split into several glyph runs.  If the
    # header contains Devanagari, everything above the last such run is furniture.
    devanagari_tops = [line["top"] for line in visual if DEVANAGARI.search(line["text"])]
    cutoff = max(devanagari_tops) + 4 if devanagari_tops else -1

    records: list[tuple[str, float, float]] = []
    for line in visual:
        text = re.sub(r"\s+", " ", line["text"]).strip()
        if not text or line["top"] <= cutoff:
            continue
        if GAZETTE_HEADER.search(text) or PAGE_NUMBER.match(text):
            continue
        if DEVANAGARI.search(text):
            continue
        text = _without_superscript_prefix(text, line["chars"])
        records.append((text, line["top"], _line_size(line["chars"])))

    # Editorial footnotes are small type at the bottom of a page.  Their
    # continuation lines may not start with a number, so discard the tail.
    for index, (text, top, size) in enumerate(records):
        foot_of_page = top > page.height * 0.8
        if (FOOTNOTE_START.match(text) and foot_of_page) or (
            foot_of_page and size <= 9.5 and re.match(r"^\d{1,2}\.\s+", text)
        ):
            return [item[0] for item in records[:index]]
    return [item[0] for item in records]


def find_suspicious_gaps(numbers: Iterable[str]) -> list[str]:
    """Report absent top-level integers; lettered sections (43A) are not gaps."""
    bases = sorted({int(re.match(r"\d+", number).group()) for number in numbers})
    gaps: list[str] = []
    for left, right in zip(bases, bases[1:]):
        if right - left > 1:
            missing = ", ".join(str(value) for value in range(left + 1, right))
            gaps.append(f"{left} -> {right} (missing {missing})")
    return gaps


def parse_text(text: str) -> ParseResult:
    """Parse already-extracted text.  Kept separate so tests use real snippets."""
    return parse_lines((line, None) for line in text.splitlines())


def parse_lines(lines: Iterable[tuple[str, int | None]]) -> ParseResult:
    """Parse already-extracted (line, page) pairs.

    ``page`` is the 1-based PDF page the line was extracted from, or ``None``
    when the source is not a PDF (for example a test snippet).
    """
    sections: list[ParsedSection] = []
    pending: _Pending | None = None
    schedule: _Pending | None = None
    chapter: str | None = None
    expect_chapter_title = False
    warnings: list[str] = []
    stopped = False

    def finish_pending() -> None:
        nonlocal pending
        if pending is not None:
            sections.append(pending.finish(len(sections)))
            pending = None

    def finish_schedule() -> None:
        nonlocal schedule
        if schedule is not None:
            schedule.kind = "schedule"
            schedule.parent = "Schedule"
            sections.append(schedule.finish(len(sections)))
            schedule = None

    for raw, page in lines:
        line = raw.strip()
        if not line:
            continue

        upper = line.upper()
        if any(upper.startswith(marker) for marker in STOP_MARKERS):
            finish_pending()
            finish_schedule()
            stopped = True
            break

        named_schedule = NAMED_SCHEDULE.match(line)
        single_schedule = THE_SCHEDULE.match(line)
        if named_schedule or single_schedule:
            finish_pending()
            finish_schedule()
            match = named_schedule or single_schedule
            name = _title_schedule(named_schedule.group("name")) if named_schedule else "Schedule"
            schedule = _Pending(
                number=name, kind="schedule", parent="Schedule", page=page, in_body=True
            )
            remainder = _clean_heading(line[match.end() :])
            if remainder:
                schedule.body_lines.append(remainder)
            continue

        chapter_match = CHAPTER_START.match(line)
        if chapter_match:
            finish_pending()
            finish_schedule()
            chapter = f"Chapter {chapter_match.group('number').upper()}"
            expect_chapter_title = True
            continue

        if schedule is not None:
            schedule.body_lines.append(line)
            continue

        if expect_chapter_title:
            # A line that looks like a section, schedule, or chapter start is
            # not a chapter title; do not consume it, fall through to the
            # normal handlers so the section is not silently swallowed.
            if (
                SECTION_START.match(line)
                or NAMED_SCHEDULE.match(line)
                or THE_SCHEDULE.match(line)
                or CHAPTER_START.match(line)
            ):
                expect_chapter_title = False
            else:
                title = _clean_chapter_title(line)
                chapter = f"{chapter}: {title}" if chapter and title else chapter
                expect_chapter_title = False
                continue

        section_match = SECTION_START.match(line)
        if section_match and not FOOTNOTE_START.match(line):
            finish_pending()
            pending = _Pending(
                number=section_match.group("number").upper(),
                kind="section",
                parent=chapter,
                page=page,
            )
            pending.add_line(section_match.group("rest"))
            continue

        if pending is not None:
            pending.add_line(line)

    if not stopped:
        finish_pending()
        finish_schedule()

    section_sections = [item for item in sections if item.kind == "section"]
    schedules = [item for item in sections if item.kind == "schedule"]
    numbers = [item.number for item in section_sections]

    for item in sections:
        if not item.body:
            warnings.append(f"{item.kind} {item.number} has no body text")
        if not item.heading and item.kind == "section":
            warnings.append(f"{item.kind} {item.number} has no heading")
    duplicates = sorted({number for number in numbers if numbers.count(number) > 1})
    if duplicates:
        warnings.append(f"duplicate section numbers: {', '.join(duplicates)}")

    return ParseResult(
        sections=sections,
        section_numbers=numbers,
        schedule_numbers=[item.number for item in schedules],
        suspicious_gaps=find_suspicious_gaps(numbers),
        warnings=warnings,
    )


def _title_schedule(name: str) -> str:
    return name.title() + " Schedule"


def parse_pdf(path: Path, start_page: int, end_page: int) -> ParseResult:
    """Extract and parse the stated 1-based page range from a PDF."""
    with pdfplumber.open(path) as pdf:
        page_count = len(pdf.pages)
        if not 1 <= start_page <= end_page <= page_count:
            raise ValueError(
                f"{path.name}: page range {start_page}-{end_page} is outside 1-{page_count}"
            )
        lines: list[tuple[str, int]] = []
        for page_number in range(start_page, end_page + 1):
            for line in _page_lines(pdf.pages[page_number - 1]):
                lines.append((line, page_number))
    result = parse_lines(lines)
    result.pages = (start_page, end_page)
    return result
