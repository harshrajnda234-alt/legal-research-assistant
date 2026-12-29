"""Day 2 Step 0: parser audit — section counts, gaps, and pre-range pages.

Reads the parse reports in corpus/reports/ and re-parses pages outside the
registered ranges to check nothing operative was skipped.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.parser import parse_pdf

REPORTS = Path("corpus/reports")
ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    print("== Section counts and suspicious gaps from parse reports ==")
    for report_path in sorted(REPORTS.glob("*.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print(
            f"{report['slug']:20s} pages {report['pages'][0]}-{report['pages'][1]}: "
            f"{report['section_count']} sections, {report['schedule_count']} schedules, "
            f"{len(report['suspicious_gaps'])} gaps, {len(report['warnings'])} warnings"
        )
        if report["suspicious_gaps"]:
            for gap in report["suspicious_gaps"]:
                print(f"    GAP: {gap}")

    # DPDP Rules 2025: the English text is registered at pages 24-41.  Check
    # pages 1-23 (bilingual front matter) for any rule-like section starts
    # that would mean part of the rules was skipped.
    print("\n== DPDP Rules 2025, pages 1-23 (before the ingested range) ==")
    pdf = ROOT / "corpus/raw/DPDP_Rules_2025.pdf"
    before = parse_pdf(pdf, 1, 23)
    print(f"  parsed {before.section_count} section-like units on pages 1-23")
    for section in before.sections:
        print(f"    page? number={section.number!r} heading={section.heading!r}")
    if not before.sections:
        print("  no section-like units found: nothing operative is skipped")


if __name__ == "__main__":
    main()
