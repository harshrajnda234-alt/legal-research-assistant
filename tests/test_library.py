"""Library browser: document counts, tree order, jump, search and section pages."""

from __future__ import annotations

import re

from conftest import Browser


def _section_numbers(html: str) -> list[str]:
    return [
        match.strip()
        for match in re.findall(r'<span class="secnum">([^<]+)</span>', html)
    ]


def test_library_lists_four_documents_with_counts(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/library")
    assert response.status_code == 200
    html = response.text
    for short_name in ("IT Act", "DPDP Act", "SPDI Rules", "DPDP Rules"):
        assert short_name in html
    assert "6 sections/rules" in html  # IT Act fixture
    assert "9 sections/rules" in html  # DPDP Act fixture
    assert "1 schedules" in html


def test_document_tree_keeps_source_order(browser: Browser) -> None:
    browser.login()
    response = browser.client.get("/library/it-act-2000")
    assert response.status_code == 200
    numbers = _section_numbers(response.text)
    assert numbers == ["43A", "66", "66C", "66F", "69A", "79"]
    assert numbers.index("43A") < numbers.index("66F")
    assert "Chapter IX: PENALTIES, COMPENSATION AND ADJUDICATION" in response.text
    assert "Chapter XI: OFFENCES" in response.text


def test_jump_opens_lettered_section(browser: Browser) -> None:
    browser.login()
    response = browser.client.get(
        "/library/it-act-2000/jump", params={"number": "43A"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == (
        f"/section/{browser.section_ids['it-act-2000#43A']}"
    )


def test_jump_resolves_subsection_to_parent(browser: Browser) -> None:
    browser.login()
    response = browser.client.get(
        "/library/dpdp-act-2023/jump", params={"number": "8(6)"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == (
        f"/section/{browser.section_ids['dpdp-act-2023#8']}"
    )


def test_jump_reports_missing_section(browser: Browser) -> None:
    browser.login()
    response = browser.client.get(
        "/library/it-act-2000/jump", params={"number": "999"}
    )
    assert response.status_code == 404
    assert "No section &#39;999&#39; found" in response.text or (
        "No section '999' found" in response.text
    )


def test_exact_text_search_highlights_and_filters(browser: Browser) -> None:
    browser.login()
    response = browser.client.get(
        "/library", params={"q": "identity theft", "mode": "text"}
    )
    assert response.status_code == 200
    assert "IT Act s. 66C" in response.text
    assert "<mark>" in response.text

    filtered = browser.client.get(
        "/library",
        params={"q": "identity theft", "mode": "text", "doc": "dpdp-act-2023"},
    )
    assert filtered.status_code == 200
    assert "IT Act s. 66C" not in filtered.text
    assert "DPDP Act s. 11" in filtered.text


def test_fts_query_survives_quotes_and_colons(browser: Browser) -> None:
    browser.login()
    response = browser.client.get(
        "/library", params={"q": 'identity "theft":', "mode": "text"}
    )
    assert response.status_code == 200
    assert "IT Act s. 66C" in response.text


def test_number_or_heading_search(browser: Browser) -> None:
    browser.login()
    by_number = browser.client.get(
        "/library", params={"q": "43A", "mode": "lookup"}
    )
    assert by_number.status_code == 200
    assert "IT Act s. 43A" in by_number.text

    by_heading = browser.client.get(
        "/library", params={"q": "identity theft", "mode": "lookup"}
    )
    assert by_heading.status_code == 200
    assert "IT Act s. 66C" in by_heading.text


def test_section_page_has_text_citation_and_neighbours(browser: Browser) -> None:
    browser.login()
    section_id = browser.section_ids["it-act-2000#66C"]
    response = browser.client.get(f"/section/{section_id}")
    assert response.status_code == 200
    html = response.text
    assert "IT Act s. 66C" in html
    assert "identity theft" in html.lower()
    assert f"/section/{browser.section_ids['it-act-2000#66']}" in html
    assert f"/section/{browser.section_ids['it-act-2000#66F']}" in html
    assert "Copy citation" in html


def test_library_search_does_not_need_retriever(browser: Browser) -> None:
    assert browser.app.state.retriever is None
    browser.login()
    response = browser.client.get(
        "/library", params={"q": "breach", "mode": "text"}
    )
    assert response.status_code == 200
    assert "DPDP Rules r. 7" in response.text
