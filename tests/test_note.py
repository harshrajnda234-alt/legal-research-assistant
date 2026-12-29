"""Printable research note: clean layout, exact refusal, full provisions."""

from __future__ import annotations

from datetime import date
import json
import re

from app.answer import REFUSAL_MESSAGE

from conftest import Browser


def _thread(browser: Browser, title: str = "Printable matter") -> int:
    token = browser.csrf("/threads")
    response = browser.client.post(
        "/threads/create",
        data={"title": title, "reference": "PRINT-1", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    return int(response.headers["location"].rsplit("/", 1)[1])


def _answer(
    browser: Browser,
    question: str,
    answer: str | None,
    supported: bool,
    citations: list[int],
) -> int:
    payload = []
    for section_id in citations:
        row = browser.connection.execute(
            """
            SELECT s.number, s.heading, d.slug, d.short_name
            FROM sections s JOIN documents d ON d.id = s.document_id
            WHERE s.id = ?
            """,
            (section_id,),
        ).fetchone()
        payload.append(
            {
                "section_id": section_id,
                "document": row["slug"],
                "short_name": row["short_name"],
                "number": row["number"],
                "heading": row["heading"],
                "label": f"{row['short_name']} s. {row['number']}",
            }
        )
    cursor = browser.connection.execute(
        """
        INSERT INTO answers
            (user_id, question, answer, supported, citations_json, latency_ms)
        VALUES (?, ?, ?, ?, ?, 1500)
        """,
        (
            browser.alice_id,
            question,
            answer,
            1 if supported else 0,
            json.dumps(payload),
        ),
    )
    browser.connection.commit()
    return int(cursor.lastrowid)


def _save(browser: Browser, thread_id: int, answer_id: int) -> None:
    token = browser.csrf(f"/threads/{thread_id}")
    response = browser.client.post(
        f"/answers/{answer_id}/save",
        data={"thread_id": str(thread_id), "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303


def test_printable_note_has_no_site_chrome_and_black_on_white(
    browser: Browser,
) -> None:
    browser.login()
    thread_id = _thread(browser)
    page = browser.client.get(f"/threads/{thread_id}/note")
    assert page.status_code == 200
    html = page.text
    assert "<nav" not in html
    assert "Log out" not in html
    assert "fabric-canvas" not in html
    assert "/static/js/fabric.js" not in html
    assert "background: #ffffff" in html
    assert "color: #000000" in html
    assert "break-inside: avoid" in html
    assert ".citation-card" in html
    assert "@media print" in html


def test_note_lists_full_provision_text_once(browser: Browser) -> None:
    browser.login()
    thread_id = _thread(browser)
    section_id = browser.section_ids["it-act-2000#66C"]
    answer_id = _answer(
        browser,
        "What is identity theft?",
        "Identity theft is punished under section 66C.",
        True,
        [section_id],
    )
    _save(browser, thread_id, answer_id)

    token = browser.csrf(f"/section/{section_id}")
    browser.client.post(
        "/pin",
        data={
            "thread_id": str(thread_id),
            "section_id": str(section_id),
            "note": "Lead authority",
            "csrf_token": token,
        },
        follow_redirects=False,
    )

    page = browser.client.get(f"/threads/{thread_id}/note")
    assert page.status_code == 200
    html = page.text
    body = (
        "Whoever, dishonestly or fraudulently, makes use of the electronic "
        "signature, password or any other unique identification feature of "
        "any other person commits identity theft."
    )
    assert html.count(body) == 1
    assert "IT Act s. 66C" in html
    assert "Lead authority" in html
    assert "What is identity theft?" in html
    assert "Identity theft is punished under section 66C." in html
    assert "<h2>Provisions</h2>" in html


def test_note_uses_exact_refusal_wording(browser: Browser) -> None:
    browser.login()
    thread_id = _thread(browser)
    answer_id = _answer(
        browser,
        "What is the penalty for a unicorn licence?",
        None,
        False,
        [],
    )
    _save(browser, thread_id, answer_id)

    page = browser.client.get(f"/threads/{thread_id}/note")
    assert REFUSAL_MESSAGE in page.text
    assert "The library does not contain a provision that answers this" in page.text


def test_note_footer_has_preparation_date_and_disclaimer(
    browser: Browser,
) -> None:
    browser.login()
    thread_id = _thread(browser)
    page = browser.client.get(f"/threads/{thread_id}/note")
    normalized = re.sub(r"\s+", " ", page.text)
    today = date.today()
    expected = (
        "Research aid only; not legal advice. Prepared from the bare Acts in "
        f"the library on {today.day} {today:%B %Y}."
    )
    assert expected in normalized


def test_note_is_private_to_owner(browser: Browser) -> None:
    browser.login()
    thread_id = _thread(browser, "Alice print matter")
    browser.login("bob")
    assert browser.client.get(f"/threads/{thread_id}/note").status_code == 404
