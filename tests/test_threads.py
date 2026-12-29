"""Research threads, saved answers and per-thread pins."""

from __future__ import annotations

import json

from conftest import Browser


def _csrf(browser: Browser, path: str = "/threads") -> str:
    return browser.csrf(path)


def _create_thread(
    browser: Browser, title: str, reference: str = ""
) -> int:
    token = _csrf(browser)
    response = browser.client.post(
        "/threads/create",
        data={"title": title, "reference": reference, "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303, response.text
    return int(response.headers["location"].rsplit("/", 1)[1])


def _insert_answer(
    browser: Browser,
    question: str,
    answer: str,
    section_ids: list[int],
    supported: bool = True,
) -> int:
    citations = []
    for section_id in section_ids:
        row = browser.connection.execute(
            """
            SELECT s.number, s.heading, d.slug, d.short_name
            FROM sections s JOIN documents d ON d.id = s.document_id
            WHERE s.id = ?
            """,
            (section_id,),
        ).fetchone()
        citations.append(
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
            (user_id, question, answer, supported, citations_json, model,
             latency_ms)
        VALUES (?, ?, ?, ?, ?, 'test-model', 1234)
        """,
        (
            browser.alice_id,
            question,
            answer if supported else None,
            1 if supported else 0,
            json.dumps(citations),
        ),
    )
    browser.connection.commit()
    return int(cursor.lastrowid)


def test_create_list_and_rename_thread(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(
        browser, "Fintech breach review", "ACME-2026-014"
    )

    listing = browser.client.get("/threads")
    assert listing.status_code == 200
    assert "Fintech breach review" in listing.text
    assert "ACME-2026-014" in listing.text

    token = _csrf(browser)
    renamed = browser.client.post(
        f"/threads/{thread_id}/rename",
        data={
            "title": "Fintech breach notification",
            "reference": "ACME-2026-015",
            "csrf_token": token,
        },
        follow_redirects=False,
    )
    assert renamed.status_code == 303
    page = browser.client.get(f"/threads/{thread_id}")
    assert "Fintech breach notification" in page.text
    assert "ACME-2026-015" in page.text


def test_delete_requires_confirmation(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Delete me")
    confirm = browser.client.get(f"/threads/{thread_id}/delete")
    assert confirm.status_code == 200
    assert "Delete" in confirm.text

    token = _csrf(browser, f"/threads/{thread_id}/delete")
    deleted = browser.client.post(
        f"/threads/{thread_id}/delete",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert deleted.status_code == 303
    assert browser.client.get(f"/threads/{thread_id}").status_code == 404
    assert "Delete me" not in browser.client.get("/threads").text


def test_thread_create_requires_csrf(browser: Browser) -> None:
    browser.login()
    response = browser.client.post(
        "/threads/create", data={"title": "No token"}, follow_redirects=False
    )
    assert response.status_code == 403


def test_threads_are_private_to_their_owner(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Alice private matter")
    section_id = browser.section_ids["it-act-2000#66C"]
    token = _csrf(browser, f"/threads/{thread_id}")
    browser.client.post(
        f"/threads/{thread_id}/pin",
        data={"section_id": section_id, "csrf_token": token},
        follow_redirects=False,
    )

    browser.login("bob")
    assert browser.client.get(f"/threads/{thread_id}").status_code == 404
    assert browser.client.get(f"/threads/{thread_id}/delete").status_code == 404
    assert "Alice private matter" not in browser.client.get("/threads").text

    bob_token = _csrf(browser)
    attempted_rename = browser.client.post(
        f"/threads/{thread_id}/rename",
        data={"title": "Stolen", "csrf_token": bob_token},
        follow_redirects=False,
    )
    assert attempted_rename.status_code == 404
    browser.client.post(
        f"/threads/{thread_id}/pin",
        data={"section_id": section_id, "csrf_token": bob_token},
        follow_redirects=False,
    )
    browser.client.post(
        f"/threads/{thread_id}/delete",
        data={"csrf_token": bob_token},
        follow_redirects=False,
    )

    browser.login()
    page = browser.client.get(f"/threads/{thread_id}")
    assert page.status_code == 200
    assert "Alice private matter" in page.text
    assert "IT Act s. 66C" in page.text


def test_answer_is_saved_as_linked_messages(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Saved answer matter")
    section_id = browser.section_ids["it-act-2000#66C"]
    answer_id = _insert_answer(
        browser,
        "What is identity theft under the IT Act?",
        "Section 66C punishes identity theft.",
        [section_id],
    )
    token = _csrf(browser, f"/threads/{thread_id}")
    saved = browser.client.post(
        f"/answers/{answer_id}/save",
        data={"thread_id": str(thread_id), "csrf_token": token},
        follow_redirects=False,
    )
    assert saved.status_code == 303
    assert saved.headers["location"] == f"/threads/{thread_id}"

    page = browser.client.get(f"/threads/{thread_id}")
    assert "What is identity theft under the IT Act?" in page.text
    assert "Section 66C punishes identity theft." in page.text
    assert "IT Act s. 66C" in page.text
    assert "1234 ms" in page.text

    rows = browser.connection.execute(
        """
        SELECT role, answer_id FROM thread_messages
        WHERE thread_id = ? ORDER BY id
        """,
        (thread_id,),
    ).fetchall()
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert rows[1]["answer_id"] == answer_id
    stored = browser.connection.execute(
        "SELECT thread_id FROM answers WHERE id = ?", (answer_id,)
    ).fetchone()
    assert stored["thread_id"] == thread_id


def test_answer_save_rejects_another_users_answer(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Alice's saved answer")
    answer_id = _insert_answer(browser, "Q", "A", [])

    browser.login("bob")
    bob_thread = _create_thread(browser, "Bob's matter")
    bob_token = _csrf(browser, f"/threads/{bob_thread}")
    response = browser.client.post(
        f"/answers/{answer_id}/save",
        data={"thread_id": str(bob_thread), "csrf_token": bob_token},
        follow_redirects=False,
    )
    assert response.status_code == 404


def test_pin_from_section_page_with_note_and_remove(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Pinned matter")
    section_id = browser.section_ids["it-act-2000#66C"]
    page = browser.client.get(f"/section/{section_id}")
    assert "Pin to thread" in page.text
    assert "Pinned matter" in page.text

    token = _csrf(browser, f"/section/{section_id}")
    pinned = browser.client.post(
        "/pin",
        data={
            "thread_id": str(thread_id),
            "section_id": str(section_id),
            "note": "Core offence",
            "return_to": f"/section/{section_id}",
            "csrf_token": token,
        },
        follow_redirects=False,
    )
    assert pinned.status_code == 303
    assert pinned.headers["location"] == f"/section/{section_id}"

    thread_page = browser.client.get(f"/threads/{thread_id}")
    assert "IT Act s. 66C" in thread_page.text
    assert "Core offence" in thread_page.text

    # Pinning the same stable key again updates the note rather than adding a row.
    token = _csrf(browser, f"/section/{section_id}")
    browser.client.post(
        "/pin",
        data={
            "thread_id": str(thread_id),
            "section_id": str(section_id),
            "note": "Updated note",
            "return_to": f"/section/{section_id}",
            "csrf_token": token,
        },
        follow_redirects=False,
    )
    rows = browser.connection.execute(
        "SELECT note FROM pinned_sections WHERE thread_id = ?", (thread_id,)
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["note"] == "Updated note"

    pin_id = browser.connection.execute(
        "SELECT id FROM pinned_sections WHERE thread_id = ?", (thread_id,)
    ).fetchone()["id"]
    token = _csrf(browser, f"/threads/{thread_id}")
    removed = browser.client.post(
        f"/threads/{thread_id}/unpin/{pin_id}",
        data={"csrf_token": token},
        follow_redirects=False,
    )
    assert removed.status_code == 303
    assert (
        browser.connection.execute(
            "SELECT count(*) FROM pinned_sections WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()[0]
        == 0
    )


def test_pin_resolves_after_reingest_with_new_section_ids(
    browser: Browser,
) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Re-ingest matter")
    section_id = browser.section_ids["it-act-2000#66C"]
    token = _csrf(browser, f"/section/{section_id}")
    browser.client.post(
        "/pin",
        data={
            "thread_id": str(thread_id),
            "section_id": str(section_id),
            "note": "Stable key",
            "csrf_token": token,
        },
        follow_redirects=False,
    )

    # Simulate a re-ingest: replace the section row under a new primary key.
    browser.connection.execute("DELETE FROM sections WHERE id = ?", (section_id,))
    browser.connection.commit()
    document_id = browser.connection.execute(
        "SELECT id FROM documents WHERE slug = 'it-act-2000'"
    ).fetchone()["id"]
    cursor = browser.connection.execute(
        """
        INSERT INTO sections
            (document_id, number, heading, body, parent, ordinal, kind,
             content_hash)
        VALUES (?, '66C', 'Punishment for identity theft', 'Fresh text.',
                'Chapter XI: OFFENCES', 2, 'section', 'fresh-hash')
        """,
        (document_id,),
    )
    browser.connection.commit()
    new_id = int(cursor.lastrowid)
    assert new_id != section_id

    page = browser.client.get(f"/threads/{thread_id}")
    assert page.status_code == 200
    assert "IT Act s. 66C" in page.text
    assert f"/section/{new_id}" in page.text
    assert "Fresh text." not in page.text  # the pin shows the label/heading


def test_pin_from_search_result_and_answer_citation(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Citation pinning")

    search_page = browser.client.get(
        "/library", params={"q": "identity theft", "mode": "text"}
    )
    assert "Pin to a thread" in search_page.text
    assert "Citation pinning" in search_page.text

    section_id = browser.section_ids["it-act-2000#66C"]
    answer_id = _insert_answer(browser, "Q", "A", [section_id])
    token = _csrf(browser, "/")
    browser.client.post(
        f"/answers/{answer_id}/save",
        data={"thread_id": str(thread_id), "csrf_token": token},
        follow_redirects=False,
    )
    page = browser.client.get(f"/threads/{thread_id}")
    assert "Pin to this thread" in page.text


def test_thread_notes_are_saved(browser: Browser) -> None:
    browser.login()
    thread_id = _create_thread(browser, "Note matter")
    token = _csrf(browser, f"/threads/{thread_id}")
    response = browser.client.post(
        f"/threads/{thread_id}/notes",
        data={"notes": "Interview client on 12 March.", "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    page = browser.client.get(f"/threads/{thread_id}")
    assert "Interview client on 12 March." in page.text
