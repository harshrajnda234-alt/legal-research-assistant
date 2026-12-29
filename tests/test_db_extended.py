"""Extended DB tests: FTS triggers, cascading deletes, answers, usage_log."""

from app.db import connect, init_db


def test_fts_triggers_multi_section_insert_update_delete(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    connection.execute(
        """
        INSERT INTO documents
            (slug, title, short_name, doc_type, year, pdf_path, page_start, page_end)
        VALUES ('test-act', 'Test Act', 'Test Act', 'act', 2020, 'x.pdf', 1, 1)
        """
    )
    connection.execute(
        """
        INSERT INTO sections
            (document_id, number, heading, body, parent, ordinal, kind, content_hash)
        VALUES (1, '66C', 'Punishment for identity theft',
                'Whoever impersonates another person commits identity theft.',
                'Chapter XI', 0, 'section', 'hash-1')
        """
    )
    connection.execute(
        """
        INSERT INTO sections
            (document_id, number, heading, body, parent, ordinal, kind, content_hash)
        VALUES (1, '8', 'General obligations',
                'A Data Fiduciary shall protect personal data.',
                'Chapter II', 1, 'section', 'hash-2')
        """
    )
    connection.commit()

    def count(term: str) -> int:
        return int(
            connection.execute(
                "SELECT count(*) FROM sections_fts WHERE sections_fts MATCH ?", (term,)
            ).fetchone()[0]
        )

    assert count("identity") == 1
    assert count("theft") == 1
    # "personal" also matches "impersonates" via stemming (2 sections)
    assert count("personal") == 2
    assert count("fiduciary") == 1  # only in s.8

    # Update s.66C - FTS should reflect new text (update both heading and body)
    connection.execute(
        "UPDATE sections SET heading = 'A completely different offence now.', "
        "body = 'Nothing about stolen data here.' WHERE number = '66C'"
    )
    connection.commit()
    assert count("identity") == 0
    assert count("theft") == 0
    assert count("impersonates") == 0
    assert count("completely") == 1
    assert count("offence") == 1

    # Delete s.8 - FTS should remove it
    connection.execute("DELETE FROM sections WHERE number = '8'")
    connection.commit()
    assert count("personal") == 0
    assert count("fiduciary") == 0
    assert count("completely") == 1  # s.66C still there


def test_answers_table_insert_and_query(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    connection.execute(
        """
        INSERT INTO documents
            (slug, title, short_name, doc_type, year, pdf_path, page_start, page_end)
        VALUES ('test-act', 'Test Act', 'Test Act', 'act', 2020, 'x.pdf', 1, 1)
        """
    )
    connection.execute(
        """
        INSERT INTO sections
            (document_id, number, heading, body, parent, ordinal, kind, content_hash)
        VALUES (1, '8', 'General obligations', 'Body text.', 'Chapter II', 0, 'section', 'h')
        """
    )
    connection.commit()

    connection.execute(
        """
        INSERT INTO answers
            (question, answer, supported, refusal_reason, citations_json,
             retrieved_json, model, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "What does s. 8 say?",
            "It protects data [[test-act#8]].",
            1,
            None,
            '[{"section_id": 1, "number": "8"}]',
            '[{"section_id": 1, "score": 0.99}]',
            "test-model",
            1234,
        ),
    )
    connection.commit()

    row = connection.execute(
        "SELECT supported, answer, model, latency_ms FROM answers WHERE id = 1"
    ).fetchone()
    assert row["supported"] == 1
    assert "protects data" in row["answer"]
    assert row["model"] == "test-model"
    assert row["latency_ms"] == 1234


def test_usage_log_insert(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    connection.execute(
        """
        INSERT INTO usage_log (event, detail)
        VALUES ('ask', '{"supported": true, "citations": 1}')
        """
    )
    connection.commit()
    count = connection.execute("SELECT count(*) FROM usage_log").fetchone()[0]
    assert count == 1


def test_users_table_exists_with_constraints(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    # Insert duplicate username (case-insensitive) should fail
    connection.execute(
        "INSERT INTO users (username, password_hash) VALUES ('alice', 'hash1')"
    )
    connection.commit()
    try:
        connection.execute(
            "INSERT INTO users (username, password_hash) VALUES ('ALICE', 'hash2')"
        )
        connection.commit()
    except Exception:
        connection.rollback()
    else:
        raise AssertionError("duplicate username was accepted")


def test_threads_and_messages_cascade(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    connection.execute(
        "INSERT INTO users (username, password_hash) VALUES ('alice', 'hash1')"
    )
    connection.execute(
        "INSERT INTO threads (user_id, title) VALUES (1, 'My thread')"
    )
    connection.execute(
        "INSERT INTO thread_messages (thread_id, role, content) VALUES (1, 'user', 'Hello')"
    )
    connection.commit()

    connection.execute("DELETE FROM users WHERE id = 1")
    connection.commit()
    assert connection.execute("SELECT count(*) FROM threads").fetchone()[0] == 0
    assert connection.execute("SELECT count(*) FROM thread_messages").fetchone()[0] == 0


def test_pinned_sections_unique_constraint(tmp_path) -> None:
    connection = init_db(tmp_path / "test.db")
    connection.execute(
        "INSERT INTO users (username, password_hash) VALUES ('alice', 'hash1')"
    )
    connection.execute(
        "INSERT INTO threads (user_id, title) VALUES (1, 'Matter')"
    )
    connection.execute(
        """
        INSERT INTO documents
            (slug, title, short_name, doc_type, year, pdf_path, page_start, page_end)
        VALUES ('test-act', 'Test Act', 'Test Act', 'act', 2020, 'x.pdf', 1, 1)
        """
    )
    connection.execute(
        """
        INSERT INTO sections
            (document_id, number, heading, body, parent, ordinal, kind, content_hash)
        VALUES (1, '8', 'General obligations', 'Body.', 'Chapter II', 0, 'section', 'h')
        """
    )
    connection.commit()
    connection.execute(
        """
        INSERT INTO pinned_sections
            (thread_id, user_id, section_id, document_short_name, section_number)
        VALUES (1, 1, 1, 'Test Act', '8')
        """
    )
    connection.commit()
    try:
        connection.execute(
            """
            INSERT INTO pinned_sections
                (thread_id, user_id, section_id, document_short_name, section_number)
            VALUES (1, 1, 1, 'Test Act', '8')
            """
        )
        connection.commit()
    except Exception:
        connection.rollback()
    else:
        raise AssertionError("duplicate pinned section was accepted")
