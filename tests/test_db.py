from pathlib import Path

from app.db import connect, init_db


def test_fts_triggers_track_insert_update_delete(tmp_path: Path) -> None:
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
    connection.commit()

    def search(term: str) -> int:
        return int(
            connection.execute(
                "SELECT count(*) FROM sections_fts WHERE sections_fts MATCH ?", (term,)
            ).fetchone()[0]
        )

    assert search("identity") == 1
    assert search("theft") == 1

    connection.execute(
        "UPDATE sections SET heading = 'Punishment for cheating', body = 'A different offence.' WHERE id = 1"
    )
    connection.commit()
    assert search("identity") == 0
    assert search("cheating") == 1

    connection.execute("DELETE FROM sections WHERE id = 1")
    connection.commit()
    assert search("cheating") == 0
    assert int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0]) == 0


def test_foreign_key_cascade_removes_sections_and_chunks(tmp_path: Path) -> None:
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
        VALUES (1, '1', 'Short title', 'This Act may be called.', NULL, 0, 'section', 'h')
        """
    )
    connection.execute(
        """
        INSERT INTO chunks (section_id, ordinal, text, token_count, embedding)
        VALUES (1, 0, 'This Act may be called.', 6, x'00000000')
        """
    )
    connection.commit()

    connection.execute("DELETE FROM documents WHERE id = 1")
    connection.commit()
    assert int(connection.execute("SELECT count(*) FROM sections").fetchone()[0]) == 0
    assert int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0]) == 0
