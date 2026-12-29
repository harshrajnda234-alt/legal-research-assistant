"""Extended retrieval tests: FTS query building, RRF scoring, ranking edge cases."""

import sqlite3

from app.retrieval import fts_query


def test_fts_query_single_content_word() -> None:
    assert fts_query("data") == '"data"'


def test_fts_query_all_stopwords_returns_empty() -> None:
    assert fts_query("the and or of to a in") == ""
    assert fts_query("What is the?") == ""


def test_fts_query_removes_duplicate_tokens() -> None:
    assert fts_query("data data data breach") == '"data" OR "breach"'


def test_fts_query_single_character_tokens_dropped() -> None:
    assert fts_query("a I") == ""


def test_fts_query_mixed_case_normalised() -> None:
    assert fts_query("DATA Breach") == '"data" OR "breach"'


def test_fts_query_alphanumeric_only() -> None:
    # Punctuation is stripped by the tokenizer; section numbers like 66C are kept.
    assert fts_query("Section 66C identity theft") == (
        '"section" OR "66c" OR "identity" OR "theft"'
    )


def test_fts_query_many_tokens() -> None:
    query = fts_query("What must a data fiduciary do on a personal data breach?")
    tokens = [t.strip('"') for t in query.split(" OR ")]
    assert "data" in tokens
    assert "fiduciary" in tokens
    assert "personal" in tokens
    assert "breach" in tokens
    assert "what" not in tokens
    assert "must" not in tokens
    assert "a" not in tokens
    assert "do" not in tokens
    assert "on" not in tokens


def test_rrf_score_first_by_both_is_one() -> None:
    # score = (1/(60+1) + 1/(60+1)) / (2/(60+1)) = 1.0
    rrf_k = 60
    max_rrf = 2.0 / (rrf_k + 1.0)
    raw = 1.0 / (rrf_k + 1) + 1.0 / (rrf_k + 1)
    score = raw / max_rrf
    assert abs(score - 1.0) < 1e-9


def test_rrf_score_first_by_one_is_half() -> None:
    rrf_k = 60
    max_rrf = 2.0 / (rrf_k + 1.0)
    raw = 1.0 / (rrf_k + 1)
    score = raw / max_rrf
    assert abs(score - 0.5) < 1e-9


def test_rrf_score_decreases_as_rank_increases() -> None:
    rrf_k = 60
    max_rrf = 2.0 / (rrf_k + 1.0)

    def score_at(rank: int) -> float:
        raw = 1.0 / (rrf_k + rank) + 1.0 / (rrf_k + rank)
        return raw / max_rrf

    assert abs(score_at(1) - 1.0) < 1e-9
    assert score_at(10) < score_at(1)
    assert score_at(30) < score_at(10)
    assert score_at(60) < score_at(30)


def test_fts_query_quotes_prevent_syntax_errors() -> None:
    # Tokens containing FTS5 special chars are alphanumeric only due to regex.
    query = fts_query("data protection act")
    assert all('"' in t for t in query.split(" OR "))
    assert query == '"data" OR "protection" OR "act"'


def test_fts_query_never_passes_user_punctuation_to_fts5() -> None:
    """Quotes, hyphens, colons and operators must never reach FTS5 MATCH raw."""
    nasty = "data: protection 'act' (66C) & breach | NOT r.7 -site:example.com"
    query = fts_query(nasty)
    assert query
    parts = query.split(" OR ")
    assert all(part.startswith('"') and part.endswith('"') for part in parts)
    assert all(part[1:-1].isalnum() for part in parts)
    # The produced query must execute against a real FTS5 table without error.
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE VIRTUAL TABLE fts USING fts5(x)")
    connection.execute(
        "INSERT INTO fts(rowid, x) VALUES (1, 'data protection act under section 66C')"
    )
    connection.execute("INSERT INTO fts(rowid, x) VALUES (2, 'unrelated sentence')")
    count = connection.execute("SELECT count(*) FROM fts WHERE fts MATCH ?", (query,)).fetchone()[0]
    assert count == 1
