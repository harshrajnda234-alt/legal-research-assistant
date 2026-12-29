from app.retrieval import fts_query


def test_fts_query_drops_stopwords_and_quotes_tokens() -> None:
    query = fts_query("What must a data fiduciary do on a personal data breach?")
    assert query == (
        '"data" OR "fiduciary" OR "personal" OR "breach"'
    )


def test_fts_query_keeps_lettered_section_numbers() -> None:
    assert fts_query("Section 66C identity theft") == '"section" OR "66c" OR "identity" OR "theft"'


def test_fts_query_can_be_empty() -> None:
    assert fts_query("What is the?") == ""
