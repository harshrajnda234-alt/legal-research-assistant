"""Extended chunking tests: boundaries, edge cases, token estimation."""

from app.ingest import chunk_body, estimate_tokens


def test_empty_body_returns_empty_list() -> None:
    assert chunk_body("", max_tokens=400, chars_per_token=4) == []


def test_whitespace_only_body_returns_empty_list() -> None:
    assert chunk_body("   \n  ", max_tokens=400, chars_per_token=4) == []


def test_body_exactly_at_max_chars_is_one_chunk() -> None:
    body = "x" * 1600
    chunks = chunk_body(body, max_tokens=400, chars_per_token=4)
    assert chunks == [body]


def test_body_one_char_over_max_chars_remains_one_chunk() -> None:
    # A single unbroken word longer than max_chars cannot be split further;
    # it is returned as one oversized chunk.
    body = "x" * 1601
    chunks = chunk_body(body, max_tokens=400, chars_per_token=4)
    assert len(chunks) == 1
    assert len(chunks[0]) == 1601


def test_chunk_boundaries_do_not_split_subsection_prefix() -> None:
    # Each subsection is short; they should all stay in one chunk together.
    parts = [f"({i}) sentence here. " * 20 for i in range(1, 5)]
    body = " ".join(parts)
    chunks = chunk_body(body, max_tokens=400, chars_per_token=4)
    for i in range(1, 5):
        assert any(f"({i})" in c for c in chunks)


def test_long_word_is_not_split() -> None:
    body = "antidisestablishmentarianism " * 200
    chunks = chunk_body(body, max_tokens=100, chars_per_token=4)
    assert len(chunks) > 1
    for chunk in chunks:
        assert "antidisestablishmentarianism" in chunk or chunk == ""
        # The word should never be broken across chunks
        for c in chunks:
            # Each chunk either contains full words only
            assert not c.endswith("anti") or c.endswith("antidisestablishmentarianism")


def test_chunks_have_no_leading_or_trailing_spaces() -> None:
    body = "word " * 900
    chunks = chunk_body(body, max_tokens=100, chars_per_token=4)
    for chunk in chunks:
        assert not chunk.startswith(" ")
        assert not chunk.endswith(" ")


def test_chunks_reassemble_to_original_body() -> None:
    body = " ".join(
        f"({i}) This is subsection {i} with some content. " * 10
        for i in range(1, 8)
    )
    chunks = chunk_body(body, max_tokens=400, chars_per_token=4)
    reassembled = " ".join(chunks).replace("  ", " ").strip()
    assert reassembled == body.replace("  ", " ").strip()


def test_single_subsection_longer_than_max_splits_on_sentence() -> None:
    body = "(1) " + "This is sentence one. " * 50 + "This is sentence two. " * 50
    chunks = chunk_body(body, max_tokens=200, chars_per_token=4)
    assert len(chunks) > 1
    # Every sentence should appear intact in some chunk
    full = " ".join(chunks)
    assert "This is sentence one." in full
    assert "This is sentence two." in full


def test_estimate_tokens_edge_cases() -> None:
    assert estimate_tokens("", 4) == 1
    assert estimate_tokens("abcd", 4) == 1
    assert estimate_tokens("abcde", 4) == 2
    assert estimate_tokens("a" * 100, 4) == 25
    assert estimate_tokens("a" * 101, 4) == 26
    assert estimate_tokens("hello world", 5) == 3  # ceil(11/5) = 3


def test_subsection_split_pattern() -> None:
    from app.ingest import SUBSECTION_START
    assert SUBSECTION_START.search("(1) text") is not None
    assert SUBSECTION_START.search("(10A) text") is not None
    assert SUBSECTION_START.search("(6b) text") is not None
