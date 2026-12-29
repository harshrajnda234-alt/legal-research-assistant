from app.ingest import chunk_body, estimate_tokens


def test_short_section_is_one_chunk() -> None:
    body = "(1) A short provision. (2) Another short provision."
    assert chunk_body(body, max_tokens=400, chars_per_token=4) == [body]


def test_long_section_is_split_and_keeps_every_subsection() -> None:
    subsections = [
        f"({number}) " + ("This is a statutory sentence with enough words to fill space. " * 6)
        for number in range(1, 7)
    ]
    body = " ".join(subsections).strip()
    chunks = chunk_body(body, max_tokens=400, chars_per_token=4)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1600 for chunk in chunks)
    for number in range(1, 7):
        assert any(f"({number})" in chunk for chunk in chunks)
    assert " ".join(chunks).replace("  ", " ") == body.replace("  ", " ")


def test_unbroken_long_paragraph_is_split_on_words() -> None:
    body = "word " * 900
    chunks = chunk_body(body, max_tokens=100, chars_per_token=4)
    assert len(chunks) > 1
    assert all(len(chunk) <= 400 for chunk in chunks)
    assert all(not chunk.startswith(" ") and not chunk.endswith(" ") for chunk in chunks)


def test_token_estimate_uses_four_characters() -> None:
    assert estimate_tokens("abcd", 4) == 1
    assert estimate_tokens("abcde", 4) == 2
    assert estimate_tokens("", 4) == 1
