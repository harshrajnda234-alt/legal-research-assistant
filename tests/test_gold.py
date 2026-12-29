"""The gold set has the required shape and the verifier rejects bad data."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_gold", ROOT / "eval/verify_gold.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_gold = _load_verifier()


def _questions() -> list[dict]:
    return verify_gold.load_questions()


def _existing(questions: list[dict]) -> set[tuple[str, str]]:
    return {
        (expected["doc"], str(expected["section"]))
        for question in questions
        for expected in question["expected_sections"]
    }


def test_gold_set_has_exactly_forty_questions() -> None:
    questions = _questions()
    assert len(questions) == 40
    assert sum(q["scope"] == "in-scope" for q in questions) == 30
    assert sum(q["scope"] == "out-of-scope" for q in questions) == 10
    assert len({q["id"] for q in questions}) == 40
    assert len({q["question"] for q in questions}) == 40
    for question in questions:
        if question["scope"] == "in-scope":
            assert question["expected_sections"], question["id"]
        else:
            assert question["expected_sections"] == [], question["id"]


def test_verifier_accepts_the_real_gold_set() -> None:
    questions = _questions()
    assert verify_gold.validate_gold(questions, _existing(questions)) == []


def test_verifier_rejects_wrong_count_duplicate_and_scope_errors() -> None:
    questions = _questions()
    existing = _existing(questions)
    questions[1]["id"] = questions[0]["id"]
    questions[2]["question"] = questions[3]["question"]
    questions[31]["expected_sections"] = [
        {"doc": "dpdp-act-2023", "section": "8"}
    ]
    questions.pop()
    errors = verify_gold.validate_gold(questions, existing)
    text = "\n".join(errors)
    assert "expected 40 questions, found 39" in text
    assert "duplicate id" in text
    assert "duplicate question text" in text
    assert "out-of-scope question must have empty expected_sections" in text
    assert "expected 30 in-scope questions, found 30" not in text


def test_verifier_rejects_missing_and_duplicate_expected_sections() -> None:
    questions = _questions()
    existing = _existing(questions)
    questions[0]["expected_sections"].append(
        {"doc": "not-a-document", "section": "1"}
    )
    questions[1]["expected_sections"].append(
        dict(questions[1]["expected_sections"][0])
    )
    errors = verify_gold.validate_gold(questions, existing)
    text = "\n".join(errors)
    assert "not in the ingested library" in text
    assert "duplicate expected section" in text
