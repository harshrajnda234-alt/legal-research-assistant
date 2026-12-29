"""Day 2 Step 5: run the gold question set through the answer pipeline.

Uses a deterministic fake LLM (no network): it answers from whichever of the
expected sections appear in the retrieved hits, and refuses otherwise.  This
measures the retrieval + citation pipeline end to end without a model endpoint.

Prints a per-question table and summary metrics: citation precision, citation
recall on in-scope questions, wrongly refused in-scope questions, and
wrongly answered out-of-scope questions.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import yaml

from app.answer import answer_question
from app.db import init_db
from app.retrieval import Retriever, SearchHit, SectionRecord
from app.settings import load_settings

ROOT = Path(__file__).resolve().parent.parent


class FakeLLM:
    """Deterministic stand-in for the model: answers from retrieved expected
    sections, refuses when none of the expected sections were retrieved."""

    def __init__(self, expected_by_question: dict[str, list[tuple[str, str]]]):
        self.expected = expected_by_question

    def __call__(self, question: str, hits: list[SearchHit], settings) -> dict:
        expected = self.expected.get(question, [])
        retrieved_pairs = {
            (hit.section.document_slug, hit.section.number): hit.section
            for hit in hits
        }
        cited = [retrieved_pairs[pair] for pair in expected if pair in retrieved_pairs]
        if cited:
            citations = [
                {"doc": s.short_name, "section": s.number} for s in cited
            ]
            markers = " ".join(
                f"[{c['doc']} s. {c['section']}]" for c in citations
            )
            answer = f"This is covered by the retrieved provisions. {markers}"
            return {"answer": answer, "citations": citations, "supported": True}
        return {"answer": "", "citations": [], "supported": False}


def main() -> None:
    settings = load_settings()
    connection = init_db(settings.database)
    retriever = Retriever(connection, settings)

    gold = yaml.safe_load((ROOT / "eval/gold_questions.yaml").read_text(encoding="utf-8"))
    questions = gold["questions"]
    expected_by_question = {
        q["question"]: [(e["doc"], str(e["section"])) for e in q["expected_sections"]]
        for q in questions
    }
    model = FakeLLM(expected_by_question)

    # Patch answer_question's model call by monkeypatching _call_model_raw.
    from app import answer as answer_module
    original = answer_module._call_model_raw

    def fake_raw(question, hits, settings, extra=None):
        return model(question, hits, settings)

    answer_module._call_model_raw = fake_raw

    print(
        f"{'id':8s} {'outcome':10s} {'cited':35s} {'expected':35s} correct"
    )
    print("-" * 100)

    inscope_correct = 0
    inscope_total = 0
    cited_precision_hits = 0
    cited_precision_total = 0
    recall_hits = 0
    recall_total = 0
    wrongly_refused = []
    wrongly_answered = []

    try:
        for question in questions:
            result = answer_question(
                question["question"], retriever, settings, connection
            )
            cited_pairs = {
                (s.document_slug, s.number) for s in result.citations
            }
            expected_pairs = set(expected_by_question[question["question"]])
            expected_str = ", ".join(
                f"{doc} {num}" for doc, num in sorted(expected_pairs)
            ) or "(none)"
            cited_str = ", ".join(
                f"{s.document_slug} {s.number}" for s in result.citations
            ) or "(none)"

            correct = False
            if question["scope"] == "in-scope":
                inscope_total += 1
                if result.supported:
                    correct = expected_pairs <= cited_pairs
                    if correct:
                        inscope_correct += 1
                    else:
                        wrongly_refused.append(question["id"])
                else:
                    wrongly_refused.append(question["id"])
                recall_total += len(expected_pairs)
                recall_hits += len(expected_pairs & cited_pairs)
            else:
                if result.supported:
                    wrongly_answered.append(question["id"])

            if result.citations:
                cited_precision_total += len(result.citations)
                cited_precision_hits += len(cited_pairs & expected_pairs)

            outcome = "refused" if not result.supported else "answered"
            correct_str = "yes" if correct else "no"
            print(
                f"{question['id']:8s} {outcome:10s} {cited_str:35s} "
                f"{expected_str:35s} {correct_str}"
            )
    finally:
        answer_module._call_model_raw = original
        connection.close()

    print()
    print("== Summary ==")
    print(f"in-scope questions: {inscope_total}")
    print(f"  answered correctly: {inscope_correct}")
    print(f"  wrongly refused: {wrongly_refused}")
    if cited_precision_total:
        print(
            f"citation precision: {cited_precision_hits}/{cited_precision_total} "
            f"= {cited_precision_hits / cited_precision_total:.3f}"
        )
    if recall_total:
        print(
            f"citation recall (in-scope): {recall_hits}/{recall_total} "
            f"= {recall_hits / recall_total:.3f}"
        )
    print(f"wrongly answered out-of-scope: {wrongly_answered}")


if __name__ == "__main__":
    main()
