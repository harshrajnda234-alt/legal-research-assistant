"""Day 2 Step 4: print retrieval score distributions for the gold set.

For every gold question prints the best retrieval hit's RRF score, embedding
cosine, BM25 score, and whether BM25 returned any match, split by in-scope vs
out-of-scope.  Used to pick the confidence threshold that separates them.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import yaml

from app.db import connect
from app.retrieval import Retriever
from app.settings import load_settings

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    settings = load_settings()
    connection = connect(settings.database)
    retriever = Retriever(connection, settings)

    gold = yaml.safe_load((ROOT / "eval/gold_questions.yaml").read_text(encoding="utf-8"))
    questions = gold["questions"]

    print(
        f"{'scope':10s} {'id':8s} {'rrf':>7s} {'cosine':>8s} {'bm25':>7s} "
        f"{'bm25?':>6s} {'top hit':40s}  question"
    )
    print("-" * 110)
    for question in questions:
        hits = retriever.search(question["question"])
        best = hits[0] if hits else None
        if best is None:
            rrf = cosine = bm25 = None
            bm25_ok = False
            top = "(no hits)"
        else:
            rrf = best.score
            cosine = best.similarity
            bm25 = best.bm25_score
            bm25_ok = best.bm25_rank is not None
            top = f"{best.section.short_name} {best.section.number}"
        q = question["question"]
        if len(q) > 55:
            q = q[:52] + "..."
        print(
            f"{question['scope']:10s} {question['id']:8s} "
            f"{str(rrf):>7s} {str(cosine):>8s} {str(bm25):>7s} "
            f"{str(bm25_ok):>6s} {top:40s}  {q}"
        )


if __name__ == "__main__":
    main()
