"""Day 2 Step 2: retrieval evaluation over the gold question set.

Compares keyword-only (BM25), vector-only (embedding cosine) and hybrid
(RRF) retrieval, across chunking variants:

  (a) one chunk per section (plain body)
  (b) one chunk per section, with document short name, section number and
      heading prepended to the chunk text
  (c_N) sections over N tokens are split into <= N token chunks (N = 250,
      400, 600); section number and heading are kept on every chunk

For every question, chunks are ranked per retriever, collapsed to
section-level results (a section appears once, scored by its best chunk),
and the top-k sections are compared with the gold expected sections.

Reports recall@3, recall@5 and MRR per retriever/variant and prints tables.
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import yaml
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db import connect  # noqa: E402
from app.ingest import chunk_body, estimate_tokens  # noqa: E402
from app.retrieval import TOKEN  # noqa: E402
from app.settings import load_settings  # noqa: E402

GOLD_PATH = ROOT / "eval/gold_questions.yaml"
K1, B, RRF_K = 1.5, 0.75, 60  # BM25 and RRF parameters


def load_sections(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute(
        """
        SELECT s.id AS section_id, d.slug AS document_slug,
               d.short_name, s.number, s.heading, s.body
        FROM sections s
        JOIN documents d ON d.id = s.document_id
        WHERE s.kind = 'section'
        ORDER BY d.id, s.ordinal
        """
    ).fetchall()
    return [dict(row) for row in rows]


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if len(token) > 1]


class BM25:
    """Small BM25 index over chunk texts (pure Python)."""

    def __init__(self, texts: list[str]) -> None:
        self.tokenized = [tokenize(text) for text in texts]
        self.doc_count = max(len(self.tokenized), 1)
        self.doc_len = [len(tokens) for tokens in self.tokenized]
        self.avgdl = sum(self.doc_len) / self.doc_count
        self.doc_freqs: dict[str, int] = {}
        for tokens in self.tokenized:
            for token in set(tokens):
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1

    def idf(self, token: str) -> float:
        n_t = self.doc_freqs.get(token, 0)
        return math.log((self.doc_count - n_t + 0.5) / (n_t + 0.5) + 1.0)

    def scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.doc_count
        for token in query_tokens:
            idf = self.idf(token)
            if idf == 0.0:
                continue
            for index, tokens in enumerate(self.tokenized):
                tf = tokens.count(token)
                if tf == 0:
                    continue
                denom = tf + K1 * (1.0 - B + B * self.doc_len[index] / self.avgdl)
                scores[index] += idf * tf * (K1 + 1.0) / denom
        return scores


def build_chunks(sections: list[dict], variant: str) -> list[dict]:
    """Return chunks ({section_id, text}) for one chunking variant."""
    chunks: list[dict] = []
    for section in sections:
        body = section["body"]
        label = f"{section['short_name']} {section['number']}: {section['heading']}"
        if variant == "a":
            chunks.append({"section_id": section["section_id"], "text": body})
        elif variant == "b":
            chunks.append(
                {"section_id": section["section_id"], "text": f"{label}\n{body}"}
            )
        elif variant.startswith("c_"):
            max_tokens = int(variant.split("_")[1])
            if estimate_tokens(body, 4) <= max_tokens:
                chunks.append(
                    {"section_id": section["section_id"], "text": f"{label}\n{body}"}
                )
            else:
                for part in chunk_body(body, max_tokens, 4):
                    chunks.append(
                        {
                            "section_id": section["section_id"],
                            "text": f"{label}\n{part}",
                        }
                    )
        else:
            raise ValueError(f"unknown variant {variant!r}")
    return chunks


def best_per_section(chunks: list[dict], scores: list[float]) -> dict[int, float]:
    """Collapse per-chunk scores to per-section (best chunk wins)."""
    best: dict[int, float] = {}
    for chunk, score in zip(chunks, scores):
        section_id = int(chunk["section_id"])
        if section_id not in best or score > best[section_id]:
            best[section_id] = score
    return best


def ranking_of(scores: dict[int, float]) -> dict[int, int]:
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return {section_id: rank + 1 for rank, (section_id, _) in enumerate(ordered)}


def rrf_fusion(rankings: list[dict[int, int]]) -> dict[int, int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for section_id, rank in ranking.items():
            fused[section_id] = fused.get(section_id, 0.0) + 1.0 / (RRF_K + rank)
    return ranking_of(fused)


def main() -> None:
    settings = load_settings()
    with sqlite3.connect(settings.database) as connection:
        connection.row_factory = sqlite3.Row
        sections = load_sections(connection)
    sections_by_id = {section["section_id"]: section for section in sections}

    gold = yaml.safe_load(GOLD_PATH.read_text(encoding="utf-8"))
    all_questions = gold["questions"]
    questions = [q for q in all_questions if q["scope"] == "in-scope"]
    print(
        f"gold set: {len(all_questions)} questions "
        f"({len(questions)} in-scope for retrieval, "
        f"{len(all_questions) - len(questions)} out-of-scope for refusal)"
    )

    model = SentenceTransformer(settings.embeddings.model)

    variants = ["a", "b", "c_250", "c_400", "c_600"]
    top_ks = (3, 5)

    print(
        f"{'variant':8s} {'retriever':10s} {'recall@3':>9s} {'recall@5':>9s} "
        f"{'MRR':>9s} {'full@5':>8s}"
    )
    print("-" * 62)

    results: list[dict] = []
    for variant in variants:
        chunks = build_chunks(sections, variant)
        texts = [chunk["text"] for chunk in chunks]
        bm25 = BM25(texts)
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        for retriever in ("bm25", "vector", "hybrid"):
            row: dict = {"variant": variant, "retriever": retriever}
            for top_k in top_ks:
                total_recall = 0.0
                total_mrr = 0.0
                full_recall = 0
                for question in questions:
                    expected = {
                        (e["doc"], str(e["section"]))
                        for e in question["expected_sections"]
                    }
                    query_tokens = tokenize(question["question"])
                    bm25_best = best_per_section(
                        chunks,
                        bm25.scores(query_tokens) if query_tokens else [0.0] * len(chunks),
                    )
                    bm25_ranking = ranking_of(bm25_best)

                    if retriever in ("vector", "hybrid"):
                        query_vector = model.encode(
                            [question["question"]],
                            normalize_embeddings=True,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                        )[0].astype(np.float32)
                        sims = embeddings @ query_vector
                        section_sim: dict[int, float] = {}
                        for i, chunk in enumerate(chunks):
                            section_id = int(chunk["section_id"])
                            value = float(sims[i])
                            if section_id not in section_sim or value > section_sim[section_id]:
                                section_sim[section_id] = value
                        vector_ranking = ranking_of(section_sim)

                    if retriever == "bm25":
                        ranking = bm25_ranking
                    elif retriever == "vector":
                        ranking = vector_ranking
                    else:
                        ranking = rrf_fusion([bm25_ranking, vector_ranking])

                    retrieved_pairs = {
                        (
                            sections_by_id[section_id]["document_slug"],
                            sections_by_id[section_id]["number"],
                        )
                        for section_id in list(ranking)[:top_k]
                    }
                    if not expected:
                        continue
                    total_recall += len(retrieved_pairs & expected) / len(expected)
                    relevant_ranks = [
                        rank
                        for section_id, rank in ranking.items()
                        if (
                            sections_by_id[section_id]["document_slug"],
                            sections_by_id[section_id]["number"],
                        )
                        in expected
                    ]
                    if relevant_ranks:
                        total_mrr += 1.0 / min(relevant_ranks)
                    if expected <= retrieved_pairs:
                        full_recall += 1

                count = len(questions)
                row[f"recall@{top_k}"] = round(total_recall / count, 4)
                row[f"mrr"] = round(total_mrr / count, 4)
                row[f"full@{top_k}"] = round(full_recall / count, 4)
            results.append(row)
            print(
                f"{variant:8s} {retriever:10s} "
                f"{row['recall@3']:>8.4f} {row['recall@5']:>8.4f} "
                f"{row['mrr']:>8.4f} {row['full@5']:>7.4f}"
            )

    results_path = ROOT / "eval/retrieval_eval_results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nfull results -> {results_path}")


if __name__ == "__main__":
    main()
