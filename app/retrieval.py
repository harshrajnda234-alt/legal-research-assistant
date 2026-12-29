"""Hybrid section retrieval: SQLite FTS5 BM25 plus local embedding cosine.

The two retrievers produce ranked lists; reciprocal rank fusion (RRF) combines
them.  RRF is normalized so that a section ranked first by both retrievers
scores 1.0 and one ranked first by only one of them scores 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

import numpy as np

from app.settings import AppSettings, load_settings

TOKEN = re.compile(r"[A-Za-z0-9]+")
_EXPLICIT_SEC_REF = re.compile(
    r"\b(?:section|sec\.?|rule|s\.|r\.)\s*(\d{1,3}[A-Za-z]{0,2})(?:\(\d+[A-Za-z]?\))?\b",
    re.IGNORECASE,
)
_BARE_SEC_REF = re.compile(
    r"^\s*(?:what\s+(?:is|are|does)\s+)?(?:the\s+)?"
    r"(?:(?:it\s+act|dpdp\s+act|spdi\s+rules|dpdp\s+rules)\s+)?"
    r"(\d{1,3}[A-Za-z]{0,2})(?:\(\d+[A-Za-z]?\))?\s*\??\s*$",
    re.IGNORECASE,
)
STOPWORDS = {
    "a", "about", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "been", "being", "but", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "here", "how", "i",
    "if", "in", "into", "is", "may", "might", "must", "my", "no", "not",
    "of", "on", "or", "our", "shall", "should", "so", "than", "that",
    "the", "their", "there", "these", "they", "this", "those", "to",
    "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "why", "will", "with", "would", "you", "your",
}


@dataclass(frozen=True)
class SectionRecord:
    id: int
    document_id: int
    document_slug: str
    document_title: str
    short_name: str
    doc_type: str
    number: str
    heading: str
    body: str
    parent: str | None
    kind: str

    @property
    def citation_key(self) -> str:
        return f"{self.document_slug}#{self.number}"

    @property
    def label(self) -> str:
        if self.kind == "schedule":
            return f"{self.short_name}, {self.number}"
        prefix = "s." if self.doc_type == "act" else "r."
        return f"{self.short_name} {prefix} {self.number}"


@dataclass
class SearchHit:
    section: SectionRecord
    score: float
    similarity: float
    bm25_score: float | None
    embedding_rank: int | None
    bm25_rank: int | None


def fts_query(question: str) -> str:
    """Build a forgiving OR query; quoting prevents FTS syntax errors."""
    tokens = [
        token.lower()
        for token in TOKEN.findall(question)
        if len(token) > 1 and token.lower() not in STOPWORDS
    ]
    unique = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{token}"' for token in unique)


def _hf_cache_exists(model_name: str) -> bool:
    if "/" not in model_name:
        return False
    hub_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    slug = "models--" + model_name.replace("/", "--")
    return (hub_root / slug / "snapshots").is_dir()


def load_embedding_model(model_name: str) -> Any:
    """Load SentenceTransformer from local cache first to avoid slow Hub network checks."""
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    cached_locally = _hf_cache_exists(model_name)
    if cached_locally and prev_offline is None:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            if cached_locally and prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            return SentenceTransformer(model_name)
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline


def infer_document_slug_hint(question: str) -> str | None:
    """Return a document slug when the question explicitly names one bundled text."""
    ql = question.lower()
    if "spdi" in ql or "sensitive personal data" in ql and "rules" in ql:
        return "spdi-rules-2011"
    if "dpdp rules" in ql or "digital personal data protection rules" in ql:
        return "dpdp-rules-2025"
    if "dpdp" in ql or "digital personal data protection" in ql:
        return "dpdp-act-2023"
    if "it act" in ql or "information technology act" in ql:
        return "it-act-2000"
    return None


_STATUTE_TITLE_CANONICAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\binformation\s+technology\s*\([^)]*sensitive\s+personal\s+data[^)]*\)\s*rules(?:\s*,?\s*2011)?\b",
            re.IGNORECASE,
        ),
        "SPDI Rules",
    ),
    (
        re.compile(r"\b(?:the\s+)?spdi\s+rules(?:\s*,?\s*2011)?\b", re.IGNORECASE),
        "SPDI Rules",
    ),
    (
        re.compile(
            r"\bdigital\s+personal\s+data\s+protection\s+rules(?:\s*,?\s*2025)?\b",
            re.IGNORECASE,
        ),
        "DPDP Rules",
    ),
    (
        re.compile(
            r"\bdigital\s+personal\s+data\s+protection\s+act(?:\s*,?\s*2023)?\b",
            re.IGNORECASE,
        ),
        "DPDP Act",
    ),
    (
        re.compile(
            r"\binformation\s+technology\s+act(?:\s*,?\s*2000)?\b",
            re.IGNORECASE,
        ),
        "IT Act",
    ),
)


def _canonicalize_search_query(question: str) -> str:
    """Shorten full bundled statute titles so boilerplate short-title sections don't swamp BM25."""
    canonical = question
    for pattern, short in _STATUTE_TITLE_CANONICAL_PATTERNS:
        canonical = pattern.sub(short, canonical)
    return " ".join(canonical.split()) or question


def find_direct_section_matches(
    sections: dict[int, SectionRecord], question: str
) -> list[SectionRecord]:
    """Match direct short section/rule lookups like ``43A`` or ``IT Act s. 66C``."""
    words = question.strip().split()
    if not words or len(words) > 8:
        return []

    raw_numbers: list[tuple[str, str | None]] = []
    for match in _EXPLICIT_SEC_REF.finditer(question):
        token = match.group(0).lower()
        kind_hint = "rules" if token.startswith(("r.", "rule")) else "act"
        raw_numbers.append((match.group(1).upper(), kind_hint))
    if not raw_numbers:
        bare = _BARE_SEC_REF.match(question)
        if bare:
            raw_numbers.append((bare.group(1).upper(), None))
    if not raw_numbers:
        return []

    slug_hint = infer_document_slug_hint(question)
    matched: list[SectionRecord] = []
    seen_ids: set[int] = set()
    for target_num, kind_hint in raw_numbers:
        digits = re.match(r"\d+", target_num)
        if digits and int(digits.group()) > 300:
            continue
        candidates = [
            section
            for section in sections.values()
            if re.sub(r"\s+", "", section.number).upper() == target_num
        ]
        if slug_hint is not None:
            narrowed = [s for s in candidates if s.document_slug == slug_hint]
            if narrowed:
                candidates = narrowed
        elif kind_hint is not None:
            narrowed = [s for s in candidates if s.doc_type == kind_hint]
            if narrowed:
                candidates = narrowed
        for section in candidates:
            if section.id not in seen_ids:
                seen_ids.add(section.id)
                matched.append(section)
    return matched


class Retriever:
    def __init__(
        self,
        connection: sqlite3.Connection,
        settings: AppSettings,
    ) -> None:
        self.connection = connection
        self.settings = settings
        self.rrf_k = settings.retrieval.rrf_k
        self.candidate_k = settings.retrieval.candidate_k
        self._last_query_cache: tuple[str, np.ndarray] | None = None

        self.sections: dict[int, SectionRecord] = {}
        for row in connection.execute(
            """
            SELECT s.id, s.document_id, s.number, s.heading, s.body, s.parent,
                   s.kind, d.slug, d.title, d.short_name, d.doc_type
            FROM sections s
            JOIN documents d ON d.id = s.document_id
            ORDER BY d.id, s.ordinal
            """
        ):
            self.sections[int(row["id"])] = SectionRecord(
                id=int(row["id"]),
                document_id=int(row["document_id"]),
                document_slug=str(row["slug"]),
                document_title=str(row["title"]),
                short_name=str(row["short_name"]),
                doc_type=str(row["doc_type"]),
                number=str(row["number"]),
                heading=str(row["heading"]),
                body=str(row["body"]),
                parent=row["parent"],
                kind=str(row["kind"]),
            )

        embeddings: list[np.ndarray] = []
        chunk_sections: list[int] = []
        for row in connection.execute(
            "SELECT section_id, embedding FROM chunks ORDER BY section_id, ordinal"
        ):
            embeddings.append(
                np.frombuffer(row["embedding"], dtype=np.float32)
            )
            chunk_sections.append(int(row["section_id"]))
        if embeddings:
            matrix = np.vstack(embeddings).astype(np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._matrix = matrix / norms
        else:
            self._matrix = np.empty((0, 0), dtype=np.float32)
        self._chunk_sections = np.asarray(chunk_sections, dtype=np.int64)

        self._model = load_embedding_model(settings.embeddings.model)

    def encode_query(self, question: str) -> np.ndarray:
        """Encode one query with single-entry memoization so downstream scorers reuse it."""
        cached = self._last_query_cache
        if cached is not None and cached[0] == question:
            return cached[1]
        vector = self._model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0].astype(np.float32)
        self._last_query_cache = (question, vector)
        return vector

    @property
    def chunk_count(self) -> int:
        return int(self._matrix.shape[0])

    def _bm25(self, question: str) -> list[tuple[int, float]]:
        match_query = fts_query(question)
        if not match_query:
            return []
        rows = self.connection.execute(
            """
            SELECT sections_fts.rowid AS section_id,
                   bm25(sections_fts, 3.0, 1.0) AS rank_score
            FROM sections_fts
            WHERE sections_fts MATCH ?
            ORDER BY rank_score
            LIMIT ?
            """,
            (match_query, self.candidate_k),
        ).fetchall()
        return [(int(row["section_id"]), -float(row["rank_score"])) for row in rows]

    def _embedding_ranking(self, question: str) -> list[tuple[int, float]]:
        if self.chunk_count == 0:
            return []
        query_vector = self.encode_query(question)
        similarities = self._matrix @ query_vector

        best: dict[int, float] = {}
        for section_id, similarity in zip(self._chunk_sections, similarities):
            key = int(section_id)
            value = float(similarity)
            if key not in best or value > best[key]:
                best[key] = value
        ordered = sorted(best.items(), key=lambda item: (-item[1], item[0]))
        return ordered[: self.candidate_k]

    def bm25_ranking(self, question: str) -> list[int]:
        """Section ids in BM25 order (for evaluation screens)."""
        return [section_id for section_id, _ in self._bm25(question)]

    def vector_ranking(self, question: str) -> list[int]:
        """Section ids in embedding-similarity order (for evaluation)."""
        return [section_id for section_id, _ in self._embedding_ranking(question)]

    def search(self, question: str, limit: int | None = None) -> list[SearchHit]:
        limit = self.settings.retrieval.top_k if limit is None else limit
        retrieval_query = _canonicalize_search_query(question)
        bm25 = self._bm25(retrieval_query)
        semantic = self._embedding_ranking(retrieval_query)

        bm25_rank = {section_id: rank for rank, (section_id, _) in enumerate(bm25, 1)}
        semantic_rank = {section_id: rank for rank, (section_id, _) in enumerate(semantic, 1)}
        bm25_scores = dict(bm25)
        similarities = dict(semantic)
        ids = set(bm25_rank) | set(semantic_rank)

        max_rrf = 2.0 / (self.rrf_k + 1.0)
        hits: list[SearchHit] = []
        for section_id in ids:
            section = self.sections.get(section_id)
            if section is None:
                continue
            raw = 0.0
            if section_id in bm25_rank:
                raw += 1.0 / (self.rrf_k + bm25_rank[section_id])
            if section_id in semantic_rank:
                raw += 1.0 / (self.rrf_k + semantic_rank[section_id])
            hits.append(
                SearchHit(
                    section=section,
                    score=raw / max_rrf,
                    similarity=similarities.get(section_id, 0.0),
                    bm25_score=bm25_scores.get(section_id),
                    embedding_rank=semantic_rank.get(section_id),
                    bm25_rank=bm25_rank.get(section_id),
                )
            )

        hits.sort(
            key=lambda hit: (
                -hit.score,
                -hit.similarity,
                hit.section.document_slug,
                hit.section.number,
            )
        )
        direct = find_direct_section_matches(self.sections, question)
        if direct:
            existing_by_id = {hit.section.id: hit for hit in hits}
            boosted: list[SearchHit] = []
            seen: set[int] = set()
            for rank_idx, sec in enumerate(direct):
                prev = existing_by_id.get(sec.id)
                boosted.append(
                    SearchHit(
                        section=sec,
                        score=max(prev.score if prev else 0.0, 0.99 - rank_idx * 0.01),
                        similarity=max(prev.similarity if prev else 0.0, 0.90),
                        bm25_score=prev.bm25_score if prev else None,
                        embedding_rank=prev.embedding_rank if prev else None,
                        bm25_rank=prev.bm25_rank if prev else None,
                    )
                )
                seen.add(sec.id)
            for hit in hits:
                if hit.section.id not in seen:
                    boosted.append(hit)
            hits = boosted
        return hits[:limit]


def main(argv: list[str] | None = None) -> int:
    from app.db import connect

    args = sys.argv[1:] if argv is None else argv
    question = " ".join(args).strip()
    if not question:
        print('usage: python -m app.retrieval "question"', file=sys.stderr)
        return 2
    settings = load_settings()
    connection = connect(settings.database)
    retriever = Retriever(connection, settings)
    if retriever.chunk_count == 0:
        print("no chunks found; run: python -m app.ingest", file=sys.stderr)
        return 1
    for position, hit in enumerate(retriever.search(question), 1):
        ranks = []
        if hit.bm25_rank is not None:
            ranks.append(f"bm25 #{hit.bm25_rank}")
        if hit.embedding_rank is not None:
            ranks.append(f"vec #{hit.embedding_rank}")
        print(
            f"{position}. {hit.section.label}: {hit.section.heading or hit.section.number}\n"
            f"   rrf={hit.score:.3f} cosine={hit.similarity:.3f} "
            f"bm25={hit.bm25_score if hit.bm25_score is not None else '-'} "
            f"({', '.join(ranks) or 'no rank'})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
