"""Small Brain: fast local legal memory and clause-level grounded synthesizer.

Provides grounded answers on CPU-only hardware by combining:
1. Instant pre-flight refusal checks (unknown statutes, low retrieval gates).
2. A persistent verified answer cache (exact + high-similarity semantic lookup).
3. Pre-embedded statutory clause matching over retrieved provisions, passing
   the exact same strict citation and grounding validation as the LLM path.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from app.answer import (
    REFUSAL_UNGROUNDED,
    AnswerResult,
    question_grounded,
    question_names_unknown_statute,
    section_label,
    validate_payload,
)
from app.db import db_lock
from app.retrieval import (
    STOPWORDS,
    TOKEN,
    Retriever,
    SearchHit,
    SectionRecord,
    find_direct_section_matches,
    infer_document_slug_hint,
)
from app.settings import AppSettings

_CLAUSE_SPLIT = re.compile(r"(?=(?:\(\d+[A-Za-z]?\)\s))|(?<=[.;])\s+(?=[A-Z(\[])")
_LEADING_SUBSEC = re.compile(r"^\(\d+[A-Za-z]?\)\s*")
_SEMANTIC_CACHE_THRESHOLD = 0.94
_MAX_CLAUSE_CHARS = 420


def normalize_question(question: str) -> str:
    """Normalize whitespace, case, and trailing punctuation for cache lookup."""
    collapsed = " ".join(question.strip().lower().split())
    return collapsed.rstrip("?.! ")


_TITLE_NOISE = {
    "act", "acts", "rule", "rules", "regulation", "regulations",
    "digital", "information", "technology", "india", "indian",
    "short", "title", "commencement", "2000", "2011", "2023", "2025",
}


def _domain_tokens(text: str) -> set[str]:
    """Tokens for clause ranking: drops stopwords and bare statute-title noise."""
    return {
        token
        for token in TOKEN.findall(text.lower())
        if len(token) > 2 and token not in STOPWORDS and token not in _TITLE_NOISE
    }


def split_section_clauses(section: SectionRecord) -> list[str]:
    """Split a section into clean, self-contained statutory clauses."""
    body = " ".join(section.body.split()).strip()
    if not body:
        return []
    if len(body) <= 460:
        if section.heading and section.heading.lower() not in body.lower():
            return [f"{section.heading}: {body}"]
        return [body]

    parts = [part.strip() for part in _CLAUSE_SPLIT.split(body) if part and part.strip()]
    clauses: list[str] = []
    buffer = ""
    for part in parts:
        if buffer and len(buffer) < 110 and len(buffer) + 1 + len(part) <= _MAX_CLAUSE_CHARS:
            buffer = f"{buffer} {part}"
        else:
            if buffer:
                clauses.append(buffer)
            buffer = part
    if buffer:
        clauses.append(buffer)

    cleaned: list[str] = []
    for clause in clauses:
        text = clause.strip()
        if len(text) > _MAX_CLAUSE_CHARS:
            cut = text[:_MAX_CLAUSE_CHARS].rsplit(" ", 1)[0].rstrip(" ,;:")
            text = cut if len(cut) > 40 else text[:_MAX_CLAUSE_CHARS]
        text = text.rstrip(" ,;:")
        if len(text) >= 24:
            cleaned.append(text)
    if not cleaned and body:
        cleaned.append(body[:_MAX_CLAUSE_CHARS].rstrip(" ,;:"))
    return cleaned[:16]


def _format_clause_sentence(clause: str, section: SectionRecord) -> str:
    """Format one statutory clause as a clean proposition with an inline citation."""
    text = " ".join(clause.split()).strip()
    # Strip leading subsection tag like "(6) " if it stands alone awkwardly
    stripped = _LEADING_SUBSEC.sub("", text).strip()
    if stripped and len(stripped) >= 24:
        text = stripped
    # Remove trailing "; and" / "; or" / trailing punctuation
    text = re.sub(r"\s*[;:]\s*(?:and|or)\s*$", "", text, flags=re.IGNORECASE)
    text = text.rstrip(" .;:,–—-")
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    # Prefix concise heading context if it helps readability and isn't already there
    if (
        section.heading
        and len(text) < 260
        and section.heading.lower() not in text.lower()
        and not text.startswith(section.heading)
    ):
        heading = section.heading.rstrip(" .;:")
        text = f"{heading} — {text[0].lower() + text[1:]}" if len(text) > 10 else f"{heading}: {text}"
    return f"{text} [{section_label(section)}]."


@dataclass
class _ClauseEntry:
    section_id: int
    ordinal: int
    text: str


@dataclass
class _CacheEntry:
    question_norm: str
    question_raw: str
    answer: str
    citations: list[dict[str, Any]]
    embedding: np.ndarray


class SmallBrain:
    """Fast local legal brain backed by pre-embedded clauses and verified memory."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        retriever: Retriever,
        settings: AppSettings,
    ) -> None:
        self.connection = connection
        self.retriever = retriever
        self.settings = settings
        self._lock = threading.RLock()
        self._corpus_sig = self._compute_corpus_sig()
        self._clauses_by_section: dict[int, list[tuple[str, np.ndarray]]] = {}
        self._cache_by_norm: dict[str, _CacheEntry] = {}
        self._cache_list: list[_CacheEntry] = []
        self._cache_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)

        self._load_clauses()
        self._load_cache()

    def _compute_corpus_sig(self) -> str:
        with db_lock(self.connection):
            rows = self.connection.execute(
                "SELECT id, content_hash FROM sections ORDER BY id"
            ).fetchall()
        digest = hashlib.sha256()
        digest.update(self.settings.embeddings.model.encode("utf-8"))
        for row in rows:
            digest.update(f"{row['id']}:{row['content_hash']};".encode("utf-8"))
        return digest.hexdigest()[:24]

    def _load_clauses(self) -> None:
        """Load any pre-computed clause vectors from SQLite; missing ones build lazily."""
        if not self.retriever.sections or self.retriever.chunk_count == 0:
            return
        model_name = self.settings.embeddings.model
        with db_lock(self.connection):
            existing_rows = self.connection.execute(
                """
                SELECT section_id, ordinal, clause_text, embedding, model_name
                FROM brain_clauses
                ORDER BY section_id, ordinal
                """
            ).fetchall()

        valid_ids = set(self.retriever.sections)
        stale = False
        for row in existing_rows:
            sid = int(row["section_id"])
            if str(row["model_name"]) != model_name or sid not in valid_ids:
                stale = True
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            self._clauses_by_section.setdefault(sid, []).append(
                (str(row["clause_text"]), vec)
            )
        if stale:
            with db_lock(self.connection):
                self.connection.execute(
                    "DELETE FROM brain_clauses WHERE model_name != ?", (model_name,)
                )
                self.connection.commit()

    def _clauses_for_section(self, section: SectionRecord) -> list[tuple[str, np.ndarray]]:
        """Return clause vectors for one section, encoding and persisting lazily once."""
        with self._lock:
            cached = self._clauses_by_section.get(section.id)
            if cached is not None:
                return cached

        raw_clauses = split_section_clauses(section)
        if not raw_clauses:
            return []
        vecs = self.retriever._model.encode(
            raw_clauses,
            batch_size=self.settings.embeddings.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        items: list[tuple[str, np.ndarray]] = []
        model_name = self.settings.embeddings.model
        for txt, v in zip(raw_clauses, vecs):
            arr = np.asarray(v, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr = arr / norm
            items.append((txt, arr))

        try:
            with db_lock(self.connection):
                self.connection.execute(
                    "DELETE FROM brain_clauses WHERE section_id = ?", (section.id,)
                )
                for ordinal, (txt, arr) in enumerate(items):
                    self.connection.execute(
                        """
                        INSERT INTO brain_clauses
                            (section_id, ordinal, clause_text, embedding, model_name)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (section.id, ordinal, txt, arr.tobytes(), model_name),
                    )
                self.connection.commit()
        except sqlite3.Error:
            pass

        with self._lock:
            self._clauses_by_section[section.id] = items
        return items

    def _load_cache(self) -> None:
        model_name = self.settings.embeddings.model
        with db_lock(self.connection):
            rows = self.connection.execute(
                """
                SELECT question_norm, question_raw, embedding, answer, citations_json
                FROM brain_cache
                WHERE corpus_sig = ? AND embedding_model = ?
                ORDER BY hit_count DESC, id DESC
                LIMIT 1000
                """,
                (self._corpus_sig, model_name),
            ).fetchall()

        entries: list[_CacheEntry] = []
        for row in rows:
            try:
                citations = json.loads(str(row["citations_json"]))
            except json.JSONDecodeError:
                continue
            if not isinstance(citations, list):
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            entry = _CacheEntry(
                question_norm=str(row["question_norm"]),
                question_raw=str(row["question_raw"]),
                answer=str(row["answer"]),
                citations=citations,
                embedding=vec,
            )
            entries.append(entry)
            self._cache_by_norm[entry.question_norm] = entry

        self._cache_list = entries
        if entries:
            self._cache_matrix = np.vstack([e.embedding for e in entries]).astype(np.float32)
        else:
            self._cache_matrix = np.empty((0, 0), dtype=np.float32)

    @property
    def stats(self) -> dict[str, int]:
        return {
            "clauses": sum(len(v) for v in self._clauses_by_section.values()),
            "cached_answers": len(self._cache_list),
        }

    def remember(
        self,
        question: str,
        answer: str,
        citations: list[SectionRecord],
        question_vec: np.ndarray | None = None,
    ) -> None:
        """Persist a verified supported answer into the Small Brain memory."""
        if not answer.strip() or not citations:
            return
        qnorm = normalize_question(question)
        if not qnorm:
            return
        if question_vec is None:
            question_vec = self.retriever.encode_query(question)
        arr = np.asarray(question_vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        cit_payload = [
            {"doc": section.short_name, "section": section.number}
            for section in citations
        ]
        try:
            with db_lock(self.connection):
                self.connection.execute(
                    """
                    INSERT INTO brain_cache
                        (question_norm, question_raw, embedding, answer,
                         citations_json, corpus_sig, embedding_model)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(question_norm, corpus_sig, embedding_model)
                    DO UPDATE SET
                        answer = excluded.answer,
                        citations_json = excluded.citations_json,
                        hit_count = brain_cache.hit_count + 1
                    """,
                    (
                        qnorm,
                        question,
                        arr.tobytes(),
                        answer,
                        json.dumps(cit_payload, ensure_ascii=False),
                        self._corpus_sig,
                        self.settings.embeddings.model,
                    ),
                )
                self.connection.commit()
        except sqlite3.Error:
            return

        with self._lock:
            entry = _CacheEntry(
                question_norm=qnorm,
                question_raw=question,
                answer=answer,
                citations=cit_payload,
                embedding=arr,
            )
            is_new = qnorm not in self._cache_by_norm
            self._cache_by_norm[qnorm] = entry
            if is_new:
                self._cache_list.append(entry)
                if self._cache_matrix.size == 0:
                    self._cache_matrix = arr.reshape(1, -1)
                else:
                    self._cache_matrix = np.vstack([self._cache_matrix, arr.reshape(1, -1)])

    def lookup_memory(
        self, question: str, hits: list[SearchHit], query_vec: np.ndarray
    ) -> AnswerResult | None:
        """Return a cached verified answer on exact or high-similarity paraphrase match."""
        qnorm = normalize_question(question)
        hint_slug = infer_document_slug_hint(question)
        direct = find_direct_section_matches(self.retriever.sections, question)
        direct_ids = {s.id for s in direct}

        candidate: _CacheEntry | None = None
        with self._lock:
            if qnorm in self._cache_by_norm:
                candidate = self._cache_by_norm[qnorm]
            elif self._cache_matrix.size > 0 and self._cache_matrix.shape[1] == query_vec.shape[0]:
                sims = self._cache_matrix @ query_vec
                best_idx = int(np.argmax(sims))
                if float(sims[best_idx]) >= _SEMANTIC_CACHE_THRESHOLD:
                    candidate = self._cache_list[best_idx]

        if candidate is None:
            return None

        # Verify against current retrieved hits and strict validator
        try:
            supported, clean_answer, resolved_cits, dropped = validate_payload(
                {
                    "answer": candidate.answer,
                    "citations": candidate.citations,
                    "supported": True,
                },
                hits,
            )
        except Exception:
            return None

        if not supported or not resolved_cits:
            return None
        if hint_slug and not any(s.document_slug == hint_slug for s in resolved_cits):
            return None
        if direct_ids and not (direct_ids & {s.id for s in resolved_cits}):
            return None
        if not question_grounded(question, resolved_cits):
            return None

        return AnswerResult(
            question=question,
            supported=True,
            answer=clean_answer,
            citations=resolved_cits,
            retrieved=hits,
            dropped_citations=dropped,
            model=f"small-brain/memory ({self.settings.embeddings.model})",
            mode_used="brain_memory",
        )

    def synthesize(
        self, question: str, hits: list[SearchHit], query_vec: np.ndarray
    ) -> AnswerResult:
        """Synthesize a concise, cited statutory answer directly from clause embeddings."""
        qtokens = _domain_tokens(question)
        qlower = question.lower()
        asks_intro_or_def = any(
            w in qlower
            for w in ("define", "definition", "meaning", "short title", "commencement", "section 1", "section 2")
        )
        slug_hint = infer_document_slug_hint(question)
        direct = find_direct_section_matches(self.retriever.sections, question)
        direct_ids = {s.id for s in direct}

        scored: list[tuple[float, float, float, int, SectionRecord, str]] = []
        for rank, hit in enumerate(hits[:5], 1):
            section = hit.section
            if direct_ids and section.id not in direct_ids:
                continue
            clauses = self._clauses_for_section(section)
            if not clauses:
                continue

            heading_tokens = _domain_tokens(section.heading)
            heading_overlap = (
                len(qtokens & heading_tokens) / max(1, len(qtokens))
                if qtokens
                else 0.0
            )
            doc_bonus = 0.14 if (slug_hint and section.document_slug == slug_hint) else 0.0
            direct_bonus = 0.50 if section.id in direct_ids else 0.0
            rank_bonus = 0.05 / rank
            heading_lower = section.heading.lower()
            is_boilerplate_sec = (
                (section.number in ("1", "2") and not asks_intro_or_def)
                or (heading_lower.startswith("amendments to") and "amend" not in qlower)
            )
            intro_penalty = (
                -0.14
                if (is_boilerplate_sec and section.id not in direct_ids)
                else 0.0
            )

            for clause_idx, (clause_text, clause_vec) in enumerate(clauses):
                sem = float(clause_vec @ query_vec)
                ctokens = _domain_tokens(clause_text)
                lex = len(qtokens & ctokens) / max(1, len(qtokens)) if qtokens else 0.0
                # Mild operative-clause tiebreaker only when a direct lookup lacks lexical tokens.
                ordinal_bonus = (
                    0.025 / (clause_idx + 1)
                    if (section.id in direct_ids and lex == 0.0)
                    else 0.0
                )
                total = (
                    0.56 * sem
                    + 0.24 * lex
                    + 0.18 * heading_overlap
                    + doc_bonus
                    + direct_bonus
                    + rank_bonus
                    + intro_penalty
                    + ordinal_bonus
                )
                scored.append((total, sem, lex, rank, section, clause_text))

        if not scored:
            return AnswerResult(
                question=question,
                supported=False,
                answer="",
                citations=[],
                retrieved=hits,
                refusal_reason="no clause text available in retrieved sections",
                refusal_code=REFUSAL_UNGROUNDED,
                model="small-brain",
                mode_used="small_brain",
            )

        scored.sort(key=lambda item: -item[0])
        top_score, top_sem, top_lex, _, top_section, top_clause = scored[0]

        chosen: list[tuple[SectionRecord, str]] = [(top_section, top_clause)]
        # Add at most one complementary clause from a closely-scored second section
        for sc, sem, lex, _, sec, cl in scored[1:]:
            if (
                sec.id != top_section.id
                and sc >= top_score - 0.045
                and sem >= 0.65
                and (lex >= 0.25 or sec.id in direct_ids)
            ):
                chosen.append((sec, cl))
                break
        # Or add a second distinct clause from the same section if concise
        if len(chosen) == 1:
            for sc, sem, lex, _, sec, cl in scored[1:]:
                if (
                    sec.id == top_section.id
                    and cl != top_clause
                    and sc >= top_score - 0.06
                    and len(top_clause) + len(cl) <= 580
                ):
                    chosen.append((sec, cl))
                    break

        sentences: list[str] = []
        cit_items: list[dict[str, str]] = []
        seen_cits: set[int] = set()
        for sec, cl in chosen:
            sentences.append(_format_clause_sentence(cl, sec))
            if sec.id not in seen_cits:
                seen_cits.add(sec.id)
                cit_items.append({"doc": sec.short_name, "section": sec.number})

        raw_answer = " ".join(sentences)
        supported, clean_answer, resolved_cits, dropped = validate_payload(
            {"answer": raw_answer, "citations": cit_items, "supported": True},
            hits,
        )
        if not supported or not resolved_cits or not question_grounded(question, resolved_cits):
            return AnswerResult(
                question=question,
                supported=False,
                answer="",
                citations=[],
                retrieved=hits,
                refusal_reason="no cited section shares meaningful wording with the question",
                refusal_code=REFUSAL_UNGROUNDED,
                model="small-brain",
                mode_used="small_brain",
            )

        return AnswerResult(
            question=question,
            supported=True,
            answer=clean_answer,
            citations=resolved_cits,
            retrieved=hits,
            dropped_citations=dropped,
            model=f"small-brain ({self.settings.embeddings.model})",
            mode_used="small_brain",
        )

    def answer(
        self,
        question: str,
        hits: list[SearchHit],
    ) -> AnswerResult:
        """Answer a question via Small Brain memory or clause synthesis."""
        unknown = question_names_unknown_statute(question, self.retriever)
        if unknown is not None:
            return AnswerResult(
                question=question,
                supported=False,
                answer="",
                citations=[],
                retrieved=hits,
                refusal_reason=f"the library does not contain {unknown}",
                refusal_code=REFUSAL_UNGROUNDED,
                model="small-brain",
                mode_used="gate",
            )

        query_vec = self.retriever.encode_query(question)
        cached = self.lookup_memory(question, hits, query_vec)
        if cached is not None:
            return cached

        result = self.synthesize(question, hits, query_vec)
        if result.supported:
            self.remember(question, result.answer, result.citations, query_vec)
        return result
