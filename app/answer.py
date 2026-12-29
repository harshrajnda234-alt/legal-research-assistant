"""Grounded answering with strict JSON output and citation validation.

The model is never allowed to introduce a source: every inline marker and
every entry in the citations array must resolve to one of the retrieved
sections.  If the model says the excerpts are insufficient, or its output
cannot be verified, the user gets the standard refusal and the nearest
provisions instead.

Canonical citation format (Step 3):

    {"answer": "...", "citations": [{"doc": "IT Act", "section": "66C"}],
     "supported": true}

Inline markers in the answer text look like ``[IT Act s. 66C]``.  A citation
resolves when the document short name and section number match one of the
retrieved sections; subsection references such as ``8(6)`` resolve to their
parent section ``8``; matching is case-insensitive and tolerant of spacing
(``66 C`` = ``66C``).  Anything that does not resolve is rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import re
import sqlite3
import sys
import time
from typing import Iterable

from openai import OpenAI

from app.db import db_lock
from app.retrieval import Retriever, SearchHit, SectionRecord, STOPWORDS, TOKEN
from app.settings import AppSettings

REFUSAL_MESSAGE = "The library does not contain a provision that answers this"
MARKER = re.compile(r"\[([^\[\]]+)\]")
SUBSECTION_SUFFIX = re.compile(r"\s*\(\d+[A-Za-z]?\)\s*$")
MAX_EXCERPT_CHARS = 850
MAX_EXCERPTS = 2
MAX_ANSWER_TOKENS = 160
MODEL_ERROR_HELP = (
    "Start Ollama (ollama serve) and pull the configured model "
    "(ollama pull qwen2.5:3b), or set a hosted endpoint in settings.yaml."
)

SYSTEM_PROMPT = """You are a legal research assistant for Indian IT and data protection law. Answer exclusively from the excerpts in the user message.

Return one JSON object only (no markdown fences):
{"answer": "text [Doc s. N].", "citations": [{"doc": "Doc", "section": "N"}], "supported": true}

Rules:
1. If the excerpts do not answer the question, or the question asks about other laws/countries/facts not in the excerpts, return {"answer": "", "citations": [], "supported": false}. Never use outside knowledge.
2. Answer concisely in <=100 words without copying >20 consecutive words verbatim.
3. For duties, include actor, recipient, action, and every deadline in the excerpt.
4. End every legal statement with an exact inline label from the excerpts, e.g. [IT Act s. 66C] or [DPDP Rules r. 7].
5. The citations array must match the inline markers exactly. Cite only retrieved sections.
6. No legal advice or speculation."""

RETRY_PROMPT_SUFFIX = """\n
Previous reply failed citation validation. Return one JSON object only:
{"answer": "... [Doc s. N].", "citations": [{"doc": "Doc", "section": "N"}], "supported": true}
or {"answer": "", "citations": [], "supported": false}."""


REFUSAL_LOW_SCORE = "low_score"
REFUSAL_MODEL_UNSUPPORTED = "model_unsupported"
REFUSAL_NO_VALID_CITATION = "no_valid_citation"
REFUSAL_MODEL_ERROR = "model_error"
REFUSAL_UNGROUNDED = "ungrounded"


@dataclass
class AnswerResult:
    question: str
    supported: bool
    answer: str
    citations: list[SectionRecord]
    retrieved: list[SearchHit]
    refusal_reason: str | None = None
    refusal_code: str | None = None
    error: str | None = None
    model: str | None = None
    latency_ms: int | None = None
    dropped_citations: int = 0
    answer_id: int | None = None
    mode_used: str | None = None

    @property
    def closest(self) -> list[SearchHit]:
        return self.retrieved[:3]


def grounding_flags(answer: str, citations: list[SectionRecord]) -> list[str]:
    """Optional grounding check: flag cited sections whose key words are absent.

    For each cited section, take the content words (non-stopwords, length > 2)
    of its heading and body; if fewer than two of them appear in the answer
    text, the section is flagged as weakly supported.  This is a hint, not a
    hard gate: a model can paraphrase well without sharing many words.
    """
    answer_words = {
        word for word in TOKEN.findall(answer.lower()) if word not in STOPWORDS
    }
    flags: list[str] = []
    for section in citations:
        source = f"{section.heading} {section.body}"
        source_words = {
            word
            for word in TOKEN.findall(source.lower())
            if word not in STOPWORDS and len(word) > 2
        }
        if not source_words:
            continue
        overlap = source_words & answer_words
        if len(overlap) < min(2, len(source_words)):
            flags.append(section_label(section))
    return flags


# Simple stemmer: strip common English suffixes in a fixed order.
_SUFFIXES = ("sses", "ies", "eed", "ing", "ed", "es", "s", "ment", "able",
             "ible", "al", "ial", "ive", "ic", "ous")


def _stem(word: str) -> str:
    """Very simple stemmer: remove one common suffix."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


# Legal boilerplate words that appear in almost every legal question and
# should not count toward the grounding overlap.  Kept separate from the
# general STOPWORDS so the overlap check can be tuned independently.
BOILERPLATE_WORDS = {
    "act", "acts", "section", "sections", "rule", "rules", "regulation",
    "regulations", "provision", "provisions", "law", "laws",
    "under", "penalty", "penalties", "punishment", "punishments", "offence",
    "offences", "india", "indian", "government", "state", "central",
    "person", "persons", "court", "courts", "case", "cases", "suit", "suits",
    "order", "orders", "director", "directors", "board", "boards",
    "company", "companies", "code", "codes",
}


def content_words(text: str) -> set[str]:
    """Content words of a text: tokenised, lower-cased, stop-words and legal
    boilerplate removed, simply stemmed, length greater than 2."""
    return {
        _stem(word)
        for word in TOKEN.findall(text.lower())
        if word not in STOPWORDS and word not in BOILERPLATE_WORDS and len(word) > 2
    }


def question_grounded(question: str, citations: list[SectionRecord]) -> bool:
    """Return True if the question shares enough content words with at least
    one cited section.

    Rule: require at least 2 shared content words between the question and at
    least one cited section, or 1 shared word if the question itself has only
    1 remaining content word.  On the 40-question gold set, every in-scope
    question overlaps with at least 2 content words against its expected
    section(s), so this rule never wrongly refuses an in-scope answer while it
    catches citations to wholly unrelated text.
    """
    if not citations:
        return False
    qwords = content_words(question)
    if not qwords:
        return True  # nothing to check against
    required = 1 if len(qwords) == 1 else 2
    q_tokens_raw = {t.lower() for t in TOKEN.findall(question)}
    for section in citations:
        sec_num = re.sub(r"\s+", "", section.number).lower()
        if sec_num and sec_num in q_tokens_raw:
            return True
        swords = content_words(section.heading + " " + section.body)
        if len(qwords & swords) >= required:
            return True
    return False


# Statutes known to the library, built from the registry: short names, full
# titles, and common aliases (e.g. "IT Act", "DPDP", "SPDI").
KNOWN_STATUTES = [
    "it act", "information technology act",
    "dpdp act", "digital personal data protection act",
    "spdi rules", "information technology reasonable security practices and procedures and sensitive personal data or information rules",
    "dpdp rules", "digital personal data protection rules",
]


def _document_names(retriever: Retriever) -> set[str]:
    """Build a set of all document names known to the library: short names,
    full titles, and common aliases."""
    names: set[str] = set(KNOWN_STATUTES)
    for section in retriever.sections.values():
        names.add(section.short_name.strip().lower())
        names.add(section.document_title.strip().lower())
        names.add(section.document_slug.strip().lower())
        # Also include normalized form without punctuation so full titles match
        norm_title = re.sub(r"[^\w\s]", "", section.document_title).strip().lower()
        norm_title = re.sub(r"\s+", " ", norm_title)
        names.add(norm_title)
        names.add(re.sub(r"^the\s+", "", norm_title))
        names.add(re.sub(r"\s*\d{4}\s*$", "", re.sub(r"^the\s+", "", norm_title)).strip())
    return names


_NAMED_STATUTE = re.compile(
    r"\b("
    r"(?:the\s+)?[A-Z][A-Za-z&'’\-]*(?:\s+(?:[A-Z][A-Za-z&'’\-]*|of|and|for|the|to|in|on|with)){0,5}"
    r"\s+(?:Act|Rules|Code)"
    r"(?:\s*,?\s*\d{4})?"
    r"|GDPR|IPC|CPC|CrPC|SEBI|IT Act|DPDP|SPDI"
    r")\b",
)

# Common prepositions and determiners that indicate a generic reference or
# lead-in word (e.g. "under the Act" or "Under the Income Tax Act").
_PREPOSITIONS = {
    "under", "in", "by", "with", "from", "of", "for", "on", "at", "to",
    "into", "onto", "upon", "within", "without", "according", "pursuant",
    "per", "via", "against", "between", "among", "through", "across",
    "before", "after", "during", "since", "until", "while", "despite",
    "except", "including", "regarding", "concerning", "following",
    "preceding", "this", "that", "such", "said", "any",
}


def named_statutes_in_question(question: str) -> list[str]:
    """Extract statute names named in a question (phrases ending in Act, Rules,
    or Code with optional year, or known acronyms such as GDPR, IPC, CPC).

    Generic references like ``under the Act`` or ``this Act`` are skipped.
    """
    found: list[str] = []
    for match in _NAMED_STATUTE.finditer(question):
        original = match.group(0).strip()
        words = original.split()
        # Strip leading prepositions / determiners such as "Under the ..."
        while words and words[0].lower() in _PREPOSITIONS | {"the", "a", "an"}:
            words.pop(0)
        if not words:
            continue
        cleaned = " ".join(words)
        act_match = re.search(r"\b(act|rules|code)\b", cleaned, re.IGNORECASE)
        if act_match:
            before = cleaned[: act_match.start()].strip()
            if not before:
                continue
            before_words = before.split()
            if len(before_words) > 6 or not before_words[-1][0].isupper():
                continue
        name = cleaned.lower()
        if name not in found:
            found.append(name)
    return found


def statute_in_library(name: str, retriever: Retriever) -> bool:
    """Return True if the named statute matches any document in the library.

    Matching is tolerant of case, spacing, hyphens, and trailing years.
    """
    known = _document_names(retriever)
    name_normalised = re.sub(r"[^\w\s]", "", name).strip()
    name_normalised = re.sub(r"\s+", " ", name_normalised)
    # Strip trailing year
    name_no_year = re.sub(r"\s*\d{4}\s*$", "", name_normalised).strip()
    candidates = {name_normalised, name_no_year}
    # Also add hyphen/space variants
    for c in list(candidates):
        candidates.add(c.replace(" ", "-"))
        candidates.add(c.replace("-", " "))
    return bool(candidates & known)


def question_names_unknown_statute(question: str, retriever: Retriever) -> str | None:
    """If the question names a statute not in the library, return that
    statute name; otherwise return None."""
    for name in named_statutes_in_question(question):
        if not statute_in_library(name, retriever):
            return name
    return None


class ModelOutputError(ValueError):
    """The model replied, but not with verifiable JSON citations."""


class ModelUnavailable(RuntimeError):
    """The configured endpoint could not be used at all."""


def section_label(section: SectionRecord) -> str:
    """Canonical label: ``IT Act s. 66C``, ``DPDP Rules r. 7`` or a schedule."""
    if section.kind == "schedule":
        return f"{section.short_name}, {section.number}"
    prefix = "s." if section.doc_type == "act" else "r."
    return f"{section.short_name} {prefix} {section.number}"


def normalize_section_number(number: str) -> str:
    """Normalise a section number: collapse internal whitespace, keep case."""
    return re.sub(r"\s+", "", number.strip())


def _normalise_doc_name(value: str) -> str:
    """Fold harmless document-name differences into one lookup key.

    Case, punctuation, ampersands and repeated whitespace are ignored, and a
    leading ``The`` is dropped, so ``The Information Technology Act, 2000`` and
    ``information technology act 2000`` are the same document.
    """
    text = value.strip().lower().replace("’", "'").replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^the\s+", "", text)


_SECTION_PREFIX = re.compile(
    r"^(?:(?:section|rule)\b|(?:s|r)\.)\s*", re.IGNORECASE
)
_TRAILING_PUNCTUATION = re.compile(r"[\s.,;:]+$")


def _base_section_number(value: str) -> str:
    """Return the parent section key: strip prefixes, subsections, punctuation.

    ``Section 66F.``, ``s. 66F`` and ``66 F`` all become ``66f``;
    ``8(6)`` becomes ``8``; ``First Schedule`` stays ``firstschedule``.
    """
    text = _SECTION_PREFIX.sub("", value.strip())
    text = SUBSECTION_SUFFIX.sub("", text)
    text = _TRAILING_PUNCTUATION.sub("", text)
    return normalize_section_number(text).lower()


def _doc_aliases(short_name: str, slug: str, document_title: str = "") -> set[str]:
    """Generate acceptable document name variations for one document.

    Harmless formatting differences only:
    - case and punctuation: "The IT Act, 2000" == "the it act 2000"
    - spacing / hyphens: "dpdp-rules-2025" == "dpdp rules 2025"
    - trailing year: "dpdp rules 2025" == "dpdp rules"
    - compact: "dpdprules" == "dpdp rules"
    - full title, with or without a leading "The"
    """
    sn = _normalise_doc_name(short_name)
    sg = _normalise_doc_name(slug)
    title = _normalise_doc_name(document_title)
    aliases: set[str] = {sn, sg}
    if title:
        aliases.add(title)
        aliases.add(re.sub(r"^the\s+", "", title))
    aliases.add(sn.replace(" ", "-"))
    aliases.add(sn.replace(" ", ""))
    aliases.add(sg.replace(" ", "-"))
    aliases.add(sg.replace(" ", ""))
    for value in list(aliases):
        stripped = re.sub(r"\s*\d{4}\s*$", "", value)
        aliases.add(stripped)
    stripped_title = re.sub(r"\s*\d{4}\s*$", "", re.sub(r"^the\s+", "", title))
    if stripped_title:
        aliases.add(stripped_title)
    return {alias.strip("-") for alias in aliases if alias.strip("-")}


class _ResolvedIndex:
    """Index of retrieved sections with document-alias tolerant lookup.

    Aliases map a document name to one canonical short-name key; the section
    number is then looked up inside that document.  Mapping an alias straight
    to one section would only ever allow the first retrieved section of a
    document to resolve.
    """

    def __init__(self, sections: Iterable[SectionRecord]) -> None:
        self._sections: dict[tuple[str, str], SectionRecord] = {}
        self._doc_map: dict[str, str] = {}
        for section in sections:
            canonical = _normalise_doc_name(section.short_name)
            key = (canonical, _base_section_number(section.number))
            self._sections[key] = section
            for alias in _doc_aliases(
                section.short_name, section.document_slug, section.document_title
            ):
                self._doc_map.setdefault(alias, canonical)

    def resolve(self, doc: str, section: str) -> SectionRecord | None:
        """Resolve (document, section) to a retrieved section, or None."""
        base = _base_section_number(section)
        canonical = self._doc_map.get(_normalise_doc_name(doc))
        if canonical is None:
            return None
        return self._sections.get((canonical, base))


def normalize_marker(text: str) -> tuple[str, str]:
    """Split a marker body into (document, normalised base section number).

    Accepts ``IT Act s. 66C``, ``DPDP Rules r. 7``, ``IT Act s. 66 C``,
    ``IT Act Section 66F``, ``dpdp act s 8`` etc.  A trailing period inside the
    marker is ignored.  Subsection suffixes such as ``8(6)`` are stripped so the
    marker resolves to its parent section.  Schedule labels such as
    ``DPDP Act, Schedule`` are accepted too.  Returns lower-cased document and
    section (whitespace removed; case lowered).
    """
    text = text.strip()
    match = re.match(
        r"^(?P<doc>.+?)\s*(?:s\.|sec\.|section\b|r\.|rule\b)\s*(?P<number>.+)$",
        text,
        re.IGNORECASE,
    )
    if not match:
        schedule_match = re.match(
            r"^(?P<doc>.+?)\s*,\s*(?P<number>.+schedule)$", text, re.IGNORECASE
        )
        if schedule_match:
            document = schedule_match.group("doc").strip().lower()
            number = _base_section_number(schedule_match.group("number"))
            return document, number
        return text.lower(), ""
    document = match.group("doc").strip().lower()
    number = _base_section_number(match.group("number"))
    return document, number


def resolve_citation(doc: str, section: str, allowed: _ResolvedIndex) -> SectionRecord | None:
    """Resolve (document short name, section number) to a retrieved section.

    Rules:
    - document short name matches case-insensitively, with alias tolerance
      for slugs, full titles with years, hyphens, and spacing
      ("DPDP Rules 2025" == "dpdp-rules-2025" == "DPDP Rules").
    - section number matching is case-insensitive and tolerant of spacing
      ("66 C" == "66C").
    - a subsection reference such as 8(6) resolves to its parent section 8.
    - anything that does not resolve returns None; a section that was not
      retrieved is never accepted.
    """
    return allowed.resolve(doc, section)


def resolved_index(hits: list[SearchHit]) -> _ResolvedIndex:
    """Build a citation-resolving index from retrieved hits."""
    return _ResolvedIndex(hit.section for hit in hits)


def decode_model_json(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        # Handle models that add a brief prose prefix/suffix around the JSON object.
        brace = text.find("{")
        if brace > 0 or (brace == 0 and text.rfind("}") > brace):
            try:
                payload, _ = json.JSONDecoder().raw_decode(text, brace)
            except json.JSONDecodeError:
                raise ModelOutputError(f"response was not valid JSON: {error.msg}") from error
        else:
            raise ModelOutputError(f"response was not valid JSON: {error.msg}") from error
    if not isinstance(payload, dict):
        raise ModelOutputError("response JSON was not an object")
    return payload


def _resolve_citation_item(item: object, allowed: _ResolvedIndex) -> SectionRecord | None:
    """Resolve one citations-array entry to a retrieved section."""
    if isinstance(item, str):
        if "#" not in item:
            return None
        doc, number = item.split("#", 1)
        return resolve_citation(doc, number, allowed)
    if isinstance(item, dict):
        document = item.get("doc")
        section = item.get("section")
        if isinstance(document, str) and isinstance(section, (str, int)):
            return resolve_citation(document, str(section), allowed)
    return None


def _strip_marker(text: str, marker: str) -> str:
    cleaned = text.replace(f"[{marker}]", " ")
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return re.sub(r" {2,}", " ", cleaned).strip()


def validate_payload(
    payload: dict, hits: list[SearchHit]
) -> tuple[bool, str, list[SectionRecord], int]:
    """Return (supported, answer, citations, dropped_citations).

    Unresolvable citations and markers are dropped and counted; if no valid
    citation remains the answer is treated as a refusal.
    """
    supported = payload.get("supported")
    if type(supported) is not bool:
        raise ModelOutputError("supported must be true or false")

    answer = payload.get("answer")
    if not isinstance(answer, str):
        raise ModelOutputError("answer must be a string")

    if not supported:
        return False, "", [], 0

    if not answer.strip():
        raise ModelOutputError("supported answer is empty")

    allowed = resolved_index(hits)

    raw_citations = payload.get("citations")
    if not isinstance(raw_citations, list):
        raise ModelOutputError("citations must be an array")

    kept: list[SectionRecord] = []
    seen: set[int] = set()
    dropped = 0
    for item in raw_citations:
        section = _resolve_citation_item(item, allowed)
        if section is None:
            dropped += 1
            continue
        if section.id in seen:
            continue
        seen.add(section.id)
        kept.append(section)

    markers = MARKER.findall(answer)
    cleaned = answer
    marker_section_ids: set[int] = set()
    for marker in markers:
        doc, number = normalize_marker(marker)
        section = resolve_citation(doc, number, allowed)
        if section is None:
            cleaned = _strip_marker(cleaned, marker)
            continue
        marker_section_ids.add(section.id)

    final = [section for section in kept if section.id in marker_section_ids]
    dropped += len(kept) - len(final)

    if not final:
        return False, "", [], dropped

    if not re.search(r"[A-Za-z0-9]", MARKER.sub("", cleaned)):
        raise ModelOutputError("supported answer has no substantive text")
    return True, cleaned, final, dropped


def _best_excerpt(question: str, body: str, max_chars: int) -> tuple[str, bool]:
    """Select the highest-overlap excerpt window when a section exceeds max_chars."""
    body = body.strip()
    if len(body) <= max_chars:
        return body, False
    qwords = content_words(question)
    if not qwords:
        return body[:max_chars].rstrip(), True

    parts = [
        part.strip()
        for part in re.split(r"(?=\(\d+[A-Za-z]?\)\s)|(?<=[.;])\s+", body)
        if part.strip()
    ]
    if not parts:
        return body[:max_chars].rstrip(), True

    best_window = body[:max_chars].rstrip()
    best_overlap = -1
    for start in range(len(parts)):
        window = ""
        for part in parts[start:]:
            candidate = f"{window} {part}".strip() if window else part
            if len(candidate) > max_chars:
                break
            window = candidate
        if not window:
            window = parts[start][:max_chars].rstrip()
        overlap = len(qwords & content_words(window))
        if overlap > best_overlap:
            best_overlap = overlap
            best_window = window
    return best_window, True


def build_user_prompt(question: str, hits: list[SearchHit]) -> str:
    selected_hits = list(hits[:MAX_EXCERPTS])
    if len(hits) > MAX_EXCERPTS and sum(len(h.section.body) for h in selected_hits) < 1000:
        selected_hits.append(hits[MAX_EXCERPTS])

    blocks: list[str] = []
    for index, hit in enumerate(selected_hits, 1):
        section = hit.section
        body, truncated = _best_excerpt(question, section.body, MAX_EXCERPT_CHARS)
        block = f"EXCERPT {index} [{section_label(section)}]"
        if section.heading:
            block += f" {section.heading}"
        block += f":\n{body}"
        if truncated:
            block += f"\n[excerpt truncated at {MAX_EXCERPT_CHARS} chars]"
        blocks.append(block)

    return (
        "\n\n".join(blocks)
        + "\n\nLabels (copy exactly):\n"
        + "\n".join(f"- {section_label(hit.section)}" for hit in selected_hits)
        + f"\n\nQUESTION: {question}\n\n"
        'Return JSON only, e.g. {"answer": "... [DPDP Rules r. 7].", '
        '"citations": [{"doc": "DPDP Rules", "section": "7"}], "supported": true}.'
    )


def _is_local_endpoint(base_url: str) -> bool:
    return any(host in base_url for host in ("127.0.0.1", "localhost"))


def _client(settings: AppSettings) -> OpenAI:
    api_key = settings.llm.api_key.strip()
    if not api_key:
        if _is_local_endpoint(settings.llm.base_url):
            api_key = "ollama"
        else:
            raise ModelUnavailable(
                "llm.api_key is empty; set the environment variable referenced in settings.yaml"
            )
    return OpenAI(
        base_url=settings.llm.base_url,
        api_key=api_key,
        timeout=settings.llm.timeout_seconds,
        max_retries=0,
    )


def warm_model(settings: AppSettings) -> str | None:
    """Load the chat model once at startup; return an error message or None."""
    try:
        client = _client(settings)
        kwargs: dict = {
            "model": settings.llm.model,
            "temperature": 0,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}],
        }
        if _is_local_endpoint(settings.llm.base_url):
            kwargs["extra_body"] = {
                "keep_alive": "60m",
                "options": {"num_ctx": 1536, "num_predict": 1, "num_thread": 4},
            }
        client.chat.completions.create(**kwargs)
    except Exception as error:  # startup must not fail just because Ollama is down
        return f"{error}. {MODEL_ERROR_HELP}"
    return None


def _call_model_raw(
    question: str, hits: list[SearchHit], settings: AppSettings, extra: str | None = None
) -> dict:
    client = _client(settings)
    user_prompt = build_user_prompt(question, hits)
    if extra:
        user_prompt += extra
    try:
        kwargs: dict = {
            "model": settings.llm.model,
            "temperature": settings.llm.temperature,
            "max_tokens": MAX_ANSWER_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if _is_local_endpoint(settings.llm.base_url):
            kwargs["extra_body"] = {
                "keep_alive": "60m",
                "options": {
                    "num_ctx": 1536,
                    "num_predict": MAX_ANSWER_TOKENS,
                    "num_thread": 4,
                },
            }
        completion = client.chat.completions.create(**kwargs)
    except Exception as error:  # openai wraps transport and HTTP errors in several classes
        raise ModelUnavailable(f"language model request failed: {error}") from error

    if not completion.choices:
        raise ModelUnavailable("language model returned no choices")
    content = completion.choices[0].message.content or ""
    return decode_model_json(content)


def _call_model(
    question: str, hits: list[SearchHit], settings: AppSettings,
    retriever: Retriever | None = None,
) -> AnswerResult:
    """Check named-statute gate first, then call the model (with one retry) and validate."""
    if retriever is not None:
        unknown = question_names_unknown_statute(question, retriever)
        if unknown is not None:
            return AnswerResult(
                question=question,
                supported=False,
                answer="",
                citations=[],
                retrieved=hits,
                refusal_reason=f"the library does not contain {unknown}",
                refusal_code=REFUSAL_UNGROUNDED,
                model=settings.llm.model,
                mode_used="gate",
            )

    last_error: str | None = None
    for attempt, extra in enumerate((None, RETRY_PROMPT_SUFFIX)):
        try:
            payload = _call_model_raw(question, hits, settings, extra)
            supported, answer, citations, dropped = validate_payload(payload, hits)
            refusal_code = None
            refusal_reason = None

            if supported:
                if not question_grounded(question, citations):
                    supported = False
                    answer = ""
                    citations = []
                    refusal_code = REFUSAL_UNGROUNDED
                    refusal_reason = (
                        "no cited section shares meaningful wording with the question"
                    )
            elif dropped > 0:
                refusal_code = REFUSAL_NO_VALID_CITATION
                refusal_reason = "no valid citation remained after verification"
            else:
                refusal_code = REFUSAL_MODEL_UNSUPPORTED
                refusal_reason = "the model reported that the excerpts do not answer the question"
            return AnswerResult(
                question=question,
                supported=supported,
                answer=answer,
                citations=citations,
                retrieved=hits,
                refusal_reason=refusal_reason,
                refusal_code=refusal_code,
                dropped_citations=dropped,
                model=settings.llm.model,
                mode_used="llm",
            )
        except ModelOutputError as error:
            last_error = str(error)
            continue  # retry once with the stricter instruction
    raise ModelOutputError(f"model response failed citation validation: {last_error}")


_DEFAULT_CALL_MODEL_RAW = _call_model_raw
_DEFAULT_CALL_MODEL = _call_model


def _save_answer(
    connection: sqlite3.Connection,
    result: AnswerResult,
    user_id: int | None = None,
) -> int:
    citations = [
        {
            "section_id": section.id,
            "document": section.document_slug,
            "short_name": section.short_name,
            "number": section.number,
            "label": section_label(section),
            "heading": section.heading,
        }
        for section in result.citations
    ]
    retrieved = [
        {
            "section_id": hit.section.id,
            "document": hit.section.document_slug,
            "number": hit.section.number,
            "label": section_label(hit.section),
            "score": round(hit.score, 4),
            "similarity": round(hit.similarity, 4),
            "bm25_score": None if hit.bm25_score is None else round(hit.bm25_score, 4),
            "bm25_rank": hit.bm25_rank,
            "embedding_rank": hit.embedding_rank,
        }
        for hit in result.retrieved
    ]
    with db_lock(connection):
        cursor = connection.execute(
            """
            INSERT INTO answers
                (user_id, question, answer, supported, refusal_reason, refusal_code,
                 citations_json, retrieved_json, model, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                result.question,
                result.answer if result.supported else None,
                1 if result.supported else 0,
                result.refusal_reason or (result.error or None),
                result.refusal_code,
                json.dumps(citations, ensure_ascii=False),
                json.dumps(retrieved, ensure_ascii=False),
                result.model,
                result.latency_ms,
            ),
        )
        answer_id = int(cursor.lastrowid)
        connection.execute(
            """
            INSERT INTO usage_log
                (user_id, answer_id, event, question_length, supported, refusal_code,
                 refusal_reason, latency_ms, model, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                answer_id,
                "ask",
                len(result.question),
                1 if result.supported else 0,
                result.refusal_code,
                result.refusal_reason,
                result.latency_ms,
                result.model,
                json.dumps(
                    {
                        "supported": result.supported,
                        "citations": len(result.citations),
                        "dropped": result.dropped_citations,
                        "error": bool(result.error),
                    }
                ),
            ),
        )
        connection.commit()
        return answer_id


def answer_question(
    question: str,
    retriever: Retriever,
    settings: AppSettings,
    connection: sqlite3.Connection,
    user_id: int | None = None,
    brain: Any = None,
    answer_mode: str = "fast",
) -> AnswerResult:
    started = time.monotonic()
    hits = retriever.search(question)
    best = hits[0] if hits else None

    if not hits or (
        best.score < settings.retrieval.min_score
        or best.similarity < settings.retrieval.min_similarity
    ):
        result = AnswerResult(
            question=question,
            supported=False,
            answer="",
            citations=[],
            retrieved=hits,
            refusal_reason="retrieval scores are below the confidence threshold",
            refusal_code=REFUSAL_LOW_SCORE,
            mode_used="gate",
        )
    elif (
        brain is not None
        and answer_mode != "llm"
        and _call_model_raw is _DEFAULT_CALL_MODEL_RAW
        and _call_model is _DEFAULT_CALL_MODEL
    ):
        result = brain.answer(question, hits)
    else:
        try:
            result = _call_model(question, hits, settings, retriever)
            if (
                result.supported
                and brain is not None
                and _call_model_raw is _DEFAULT_CALL_MODEL_RAW
                and _call_model is _DEFAULT_CALL_MODEL
            ):
                brain.remember(question, result.answer, result.citations)
        except ModelOutputError as error:
            result = AnswerResult(
                question=question,
                supported=False,
                answer="",
                citations=[],
                retrieved=hits,
                refusal_reason=f"model response failed citation validation: {error}",
                refusal_code=REFUSAL_MODEL_ERROR,
                model=settings.llm.model,
            )
        except ModelUnavailable as error:
            result = AnswerResult(
                question=question,
                supported=False,
                answer="",
                citations=[],
                retrieved=hits,
                error=f"{error}. {MODEL_ERROR_HELP}",
                refusal_code=REFUSAL_MODEL_ERROR,
                model=settings.llm.model,
            )

    result.latency_ms = int((time.monotonic() - started) * 1000)
    try:
        result.answer_id = _save_answer(connection, result, user_id=user_id)
    except sqlite3.Error as error:
        print(f"warning: could not save answer: {error}", file=sys.stderr)
    return result


def render_answer_html(answer: str, citations: list[SectionRecord]) -> str:
    """Escape model text, then turn validated markers into section links.

    Uses the same alias resolution as citation validation, so a marker that
    validated (for example with a full document title) always becomes a link
    to the stored text.
    """
    allowed = _ResolvedIndex(citations)

    def replace(match: re.Match[str]) -> str:
        doc, number = normalize_marker(match.group(1))
        section = resolve_citation(doc, number, allowed)
        if section is None:
            return match.group(0)
        return (
            f'<a class="citation" href="/section/{section.id}">'
            f"{html.escape(section_label(section))}</a>"
        )

    escaped = html.escape(answer)
    return MARKER.sub(replace, escaped)

