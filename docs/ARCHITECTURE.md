# Architecture

A short map of the running system. The README covers installation, configuration
and use; this file records the internal boundaries and the complete route list.

## Request flow

```
Browser
  -> FastAPI (app/main.py)
     -> auth middleware (signed cookie, CSRF on POST)
     -> question page (GET / or POST /ask)
        -> Retriever (app/retrieval.py)
           -> FTS5 BM25 over sections_fts
           -> cosine similarity over chunk embeddings
           -> reciprocal rank fusion + score/similarity gate
        -> answer_question (app/answer.py)
           -> OpenAI-compatible /chat/completions
           -> strict JSON decode and one retry
           -> citation/marker validation, grounding check
           -> answer or standard refusal + closest three
        -> HTML render with /section/{id} links
     -> SQLite (data/library.db)
```

One process, one SQLite connection and one answer lock. Do not run multiple
uvicorn workers.

## Modules

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI application, routes, auth middleware, template context, `/healthz` |
| `app/settings.py` | Typed `settings.yaml` loader, `${ENV_VAR}` expansion, validation |
| `app/db.py` | Connection setup, schema creation, migration bootstrap |
| `app/migrate.py` | Idempotent upgrades from earlier schema versions |
| `app/parser.py` | PDF text extraction, heading/body parsing, schedules, reports |
| `app/ingest.py` | Registry loading, parse, upsert, chunk, embed, FTS maintenance |
| `app/retrieval.py` | BM25, vector search, RRF, gates, retrieval CLI |
| `app/answer.py` | Prompt, model call, JSON decode, citation resolution, refusal, HTML |
| `app/library.py` | Document trees, section-number jumps, local search |
| `app/auth.py` | scrypt hashes, signed sessions, CSRF, safe redirects |
| `app/users.py` | User administration CLI |
| `app/threads.py` | Threads, saved answers, stable pins, printable note data |
| `app/evaluation.py` | Gold-set metrics, background jobs, run storage, comparison |
| `app/evaluate.py` | Evaluation CLI (`--mode retrieval` or `--mode full`) |

## Routes

| URL | Method | Purpose |
|---|---|---|
| `/healthz` | GET | Public readiness probe: corpus state and version |
| `/login` | GET/POST | Sign in; public HTML page |
| `/register` | GET/POST | Create an account when `app.allow_registration` is true |
| `/logout` | POST | Clear the session; requires CSRF |
| `/` | GET | Question page; `?q=...` processes a question |
| `/ask` | POST | Form handler; optionally saves to a thread |
| `/library` | GET | Document list and local FTS5/number search |
| `/library/{slug}` | GET | Collapsible chapter/schedule tree |
| `/library/{slug}/jump` | GET | Resolve a section number, including `8(6)` → 8 |
| `/section/{id}` | GET | Full stored section text, neighbours and pin control |
| `/threads` | GET | List/create/rename the signed-in user's threads |
| `/threads/{id}` | GET | Conversation, notes and pins |
| `/threads/{id}/rename` | POST | Rename an owned thread |
| `/threads/{id}/notes` | POST | Save research notes |
| `/threads/{id}/delete` | GET/POST | Confirm and delete an owned thread |
| `/threads/{id}/pin` | POST | Pin a section with an optional note |
| `/threads/{id}/unpin/{pin_id}` | POST | Remove a pin |
| `/threads/{id}/note` | GET | Printable research note |
| `/pin` | POST | Pin from a section page, citation or search result |
| `/answers/{id}` | GET | Stored answer detail |
| `/answers/{id}/save` | POST | Copy a stored answer into an owned thread |
| `/evaluation` | GET/POST | Gold-set evaluation screen |
| `/evaluation/start` | POST | Start a retrieval-only or full-pipeline run |
| `/evaluation/progress/{job_id}` | GET | Background full-run progress JSON |
| `/evaluation/{job_id}/cancel` | POST | Cancel an in-progress run |
| `/usage` | GET | Recent requests and refusal/latency totals |
| `/settings` | GET | Read-only non-secret settings snapshot |

## Data model

| Table | Purpose |
|---|---|
| `documents` | Registry row per PDF: slug, title, short name, type, year, pages |
| `sections` | Citable unit: number, heading, body, parent, kind (`section`/`schedule`) |
| `chunks` | ~400-token body slices with one float32 embedding each |
| `sections_fts` | FTS5 external-content index over heading and body |
| `answers` | Every question, outcome, citations, retrieval scores, latency, model |
| `usage_log` | Request events with optional user and answer link |
| `users` | Username and salted scrypt password hash |
| `threads` | Per-user matter title, reference and research notes |
| `thread_messages` | Saved question/answer conversation; assistant rows link to `answers` |
| `pinned_sections` | Per-thread pins keyed by document short name and section number |
| `meta` | Schema version, embedding model and index metadata |
| `eval_runs` | Timestamp, mode, model, settings snapshot, metrics and per-question JSON |

## Citation resolution

`app/answer.py` uses one `_ResolvedIndex` for validation and rendering:

1. Normalise a document name: lower-case, fold punctuation, ampersands and
   whitespace, and remove a trailing year.
2. Map every acceptable alias (short name, slug, full title, compact and
   hyphenated forms) to the document's canonical short name.
3. Look up the normalised section number inside that document.
4. Strip a subsection suffix (`8(6)` → `8`) and accept schedule labels written
   as `Document, Schedule`.

The alias map points at a document, not at an individual section, so every
retrieved section of a document can resolve. Validation and HTML rendering call
the same resolver, so a marker that validates always becomes a link.
