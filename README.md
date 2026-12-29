# IT & Data Law Library

A local, installable legal research assistant for Indian information technology
and data protection law. It answers only from four notified texts, cites an
exact section for every proposition, links each citation to the stored statutory
text, and refuses rather than guessing.

This is a research aid, not legal advice.

## What it is

Ask a question in the browser. The app retrieves candidate sections from a
preloaded SQLite corpus, asks an OpenAI-compatible language model to answer
using only those excerpts, then validates every citation against the retrieved
sections before showing anything.

- **Grounded answers.** The model must return `answer`, `citations` and
  `supported`. Every citation and inline marker must match a retrieved section.
- **Working citation links.** Each validated `[DPDP Act s. 8]`-style marker
  becomes a link to `/section/{id}`, which renders the stored text of that
  provision.
- **Honest refusals.** If retrieval is weak, the model says the excerpts are
  insufficient, the output is malformed, or no citation survives validation,
  the app shows exactly:

  > The library does not contain a provision that answers this

  and lists the three closest provisions for orientation only.
- **Local library browser.** Browse documents by chapter, search exact text with
  SQLite FTS5, or jump to a section number.
- **Research threads.** Save answers to per-matter threads, pin provisions with
  notes, and print a research note containing the full text of cited and pinned
  sections.
- **Evaluation screen.** Run the bundled 40-question gold set in retrieval-only
  or full-pipeline mode and see citation accuracy, refusal rate, per-question
  results, latency, and run history.
- **Small deployment.** One Python process, one SQLite database, no external
  services except the model endpoint. The UI has no CDN or npm build step.

Four documents are included:

| Document | Short name | Ingested pages |
|---|---|---|
| The Information Technology Act, 2000 | IT Act | 7–43 |
| The Digital Personal Data Protection Act, 2023 | DPDP Act | 5–24 |
| IT (Reasonable Security Practices and Procedures and Sensitive Personal Data or Information) Rules, 2011 | SPDI Rules | 1–5 |
| Digital Personal Data Protection Rules, 2025 | DPDP Rules | 24–41 |

Source PDFs, page ranges and provenance are recorded in `corpus/documents.yaml`.
The page ranges isolate the operative English text; the SPDI PDF is a
compilation and the DPDP Rules PDF is bilingual, so only the registered pages
are read. Statutory text is reproduced as extracted; consult the official
Gazette for authoritative wording.

## Requirements

- Linux (Ubuntu/Linux Mint tested) or macOS.
- Python 3.11 or newer, including `venv` and `pip`. On Ubuntu/Mint install
  `python3-venv` if it is missing.
- At least 4 GB of free disk space for the Python environment, the embedding
  model, the language model and the database.
- Internet access during install for Python packages and the one-time
  `BAAI/bge-small-en-v1.5` embedding model download (about 130 MB).
- One OpenAI-compatible chat endpoint. The default is a local
  [Ollama](https://ollama.com/) server with `qwen2.5:3b`; a hosted API also
  works.

No API key is required for local Ollama. Keys are never written into
`settings.yaml`; use `${ENV_VAR}` references and export the value.

## Install

The release archive contains the source, the four PDFs, a prebuilt corpus
database, the evaluation set and these scripts. Unzip it, then run the installer
from the extracted directory. These commands are copy-paste ready:

```bash
unzip legal-assistant-1.1.0.zip
cd legal-assistant-1.1.0
bash install.sh
```

`install.sh` checks the Python version, creates `.venv`, installs
`requirements.txt`, and runs the corpus ingest. It is idempotent: re-running it
is safe. The first ingest downloads the embedding model once; later runs reuse
the cache and re-embed only changed sections.

Start the default language model in a second terminal:

```bash
curl -fsSL https://ollama.com/install.sh | sh   # only if Ollama is not installed
ollama pull qwen2.5:3b
ollama serve                                    # usually already running
```

Create the first account. The password is prompted twice, is not echoed, and
must be at least 8 characters. Only a salted scrypt hash is stored.

```bash
.venv/bin/python -m app.users create alice
```

Start the app:

```bash
make run
```

Open <http://127.0.0.1:8000/login> and sign in. Startup takes roughly 20–40
seconds on a CPU-only laptop while the embedding model loads; wait for
`Application startup complete` before opening the page.

On a clean machine with a warm package cache and the Ollama model already
pulled, the unzip → install → first-user → boot sequence is designed to finish
in under 15 minutes. `scripts/clean_install_test.sh` measures it end to end and
prints `PASS` or `FAIL` with elapsed seconds.

## Configure

`settings.yaml` is the single configuration file.

| Key | Meaning |
|---|---|
| `app.database` | SQLite file; default `data/library.db` |
| `app.reports_dir` | Parse audit reports written by ingest |
| `app.host`, `app.port` | Bind address and port for `make run` |
| `app.allow_registration` | `false` by default; create users with the CLI |
| `corpus.registry` | YAML registry of PDFs, page ranges and provenance |
| `embeddings.model` | Sentence-transformers model, default `BAAI/bge-small-en-v1.5` |
| `embeddings.chunk_tokens` | Target chunk size (400 tokens) |
| `llm.base_url` | OpenAI-compatible base URL, including `/v1` |
| `llm.api_key` | Literal value for local Ollama, or `${ENV_VAR}` for hosted APIs |
| `llm.model` | Model name understood by that endpoint |
| `llm.temperature` | Keep at `0` |
| `llm.timeout_seconds` | Upper bound for one answer |
| `retrieval.top_k` | Sections passed to the model |
| `retrieval.min_score` | Minimum fused RRF score for the top hit |
| `retrieval.min_similarity` | Minimum embedding cosine for the top hit |

### Local Ollama (default)

```yaml
llm:
  base_url: http://127.0.0.1:11434/v1
  api_key: ollama
  model: qwen2.5:3b
  temperature: 0
  timeout_seconds: 600
```

### Hosted OpenAI-compatible endpoint

```yaml
llm:
  base_url: https://api.openai.com/v1
  api_key: ${OPENAI_API_KEY}
  model: gpt-4o-mini
  temperature: 0
  timeout_seconds: 60
```

Export the key before starting the app:

```bash
export OPENAI_API_KEY="..."
```

Any endpoint implementing `/chat/completions` and JSON-object responses works
(Ollama, vLLM, LM Studio, hosted providers). `${VAR}` references are expanded
from the environment; a missing variable stops startup with a clear error.
Environment values are never logged or shown on the settings page.

### Session secret

Without `LEGAL_SESSION_SECRET`, the app creates `data/.session_secret` once with
owner-only permissions and reuses it, so logins survive a restart. For a shared
deployment, set your own persistent secret:

```bash
export LEGAL_SESSION_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

`LEGAL_ENV=production` makes the secret mandatory and stops startup if it is
missing. The cookie is HttpOnly, SameSite=Lax, valid for seven days, and every
POST requires the CSRF token embedded in the form.

### Alternate configuration

```bash
LEGAL_SETTINGS=/path/to/other-settings.yaml make run
.venv/bin/python -m app.ingest --settings /path/to/other-settings.yaml
```

## Use

After login, the question page is at `/`. Type a question and click
**Search the library**. The answer appears only after the model output and every
citation have been validated.

### Worked answer

Question:

> What must a data fiduciary do on a personal data breach?

Observed answer (shortened here; the screen shows the model's full text and
linked citations):

> A data fiduciary must intimate each affected Data Principal without delay
> and notify the Board within 72 hours of becoming aware of the breach, unless a
> longer period is allowed in writing. The intimation must include the nature,
> extent and timing of the breach, its likely impact, and the measures taken or
> proposed [DPDP Rules r. 7].

Clicking `DPDP Rules r. 7` opens `/section/189`, which displays the stored text
of Rule 7. The answer is saved to the `answers` table with its retrieval scores
and latency, and the request is recorded in `usage_log`.

### Worked refusal

Question:

> What is the GDPR fine for Google?

The library contains no GDPR text, so the app shows exactly:

> The library does not contain a provision that answers this

and the three closest provisions, such as IT Act sections 71, 69B and 72, for
orientation only. The refusal is not an answer and the model is not asked to
invent one. Refusal reason codes are `low_score` (retrieval below the gate),
`model_unsupported` (the model said the excerpts are insufficient),
`no_valid_citation` (no citation survived validation), `ungrounded` (the cited
text does not share meaningful wording with the question), and `model_error`
(the model was unreachable, timed out, or returned unusable JSON).

### Library, threads and evaluation

- `/library` browses the four documents and searches exact text or section
  numbers/headings. Search is local SQLite and does not call the model.
- `/threads` stores per-matter conversations, notes and pinned provisions.
  Opening another user's thread returns `404`.
- `/threads/{id}/note` is a printable research note with the full text of every
  cited or pinned provision.
- `/evaluation` runs the 40-question gold set in retrieval-only or full-pipeline
  mode and shows metrics, per-question results and run history.
- `/usage` shows recent requests and refusal/latency totals.
- `/settings` shows the non-secret configuration; keys are never displayed.
- `/healthz` is a public liveness/readiness probe. It returns `200` with
  `"status": "ok"` when the corpus has chunks, and `503` with `"status":
  "empty"` otherwise.

The full route list and data model are documented in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Run tests and evaluation

### Tests

```bash
make test
```

The suite covers parser section/schedule counts and page regressions, chunking,
FTS5 maintenance, hybrid retrieval, strict JSON parsing, citation resolution and
HTML link rendering, refusal codes, grounding checks, auth and CSRF, thread
ownership, pins across re-ingest, printable notes, the gold-set shape,
evaluation metrics, usage logging, settings validation, and the release
health-check. It uses a temporary database and a fake LLM for answer tests, so
it needs no network and does not modify `data/library.db`.

### Gold set

```bash
make verify-gold
```

This enforces exactly 40 questions: 30 in-scope and 10 out-of-scope, unique ids
and question text, and every expected `(document, section)` pair present in the
library.

### Retrieval-only benchmark

```bash
make retrieval-eval
```

Runs the 30 in-scope questions through BM25, vector and hybrid RRF retrieval and
prints recall@3, recall@5, MRR and full@5. The same run is available on
`/evaluation`.

### Full-pipeline evaluation

```bash
.venv/bin/python -m app.evaluate --mode full
```

This sends all 40 gold questions through the real pipeline and the configured
model. It stores one row in `eval_runs` with the settings snapshot, metrics and
per-question results. On a CPU-only laptop with `qwen2.5:3b`, a full run takes
roughly 60–120 minutes; use `--limit 10` for a sample.

Export the latest stored run to the release files:

```bash
.venv/bin/python scripts/export_eval_results.py
```

This writes `eval/results.json` and `eval/RESULTS.md` directly from the stored
run; no number is hand-entered. The release target is citation accuracy (any
expected section cited) of at least **80%**. The evaluation screen reports
citation accuracy (any/all), citation precision, out-of-scope refusal rate,
wrongly refused/answered counts, model errors, and median/p95 latency. A clean
install also shows the read-only **Shipped full-pipeline result** read from
`eval/results.json`, so the measured release run is visible without re-running
the model. The latest measured values are in
[`eval/RESULTS.md`](eval/RESULTS.md).

### Citation audit

```bash
.venv/bin/python scripts/audit_citations.py
```

Audits 20 gold questions (15 in-scope, 5 out-of-scope) with real answers. Each
row records the question, answer, cited sections, whether the section id and
`(document, number)` pair exist in the corpus, whether `/section/{id}` resolves
to non-empty text, and the first 300 characters of the bare Act text. It writes
[`docs/citation_audit.md`](docs/citation_audit.md) and exits non-zero if any row
is flagged. This report is a human-verification sheet; read the excerpt against
the cited provision.

### Release build and clean install

```bash
bash scripts/build_release.sh
bash scripts/clean_install_test.sh
```

`build_release.sh` writes `dist/legal-assistant-1.1.0.zip` (plus a SHA-256
checksum) with the source, corpus, docs, evaluation set/results and install
script, and excludes virtualenvs, caches, `.git`, databases with user rows and
secret-like files. `clean_install_test.sh` unzips that artifact into a fresh
temporary directory, follows this README, starts the app, checks `/healthz`,
and prints `PASS`/`FAIL` with elapsed time.

## Troubleshoot

| Problem | Fix |
|---|---|
| `Port 8000 is already in use` | Change `app.port` in `settings.yaml` (for example to `8001`), then restart `make run`. |
| `model_error` or a model timeout | Check that Ollama is running and the model is present: `ollama list`, `ollama pull qwen2.5:3b`, `curl http://127.0.0.1:11434/v1/models`. If using a hosted endpoint, confirm the exported API key matches the `${VAR}` name in `settings.yaml`. |
| `No module named app` or `.venv/bin/python: not found` | Run commands from the project root, after `bash install.sh`. Do not run `python app/main.py` directly; use `make run` or `.venv/bin/python -m app.main`. |
| Ingest fails while downloading `BAAI/bge-small-en-v1.5` | The first ingest needs internet and about 130 MB of disk. Re-run `make ingest`; the Hugging Face cache is under `~/.cache/huggingface`. |
| Login does not survive a restart | Set a persistent `LEGAL_SESSION_SECRET` or keep `data/.session_secret`. A new random secret invalidates every session. |
| `database is locked` | The app uses one SQLite connection and one process. Stop other instances and do not run multiple uvicorn workers. |
| Forgotten password | `.venv/bin/python -m app.users reset-password alice` (prompts for a new password). |
| Empty or truncated section text | Check `corpus/reports/<slug>.json` for warnings and gaps. If a PDF edition changed, update its pages in `corpus/documents.yaml`, delete `data/library.db`, and re-run `make ingest`. |
| `Address already in use` during the clean-install test | The test uses port 8765. Stop the process using it or run the test after the demo app is stopped. |
| `TL;DR`-style answer refused as `no_valid_citation` | The model did not use the required `[Document s. section]` markers or cited a section that was not retrieved. Re-ask with a narrower question; citation validation is intentionally strict. |

## Uninstall

Remove the virtual environment and all local data:

```bash
cd legal-assistant-1.1.0
rm -rf .venv data
```

Remove the cached embedding model and Ollama model if they are no longer needed:

```bash
rm -rf ~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5
ollama rm qwen2.5:3b
```

Then delete the extracted project directory. The release archive and its
SHA-256 file can be removed from `dist/` if you kept a build tree.

## How it works

1. **Parse.** `app/parser.py` reads only the registered page range with
   `pdfplumber`, removes the India Code watermark, Gazette headers, Hindi lines,
   page numbers and footnotes, repairs hyphenation, and starts a citable unit at
   a numbered heading. Chapter headings become parents; schedules are citable
   units. Every run writes `corpus/reports/<slug>.json`.
2. **Store and index.** `sections` is the citable unit; `chunks` holds ~400-token
   slices with one float32 embedding per chunk; `sections_fts` is an FTS5
   external-content index over heading and body, maintained by triggers.
3. **Retrieve.** BM25 and cosine similarity run over the question, each returns
   a ranked list, and reciprocal rank fusion combines them:
   `score = Σ 1/(60 + rank) ÷ (2/(60 + 1))`. The top hit must pass both
   `min_score` and `min_similarity` before the model is called.
4. **Answer.** The model receives only the retrieved sections at temperature 0
   and must return one JSON object. Malformed JSON is retried once with a
   stricter instruction, then refused with `model_error`.
5. **Validate.** `app/answer.py` normalises document names and section numbers
   (case, punctuation, spacing, full titles, `8(6)` → `8`, schedule labels),
   drops unresolvable citations and markers, and refuses if no valid citation
   remains. It also rejects answers whose cited text shares too little
   meaningful wording with the question (`ungrounded`) and questions naming a
   statute that is not in the registry.
6. **Render.** Validated markers are HTML-escaped and replaced with links to
   `/section/{id}`, labelled with the canonical document short name and section
   number.

### Data model

`schema.sql` creates `documents`, `sections`, `chunks`, `sections_fts`,
`answers`, `usage_log`, `users`, `threads`, `thread_messages`,
`pinned_sections`, `meta` and `eval_runs`. `app/migrate.py` upgrades older
databases in place and is idempotent.

### Privacy and safety

- The corpus and answers stay in the local SQLite file.
- Only the question and retrieved excerpts are sent to the configured model
  endpoint.
- The app stores the question, answer, citations, scores, latency and model
  name; it does not store the session secret in the database.
- Keys are read from the environment and are not logged.
- All model text is HTML-escaped before marker replacement; a model cannot
  inject markup or scripts.

## Known limitations

- Four documents only: the IT Act 2000 as consolidated in the supplied PDF, the
  DPDP Act 2023, the SPDI Rules 2011 and the DPDP Rules 2025. There is no case
  law, commentary, amendment history or state law.
- The PDFs are static snapshots. Later amendments are not reflected until the
  PDF and page range are updated and ingest is re-run.
- `BAAI/bge-small-en-v1.5` is a general English model, not a legal model. Very
  long sections are represented by their best ~400-token chunk.
- Citation validation proves that a cited section was retrieved and that the
  model's markers match the citation list. It does not prove that the paraphrase
  is an entailment of the section; a model can still misread a retrieved
  passage.
- The refusal thresholds were tuned on a small gold set and favour refusal over
  recall. A valid but unusually phrased question can be refused.
- The closest-three list is orientation only, not an answer.
- A 3B model is the default for CPU-only operation. Larger models generally
  produce better prose and more reliable JSON.
- CPU-only inference is slow: the bundled evaluation (run #15) measured a median of about 45 s and a p95 of about 72 s per answer on the default local model; a cold model load or an invalid-JSON retry can take minutes. The app serialises answers, so a second request waits.
- Authentication is deliberately small: username/password, no roles, password
  reset UI, account deletion or user-administration UI. Use the CLI.
- The app is single-process: one SQLite connection and one answer lock. Do not
  run multiple uvicorn workers.
- Library search is lexical; it does not use embeddings. Use the question page
  for semantic retrieval.
- Threads store a snapshot of the question and answer text plus a link to the
  original `answers` row. A later re-ingest can change the text a citation
  points at; a missing section is shown instead of silently disappearing.
- The printable note is plain text and browser print CSS. It has no page-number
  or paragraph pinpoint citations.
- The parser is line-oriented for these particular prints, not a general
  statute parser. Review `corpus/reports/` whenever a PDF or page range changes.

## Project layout

```
app/                 FastAPI app, parser, retrieval, answer validation, auth
app/templates/       Jinja2 templates
corpus/raw/          The four source PDFs
corpus/reports/      Machine-readable parse audit reports
docs/                Citation audit, demo script and architecture notes
eval/                Gold set, retrieval benchmark, results.json, RESULTS.md
scripts/             Citation audit, evaluation export, release build, clean install
static/              Vanilla CSS and JavaScript (no CDN, no npm)
tests/               pytest suite, fixtures and fake-LLM tests
install.sh           One-command installer
settings.yaml        Configuration
VERSION              Release version
```

## License and provenance

The application code is provided for this project. Statutory text is reproduced
from the supplied government/India Code and PRS India PDFs as extracted; it is
not a substitute for the official Gazette. See `corpus/documents.yaml` for the
source URL and note attached to each document.

## Evaluation results (run #15)

Model: `qwen2.5:3b`, 40-question gold set, CPU-only laptop, one run.

- Citation accuracy, any expected section cited: **88.24%**
- Citation accuracy, all expected sections cited: **76.47%**
- Accuracy is over the in-scope questions the app answered. Refusals are reported separately.
- Out-of-scope refusal rate: **100%**. No out-of-scope question was answered.
- Wrongly refused in-scope questions: **13**. Model errors: **6**.
- Latency per answer: median **45 s**, 95th percentile **72 s**.

Per-question results are in `eval/RESULTS.md`.

## Answer paths

- Some questions are answered by the built-in `small-brain` matcher, without the language model. Its speed has not yet been measured on the full evaluation set.
- All other questions go to the local language model (`qwen2.5:3b`). In evaluation run #15 the median was about 45 s and the 95th percentile about 72 s, on a CPU-only laptop.
- Refusals on either path show the closest provisions for orientation only.
- These latency figures are from run #15. They will be updated after a full evaluation of this build.
