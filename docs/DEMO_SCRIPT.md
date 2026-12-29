# Demo script — IT & Data Law Library 1.0.0

Target length: **7 minutes** (acceptable range 5–8 minutes). Record at 1080p with
the browser zoom at 100% and a terminal font large enough to read. Do not cut
away while an answer is being validated; the wait is part of the honest demo.

## Before recording

1. Stop any running app on port 8000 and 8765.
2. Have the release archive and a clean temporary directory ready.
3. Confirm Ollama is running with the model pulled:
   `ollama list | grep qwen2.5:3b`.
4. Keep a terminal at the project root and a browser window ready.
5. Rehearse the two questions once so the answer text is not a surprise. Use the
   real screen; do not stage or edit output.

## 0:00–0:40 — What this is

**Screen:** the question page after login.

**Say:**
> This is the IT & Data Law Library, a local legal research assistant for four
> Indian statutes: the IT Act 2000, the DPDP Act 2023, the SPDI Rules 2011 and
> the DPDP Rules 2025. It answers only from these texts, links every citation to
> the stored section, and refuses when the library does not contain an answer.
> It is a research aid, not legal advice.

Point at the document list and the refusal rule on the page.

## 0:40–2:10 — Clean install

**Screen:** terminal in a fresh temporary directory.

```bash
unzip legal-assistant-1.0.0.zip
cd legal-assistant-1.0.0
./install.sh
```

**Say:**
> The release ships the source, the four PDFs, a preloaded corpus and the
> evaluation set. `install.sh` checks Python 3.11+, creates a virtual
> environment, installs the pinned requirements and runs the ingest. It is
> idempotent and safe to re-run.

While the install runs, show the key lines: virtual environment creation,
dependency install, `4 documents, 212 sections` (200 sections + 12 schedules),
286 chunks, and the Ollama reachability check. If the recording is long, fast-forward only the dependency
download; keep the start and the final summary visible.

Then create the first user and start the app:

```bash
.venv/bin/python -m app.users create alice
make run
```

**Say:**
> Passwords are prompted twice and only a salted scrypt hash is stored. The app
> is a single process with one SQLite database; startup loads the embedding
> model and takes about half a minute on this CPU-only machine.

Cut to the browser once `Application startup complete` appears.

## 2:10–2:50 — Corpus loading and health

**Screen:** browser at `http://127.0.0.1:8000/healthz`, then `/login`.

Show the JSON:

```json
{"status":"ok","version":"1.0.0","corpus_ready":true,"documents":4,"sections":200,"schedules":12,"chunks":286}
```

**Say:**
> `/healthz` is public and reports readiness without exposing content. Four
> documents, 200 sections and 12 schedules are loaded. The same probe is used by
> the clean-install test.

Sign in as `alice`. Open `/library` briefly to show the document tree and the
section counts, then return to `/`.

## 2:50–4:20 — Answered question with a working citation link

**Screen:** question page.

Type:

> What must a data fiduciary do on a personal data breach?

Click **Search the library**. Wait for the answer. Point at the inline citation
`DPDP Rules r. 7`, then click it.

**Say:**
> The answer is grounded in the retrieved excerpts and every marker has been
> validated. Clicking the citation opens the stored text of Rule 7, including
> the 72-hour Board intimation and the contents of the notice. The link target
> is a real section id in the corpus, not a generated URL.

On `/section/189`, scroll to show the provision text and the citation label.
Return to the answer.

## 4:20–5:10 — Refusal with closest sections

**Screen:** question page.

Type:

> What is the GDPR fine for Google?

Click **Search the library**.

**Say:**
> The library contains no GDPR text. The app shows the exact refusal sentence:
> "The library does not contain a provision that answers this." It does not ask
> the model to invent an answer. The three closest provisions are shown for
> orientation only, and the reason code explains whether retrieval or the model
> rejected the question.

Point at the refusal sentence and the closest-provisions list.

## 5:10–6:25 — Evaluation screen, target ≥ 80%

**Screen:** `/evaluation`.

A clean install shows the **Shipped full-pipeline result** read from
`eval/results.json`; any run started locally appears below it as a stored run.
Point at:

- Citation accuracy (any expected section cited), target at least 80%.
- Citation accuracy (all expected sections cited).
- Citation precision.
- Out-of-scope refusal rate.
- Wrongly refused in-scope and wrongly answered out-of-scope counts.
- Median and p95 latency.
- The shipped per-question table in `eval/RESULTS.md`, and a local stored run's
  per-question table if one exists.

**Say:**
> This is the stored result of the real 40-question gold set and the configured
> `qwen2.5:3b` model, shipped as `eval/results.json` and rendered read-only on
> this screen. Thirty questions are in-scope and ten are out-of-scope. The
> release target is citation accuracy of at least 80%; the screen shows the
> actual stored number, not a hand-entered value. Each completed local run is
> also kept in the history for comparison.

If the latest run is below the target, do not hide it: say the number and show
the failing rows. The demo must match the release checklist.

## 6:25–7:15 — New reviewer-style data

**Screen:** terminal. Show the fixture and run the focused acceptance test:

```bash
ls -l tests/fixtures/sample_data_act.pdf
.venv/bin/python -m pytest -q tests/test_new_corpus.py
```

If the test spends time loading the embedding model, fast-forward only that load;
keep the assertions and the passing output visible. The test creates its own
temporary database, so it does not touch `data/library.db`.

**Say:**
> This is a separate one-page Act PDF, not one of the four bundled documents.
> The test writes a temporary registry and settings, runs the real ingest, then
> starts the real app. It registers a user, asks a breach-notification question,
> follows the citation link to the new section, and asks an out-of-scope
> question to confirm the refusal path. The test passes on the same code path as
> the bundled corpus.

Show the passing output and the temporary section count (`2 sections`) in the
test's assertions or verbose output.

## 7:15–7:30 — Close

**Screen:** question page.

**Say:**
> Version 1.0.0 is packaged as `dist/legal-assistant-1.0.0.zip` with a SHA-256
> checksum. The citation audit, evaluation results, changelog and this script
> are in the archive. The app is a research aid, not legal advice; read the
> cited provision before relying on it.

## Recording checklist

- [ ] Clean install shown end to end, with elapsed time visible.
- [ ] Corpus counts and `/healthz` shown.
- [ ] Answered question shown with its citation clicked and the section text visible.
- [ ] Refusal shown with the exact sentence and closest sections.
- [ ] Evaluation screen shown with the actual citation accuracy and refusal rate.
- [ ] New reviewer-style PDF ingest/answer/refusal shown.
- [ ] No API keys, session secrets or private questions visible on screen.
- [ ] Final video length between 5 and 8 minutes.
