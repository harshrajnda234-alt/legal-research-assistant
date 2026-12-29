# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-29
### Added
- Answer cache and clause index (`app/brain.py`), checked before and after the model runs.
### Changed
- `install.sh`: clearer error message, free-disk check, CPU-only PyTorch on Linux.
- Version string and tests now read 1.1.0.
### Removed
- Debug script `eval/show_sections.py` and its Makefile target.

## [1.0.0] - 2026-12-11

### Added

- Corpus of four Indian information technology and data protection texts:
  the IT Act 2000, the DPDP Act 2023, the SPDI Rules 2011 and the DPDP Rules
  2025, with registered page ranges, parse reports and provenance.
- PDF parser for the supplied India Code, PRS India and MeitY prints: watermark,
  header, Hindi, footnote and page-number cleanup; chapter parents; citable
  schedules; numeric gap detection; per-document JSON audit reports.
- SQLite storage with FTS5 external-content indexing, section chunks and
  sentence-transformer embeddings.
- Hybrid retrieval combining BM25 and cosine similarity with reciprocal rank
  fusion, plus score and similarity gates before any model call.
- Strict grounded answering: JSON-only model output, one retry for malformed
  JSON, citation and inline-marker validation, canonical document aliases,
  subsection and schedule resolution, grounding check, named-statute check,
  and standard refusal with the three closest provisions.
- Citation links from validated answer markers to `/section/{id}` with the
  stored statutory text.
- Login with salted scrypt password hashes, signed session cookies, CSRF
  protection, login rate limiting, and a CLI for creating, listing and resetting
  users.
- Library browser with document trees, section-number jumps, FTS5 keyword
  search and heading/number lookup.
- Per-matter research threads, saved answers, pinned provisions with notes, and
  a standalone printable research note with full cited text.
- Evaluation subsystem: 40-question gold set (30 in-scope, 10 out-of-scope),
  retrieval-only and full-pipeline modes, citation accuracy, citation
  precision, refusal rate, latency, run history and comparison, and the
  `/evaluation` screen. The screen also renders the shipped measured run from
  `eval/results.json`, so a clean install shows the release result without
  re-running the model.
- Usage dashboard, read-only settings page, and public `/healthz` readiness
  probe reporting corpus state and version.
- `install.sh`, Makefile targets, `requirements.txt`, `.env.example` and
  settings validation for local Ollama and hosted OpenAI-compatible endpoints.
- Citation audit script and human-verification report at
  `docs/citation_audit.md`.
- Evaluation exporter writing `eval/results.json` and `eval/RESULTS.md` from the
  stored run without editing metrics.
- Release tooling: `scripts/build_release.sh` creates
  `dist/legal-assistant-1.0.0.zip` with a clean preloaded database and SHA-256
  checksum; `scripts/clean_install_test.sh` unzips it into a fresh directory,
  follows the README, boots the app and checks `/healthz`.
- Automated acceptance test on a separate one-page reviewer-style Act PDF,
  covering ingest, answer, citation link and refusal.
- `docs/DEMO_SCRIPT.md`, `docs/ARCHITECTURE.md`, this changelog and a
  `VERSION` file.

### Changed

- Document alias resolution now maps every document name variation to the
  document, then looks up the section number inside it, so any retrieved
  section of a document can be cited, not only the first.
- Citation validation and HTML rendering share one resolver and one alias set;
  full document titles, punctuation/case variants and schedules behave the
  same in both paths.
- Section labels render schedules as `DPDP Act, Schedule` and ordinary units
  as `DPDP Act s. 8` or `DPDP Rules r. 7`.
- The README now follows the release structure: what it is, requirements,
  install, configure, use, tests and evaluation, troubleshoot, uninstall.
- Default startup reuses `data/.session_secret` (mode 0600) when no session
  secret is exported, so a restart does not silently log everyone out.
- Prompt assembly sends at most two excerpts of 800 characters to keep CPU
  inference tolerable; retrieval, validation and refusal logic are unchanged.
- The release build ships a database with corpus tables only: user accounts,
  answers, threads, pins, usage events and evaluation runs are removed.

### Fixed

- Citations to the second or later retrieved section of the same document were
  dropped because the alias map stored only the first section key; `IT Act
  s. 66D` failed after `IT Act s. 66C` was retrieved first.
- Answer markers using a full document title validated but rendered as plain
  text because the HTML renderer used a smaller alias set than validation.
- Schedule citations such as `[DPDP Act, Schedule]` were labelled as
  `DPDP Act s. Schedule` and could not be parsed or linked.
- The evaluation run exporter read the stored run through the parsed
  `metrics`/`results` keys and now exports the exact stored values.
- Empty section bodies are treated as broken citation links by the audit, not
  as valid citations.
- The release build excludes virtual environments, caches, `.git`, WAL files,
  backup archives and secret-like files, and refuses to ship a private database.

### Security

- Passwords are stored only as salted scrypt hashes; plaintext is never
  persisted or logged.
- Session cookies are HMAC-signed, HttpOnly and SameSite=Lax; every POST
  requires a CSRF token.
- Hosted API keys are read from environment variables through `${VAR}`
  references and are never written to `settings.yaml`, logs or the settings
  page.
- Model text is HTML-escaped before citation markers are replaced, preventing
  markup injection.
