PYTHON ?= .venv/bin/python

.PHONY: setup install ingest run test search parser-audit retrieval-eval verify-gold threshold-audit gold-run

setup:
	bash ./install.sh

install:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt; \
	else \
		python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt; \
	fi

ingest:
	$(PYTHON) -m app.ingest

run:
	$(PYTHON) -m app.main

test:
	$(PYTHON) -m pytest -q

search:
	@if [ -z "$(Q)" ]; then echo 'usage: make search Q="your question"'; exit 2; fi
	$(PYTHON) -m app.retrieval "$(Q)"

parser-audit:
	PYTHONPATH=. $(PYTHON) eval/parser_audit.py

retrieval-eval:
	PYTHONPATH=. $(PYTHON) eval/run_retrieval_eval.py

verify-gold:
	PYTHONPATH=. $(PYTHON) eval/verify_gold.py

threshold-audit:
	PYTHONPATH=. $(PYTHON) eval/threshold_audit.py

gold-run:
	PYTHONPATH=. $(PYTHON) eval/run_gold_set.py
