# Each framework gets its own virtualenv (docs/adr/0002). Example:
#   python -m venv .venv-langgraph && . .venv-langgraph/bin/activate && make install EXTRA=langgraph
EXTRA ?= raw
IMPL ?= $(EXTRA)

.PHONY: install lint test test-impl bench bench-live loc api

install:
	pip install -e ".[dev,api,$(EXTRA)]"

lint:
	ruff check . && mypy afb_core afb_bench

test:
	pytest -q tests/core

test-impl:
	pytest -q tests/core tests/impls/test_$(IMPL).py

bench:          ## offline: scripted model, no API calls
	bench run --impl $(IMPL)

bench-live:     ## real, billed Claude calls
	bench run --impl $(IMPL) --live

loc:
	python scripts/count_loc.py

api:
	uvicorn afb_bench.api:app --port 8100 --reload
