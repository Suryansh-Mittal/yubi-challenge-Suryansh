# One-command entry points. Uses uv (exact versions from uv.lock) when available;
# otherwise falls back to a local venv built from the hash-pinned requirements.lock.
SHELL := /bin/bash
PYTHON ?= python3.11
OUT ?= out
N ?= 20000

ifeq ($(shell command -v uv 2>/dev/null),)
  VENV := .venv
  PY := $(VENV)/bin/python
  SETUP := $(VENV)/.installed
else
  PY := uv run --frozen python
  SETUP :=
endif

.PHONY: run test bench docker-build docker-run docker-test clean

run: $(SETUP)
	$(PY) -m bond_engine.cli run --n $(N) --out $(OUT)

test: $(SETUP)
	$(PY) -m pytest

bench: $(SETUP)
	$(PY) scripts/bench.py

docker-build:
	docker build -t bond-engine:latest .

docker-run: docker-build
	mkdir -p $(OUT)
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/$(OUT):/app/out" bond-engine:latest

docker-test: docker-build
	docker run --rm --entrypoint python bond-engine:latest -m pytest -p no:cacheprovider tests

.venv/.installed: requirements.lock pyproject.toml
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --require-hashes -r requirements.lock
	$(VENV)/bin/pip install --no-deps --no-build-isolation -e . || $(VENV)/bin/pip install --no-deps -e .
	touch $@

clean:
	rm -rf $(OUT) .venv .pytest_cache .hypothesis
