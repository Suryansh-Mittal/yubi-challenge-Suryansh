# One-command entry points.
#   make run / test / bench
# Toolchain resolution (first match wins):
#   1. uv            -> exact versions from uv.lock (uv fetches Python 3.11 itself if needed)
#   2. python3.11    -> local .venv from the hash-pinned requirements.lock
#   3. docker        -> everything inside the pinned container
SHELL := /bin/bash
PYTHON ?= python3.11
OUT ?= out
N ?= 20000
WORKERS ?= 0

HAVE_UV := $(shell command -v uv 2>/dev/null)
HAVE_PY := $(shell command -v $(PYTHON) 2>/dev/null)
HAVE_DOCKER := $(shell command -v docker 2>/dev/null)

ifneq ($(HAVE_UV),)
  MODE := uv
  PY := uv run --frozen --python 3.11 python
  SETUP :=
else ifneq ($(HAVE_PY),)
  MODE := venv
  PY := .venv/bin/python
  SETUP := .venv/.installed
else ifneq ($(HAVE_DOCKER),)
  MODE := docker
else
  MODE := none
endif

.PHONY: run test bench docker-build docker-run docker-test clean check-toolchain

check-toolchain:
ifeq ($(MODE),none)
	@echo "error: need one of: uv, $(PYTHON), docker" >&2; exit 2
endif

ifeq ($(MODE),docker)
run: docker-run
test: docker-test
bench: docker-build
	docker run --rm --entrypoint python bond-engine:latest scripts/bench.py
else
run: check-toolchain $(SETUP)
	$(PY) -m bond_engine.cli run --n $(N) --out $(OUT) --workers $(WORKERS)

test: check-toolchain $(SETUP)
	$(PY) -m pytest

bench: check-toolchain $(SETUP)
	$(PY) scripts/bench.py
endif

docker-build:
	docker build -t bond-engine:latest .

docker-run: docker-build
	mkdir -p $(OUT)
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/$(OUT):/app/out" bond-engine:latest \
		run --n $(N) --out /app/out --workers $(WORKERS)

docker-test: docker-build
	docker run --rm --entrypoint python bond-engine:latest -m pytest -p no:cacheprovider tests

.venv/.installed: requirements.lock pyproject.toml
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --require-hashes -r requirements.lock
	echo "$(CURDIR)/src" > "$$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/bond_engine_src.pth"
	touch $@

clean:
	rm -rf $(OUT) .venv .pytest_cache .hypothesis
