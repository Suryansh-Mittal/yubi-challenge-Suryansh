# One-command entry points.
#   make run / test / bench
# Toolchain resolution (first match wins):
#   1. uv            -> .venv (uv fetches Python 3.11 itself if needed)
#   2. python3.11    -> .venv via the standard venv module
#   3. docker        -> everything inside the pinned container
# Either way the only lockfile is the hash-pinned requirements.lock.
SHELL := /bin/bash
PYTHON ?= python3.11
OUT ?= out
N ?= 20000
WORKERS ?= 0

HAVE_UV := $(shell command -v uv 2>/dev/null)
HAVE_PY := $(shell command -v $(PYTHON) 2>/dev/null)
HAVE_DOCKER := $(shell command -v docker 2>/dev/null)

PY := .venv/bin/python
SETUP := .venv/.installed
ifneq ($(HAVE_UV),)
  MODE := uv
else ifneq ($(HAVE_PY),)
  MODE := venv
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
	docker run --rm --entrypoint python bond-engine:latest -m bond_engine.bench
else
run: check-toolchain $(SETUP)
	$(PY) -m bond_engine.cli run --n $(N) --out $(OUT) --workers $(WORKERS)

test: check-toolchain $(SETUP)
	$(PY) -m pytest

bench: check-toolchain $(SETUP)
	$(PY) -m bond_engine.bench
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
ifeq ($(MODE),uv)
	uv venv --quiet --allow-existing --python 3.11 .venv
	uv pip install --quiet --python .venv/bin/python --require-hashes -r requirements.lock
else
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --require-hashes -r requirements.lock
endif
	echo "$(CURDIR)/src" > "$$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/bond_engine_src.pth"
	touch $@

clean:
	rm -rf $(OUT) .venv .pytest_cache .hypothesis
