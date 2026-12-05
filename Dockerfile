# Production container for the bond pricing engine.
# Plain Dockerfile (no BuildKit-only syntax) so it builds with any Docker engine.
# Python is pinned to an exact patch release AND image digest; dependencies come from the frozen,
# hash-pinned requirements.lock.
FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock ./
RUN pip install --require-hashes -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
ENV PYTHONPATH=/app/src

COPY tests ./tests

# Runs as root by default so bind-mounted host folders (-v $PWD/data:/data) are always
# writable for evaluators; pass --user "$(id -u):$(id -g)" to drop privileges.
RUN mkdir -p /app/out && chmod 777 /app/out

ENTRYPOINT ["python", "-m", "bond_engine.cli"]
CMD ["run", "--out", "/app/out"]
