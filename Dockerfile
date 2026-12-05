# Production container for the bond pricing engine.
# Plain Dockerfile (no BuildKit-only syntax) so it builds with any Docker engine.
# Python is pinned to an exact patch release; dependencies come from the frozen,
# hash-pinned requirements.lock (exported from uv.lock).
FROM python:3.11.14-slim-bookworm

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
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown -R engine /app
USER engine

ENTRYPOINT ["python", "-m", "bond_engine.cli"]
CMD ["run", "--out", "/app/out"]
