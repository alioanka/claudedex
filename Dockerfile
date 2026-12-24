# The lock file needs Python >= 3.11.5. For a byte-identical base, pin the digest
# (docker buildx imagetools inspect python:3.11-slim-bookworm).
FROM python:3.11-slim-bookworm

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/bot

# curl, jq and psql are used by the dashboard's test-runner page.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl jq postgresql-client libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 bot \
    && useradd --uid 10001 --gid bot --create-home --home-dir /home/bot --shell /usr/sbin/nologin bot

WORKDIR /app

COPY requirements.txt ./
RUN pip install --require-hashes --only-binary :all: -r requirements.txt

# CPU build: the PyPI wheel drags in several GB of CUDA. Used by the pump
# predictor, the AI strategy and the advisor's forecaster; all three run without.
ARG TORCH_VERSION=2.16.0
RUN pip install --only-binary :all: --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
    && pip check

COPY . .
RUN python -m compileall -q -x 'tests/' . \
    && python -c "import aiohttp, asyncpg, ccxt, lightgbm, sklearn, solders, talib, torch, web3, xgboost" \
    && mkdir -p logs data models \
    && chown -R bot:bot logs data models

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD curl -fsS -o /dev/null --max-time 8 http://127.0.0.1:8080/health || exit 1

# Starts as root only to take over the mounted files, then runs as `bot`.
# With `--user 10001` (Kubernetes) the root step is skipped.
ENTRYPOINT ["./scripts/docker-entrypoint.sh"]
CMD ["main.py", "--mode", "production"]
