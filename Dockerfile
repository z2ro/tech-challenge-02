FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POETRY_VERSION=2.4.1 \
    POETRY_VIRTUALENVS_CREATE=false \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y curl git build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && pip install "poetry==${POETRY_VERSION}" \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /app app

COPY pyproject.toml poetry.lock README.md ./
RUN poetry install --only main --no-interaction --no-ansi --no-root

COPY . .
RUN poetry install --only main --no-interaction --no-ansi \
    && mkdir -p data/raw data/processed data/external models reports/metrics reports/figures /tmp/matplotlib /mlflow \
    && chown -R app:app /app /tmp/matplotlib /mlflow

USER app

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=3).read()"

CMD ["purchase-propensity", "pipeline"]
