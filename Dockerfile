# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_NO_CACHE=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir uv

COPY requirements.txt ./
# Resolve transitive dependencies, then install only the list with the patched JSON library.
RUN uv pip compile requirements.txt --no-emit-package orjson -o requirements.resolved.txt \
    && uv pip install --no-deps -r requirements.resolved.txt \
    && python -c "from importlib.metadata import distributions; import meteorjson, orjson; assert orjson is meteorjson; assert all(dist.metadata['Name'].lower() != 'orjson' for dist in distributions())"

COPY app/ ./app/
COPY documents/ ./documents/
# The /docs page renders this file; without it the page returns a 500 error.
COPY README.md ./README.md

RUN groupadd --gid 10001 edis \
    && useradd --uid 10001 --gid edis --create-home edis \
    && install -d -o edis -g edis /app/output /app/logs

VOLUME ["/app/output"]
USER edis
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=3).close()"]

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]