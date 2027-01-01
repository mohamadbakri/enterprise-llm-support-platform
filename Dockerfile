FROM ghcr.io/astral-sh/uv:0.14.0 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /srv
ENV PATH="/srv/.venv/bin:$PATH" HOME=/home/relay HF_HOME=/home/relay/hf HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN useradd --uid 10001 --create-home relay && apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY uv.lock pyproject.toml ./
RUN uv sync --locked --no-install-project --no-dev --no-cache
COPY relay/ ./relay/
COPY console.py integration.py ./
USER relay
RUN python -c "from relay.search import Index; Index()"
ENV HF_HUB_OFFLINE=1
CMD ["uvicorn","relay.api:app","--host","0.0.0.0","--port","8000"]
