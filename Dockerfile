# syntax=docker/dockerfile:1
# Serves the Lab Ops Triage Agent over HTTP with the ADK API server.
#
#   docker build -t lab-ops-triage-agent-demo .
#   docker run --rm -p 8080:8080 --env-file .env lab-ops-triage-agent-demo
#
# No credentials are baked into the image. Supply GOOGLE_API_KEY at runtime,
# or run with a service account and set LAB_OPS_USE_SECRET_MANAGER=true.

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Set INSTALL_EXTRAS="[gcp]" to include the optional Google Cloud integrations
# (Secret Manager, DLP, Model Armor, Cloud Trace, Cloud SQL Postgres).
ARG INSTALL_EXTRAS=""

COPY pyproject.toml README.md LICENSE main.py ./
COPY lab_ops_triage_agent ./lab_ops_triage_agent
RUN pip install ".${INSTALL_EXTRAS}"


FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PORT=8080 \
    LAB_OPS_ENVIRONMENT=container \
    LAB_OPS_SESSION_DB_URL="sqlite+aiosqlite:////app/.data/sessions.db"

# Run as an unprivileged user.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --no-create-home app \
    && mkdir -p /app/agents /app/.data \
    && chown -R app:app /app

COPY --from=builder /opt/venv /opt/venv

# The ADK API server discovers agents as sub-folders of the agents directory.
COPY --chown=app:app lab_ops_triage_agent /app/agents/lab_ops_triage_agent
COPY --chown=app:app main.py /app/main.py

WORKDIR /app
USER app
EXPOSE 8080

# Shell form so PORT and the session URL are expanded at container start.
# The default SQLite file lives in the container; mount a volume at /app/.data
# or point LAB_OPS_SESSION_DB_URL at Cloud SQL to keep sessions across restarts.
CMD ["sh", "-c", "exec adk api_server --host 0.0.0.0 --port \"${PORT}\" --session_service_uri \"${LAB_OPS_SESSION_DB_URL}\" /app/agents"]
