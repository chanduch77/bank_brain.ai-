# Single image, two entry points (see docker-compose.yml): LegacyCore (the
# target app) and Console (the automation platform). Same codebase, same
# dependencies -- Console needs Playwright to drive LegacyCore, LegacyCore
# itself doesn't, but sharing one image keeps this file small and is not the
# kind of "scaling infrastructure" the brief cautions against building
# prematurely (Section 9). See /k8s/ for how these would split into separate
# Deployments at real scale.
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY bankbrain ./bankbrain
COPY data/Churn_Modelling.csv ./data/Churn_Modelling.csv
COPY capabilities ./capabilities

RUN pip install --no-cache-dir -e . \
    && python -m playwright install --with-deps chromium

ENV BANKBRAIN_STATE_DIR=/app/data/state \
    BANKBRAIN_EVIDENCE_DIR=/app/evidence

EXPOSE 8000 8001

CMD ["uvicorn", "bankbrain.legacycore.app:app", "--host", "0.0.0.0", "--port", "8000"]
