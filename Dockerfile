FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PAN_CRYST_DB=/app/data/fiber_vault.sqlite3

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8080

CMD ["python3", "-m", "pan_cryst_align", "serve", "--host", "0.0.0.0", "--port", "8080"]
