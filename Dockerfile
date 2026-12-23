# Optional single-interpreter container fallback for Render / any Docker host.
# Guarantees pip install and uvicorn run inside the exact same Python 3.14 environment.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install runtime dependencies with the container's single Python interpreter.
COPY requirements-api.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-api.txt

# Copy only the backend runtime files (model is pre-trained and committed).
COPY api.py .
COPY src ./src
COPY models ./models
COPY data/emails.csv ./data/emails.csv

# Ensure data directory exists for SQLite scan history (no raw email bodies stored).
RUN mkdir -p /app/data

EXPOSE 8000

CMD ["sh", "-c", "python -m uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
