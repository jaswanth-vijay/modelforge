# Multi-stage/lightweight production Dockerfile for ModelForge API
FROM python:3.11-slim AS builder

WORKDIR /app

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies if necessary
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Final Production Stage
FROM python:3.11-slim AS final

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/install/bin:$PATH" \
    PYTHONPATH="/app:$PYTHONPATH" \
    PORT=8000 \
    HOST=0.0.0.0

# Copy installed dependencies from builder
COPY --from=builder /install /usr/local

# Create non-root application user and set permissions
RUN useradd -m -u 1001 appuser && \
    mkdir -p /app/models /app/ml/dataset && \
    chown -R appuser:appuser /app

# Copy application source code
COPY --chown=appuser:appuser app/ /app/app/
COPY --chown=appuser:appuser ml/ /app/ml/
COPY --chown=appuser:appuser models/ /app/models/
COPY --chown=appuser:appuser .env.example /app/.env.example

# Switch to non-root user
USER appuser

# Expose FastAPI application port
EXPOSE 8000

# Health check directive
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start FastAPI application using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
