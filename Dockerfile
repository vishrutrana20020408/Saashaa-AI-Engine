# ai-engine/Dockerfile

# =========================================================
# AI Engine Dockerfile
# =========================================================
# Production-friendly container setup for FastAPI-based AI Engine
#
# Features:
# - Python 3.11 slim base
# - dependency installation via requirements.txt
# - non-root runtime user
# - optimized layer ordering for better caching
# - uvicorn app startup
# =========================================================

FROM python:3.11-slim

# ---------------------------------------------------------
# Environment
# ---------------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    APP_HOME=/app

# ---------------------------------------------------------
# System dependencies
# ---------------------------------------------------------
# build-essential / gcc:
# useful for packages that may need compilation
# curl:
# useful for health/debug in container environments
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# Create working directory
# ---------------------------------------------------------
WORKDIR ${APP_HOME}

# ---------------------------------------------------------
# Copy dependency manifest first for better Docker caching
# ---------------------------------------------------------
COPY requirements.txt ./requirements.txt

# ---------------------------------------------------------
# Install Python dependencies
# ---------------------------------------------------------
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# ---------------------------------------------------------
# Copy application source
# ---------------------------------------------------------
COPY app ./app
COPY .env.example ./.env.example
COPY README.md ./README.md

# ---------------------------------------------------------
# Create non-root user
# ---------------------------------------------------------
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/tmp && \
    chown -R appuser:appuser /app

USER appuser

# ---------------------------------------------------------
# Expose FastAPI port
# ---------------------------------------------------------
EXPOSE 8000

# ---------------------------------------------------------
# Healthcheck
# ---------------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD curl --fail http://127.0.0.1:8000/api/health || exit 1

# ---------------------------------------------------------
# Default startup command
# ---------------------------------------------------------
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]