# ── Stage 1: Builder ──
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ──
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY src/ src/
COPY config/ config/
COPY main.py .

# Create directories for outputs
RUN mkdir -p models forecasts logs data plots

# Default: show help
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
