FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MN_LOW_MEM=1 \
    PORT=8000

WORKDIR /app

# Runtime libraries needed by xgboost / scikit-learn (libgomp1), rasterio / GDAL (libexpat1, libsqlite3-0), plus curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libexpat1 \
    libsqlite3-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight dependencies (no PyTorch needed; fits comfortably in 512 MB Free tier)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt python-multipart

# Copy application code, dashboard UI, trained models, and compact datasets
COPY . .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1

CMD ["sh", "-c", "uvicorn mn_platform.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
