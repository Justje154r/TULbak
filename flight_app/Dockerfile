# =====================================================================
# Dockerfile pro Flight Delay Prediction
# Optimalizovan pro Railway / Render / Fly.io / jakykoliv container PaaS
# =====================================================================

FROM python:3.11-slim

# Systemove zavislosti potrebne pro CatBoost, NumPy, Pandas
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Pracovni adresar
WORKDIR /app

# Kopie requirements nejdriv (lepsi vyuziti Docker cache)
COPY requirements.txt .

# Instalace Python zavislosti
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Kopie zbytku aplikace (vcetne web_data s modelem)
COPY . .

# Railway nastavi PORT automaticky, lokalne fallback na 5000
ENV PORT=5000
ENV PYTHONUNBUFFERED=1

# Expose port (Railway si ho stejne prevezme z PORT env)
EXPOSE 5000

# Healthcheck pro Railway/Docker
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/airports || exit 1

# Spusteni pres gunicorn (production WSGI server)
# - 2 workery: rozumny start pro maly RAM (Railway free 512 MB)
# - timeout 120s: model nacita az 30s, predikce az 5s
# - preload: model se nacte JEDNOU pred forkovanim workeru -> usetri RAM
CMD gunicorn app:app \
    --bind 0.0.0.0:${PORT} \
    --workers 2 \
    --timeout 120 \
    --preload \
    --access-logfile - \
    --error-logfile -
