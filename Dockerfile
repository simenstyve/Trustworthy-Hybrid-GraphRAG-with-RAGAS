# 1. Image de base ultra-légère (Python standard)
FROM python:3.10-slim

# 2. Dépendances système minimales
RUN apt-get update && apt-get install -y \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 3. INSTALLATION PYTORCH CPU (Environ 150 Mo au lieu de 4 Go !)
# Installation optimisée pour MacBook (CPU Only)
RUN pip install --no-cache-dir torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --default-timeout=1000 transformers==4.35.0 sentence-transformers==2.2.2 --extra-index-url https://download.pytorch.org/whl/cpu
# 4. Reste des dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copie du code
COPY . .

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# 6. Healthcheck robuste
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "main.py"]