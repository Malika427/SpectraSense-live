# SpectraSense — Koyeb (Plan B) deployment
# Free instance: 512 MB RAM. App measured ~232 MB RSS locally.
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code, frontend, data CSVs and model files
COPY . .

# Koyeb injects PORT; default 8000 for local runs
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
