FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy API source code and self-contained dataset
COPY app ./app
COPY dataset ./dataset

EXPOSE 8000

# Supports dynamic PORT on Render, Railway, Hugging Face Spaces (7860), or VPS (8000)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
