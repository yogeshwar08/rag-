# Lightweight Python 3.11 image (<160 MB runtime RAM -> fits Render Free 512 MB)
FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source code
COPY app ./app

# Create runtime data directories for uploaded PDFs and FAISS indexes
RUN mkdir -p data/uploads data/indexes

EXPOSE 8000

# Render injects $PORT automatically; default to 8000 locally
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
