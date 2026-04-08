# DrugDiscoveryEnv — Root Dockerfile (HuggingFace Spaces)
# This is the primary Dockerfile used for deployment on HF Spaces.

FROM python:3.11-slim

# System deps for RDKit
RUN apt-get update && apt-get install -y \
    libxrender1 \
    libxext6 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire project
COPY . .

# HuggingFace Spaces runs as non-root user
RUN useradd -m -u 1000 hfuser && chown -R hfuser:hfuser /app
USER hfuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -sf http://localhost:7860/health || exit 1

CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]