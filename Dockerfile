FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

COPY backend/requirements.txt /app/requirements.txt
# Embeddings run on CPU in this container; avoid downloading CUDA-enabled PyTorch.
RUN python -m pip install --no-cache-dir --timeout 300 --retries 5 \
    --index-url https://download.pytorch.org/whl/cpu "torch>=2.0,<3.0" \
    && python -m pip install --no-cache-dir --timeout 300 --retries 5 -r /app/requirements.txt

COPY backend/app /app/app
COPY frontend /app/frontend

RUN mkdir -p /app/data/uploads /app/data/chroma_db /app/data/model_cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
