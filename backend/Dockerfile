FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

# Install dependencies first so this layer is cached until pyproject.toml changes.
COPY pyproject.toml ./
COPY app ./app
COPY prompts ./prompts
# CPU-only torch first: the default Linux wheel bundles ~2 GB of CUDA libraries we cannot use.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[embeddings]"

# Bake the embedding model into the image so the container never downloads anything at runtime.
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('intfloat/multilingual-e5-small')" \
    && chmod -R a+rX /opt/hf
ENV HF_HUB_OFFLINE=1

# Never run as root inside the container.
RUN useradd --system --uid 10001 appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
