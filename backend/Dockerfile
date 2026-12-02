FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv
COPY pyproject.toml ./
# Prints the pinned base dependencies plus the given extras, read from pyproject.toml: the
# project itself is never pip-installed, so code changes don't invalidate these layers.
RUN printf '%s\n' \
    "import sys, tomllib" \
    "p = tomllib.load(open('pyproject.toml', 'rb'))['project']" \
    "extra = [d for e in sys.argv[1:] for d in p['optional-dependencies'][e]]" \
    "print('\n'.join(p['dependencies'] + extra))" \
    > /usr/local/bin/reqs.py

# --- Stage 1: build the int8 embedding model (onnx, huggingface_hub: not in the final image) ---
FROM base AS model
RUN python /usr/local/bin/reqs.py embeddings-build > /tmp/req.txt && pip install -r /tmp/req.txt
COPY app/__init__.py app/config.py ./app/
COPY app/rag/__init__.py app/rag/embedder.py app/rag/onnx_model.py ./app/rag/
RUN python -m app.rag.onnx_model --out /opt/model

# --- Stage 2: runtime. No torch: onnxruntime + sentencepiece + numpy (docs/technical-notes.md "Embeddings"). ---
FROM base
# Layers from slowest- to fastest-changing: dependencies, model, user, code.
RUN python /usr/local/bin/reqs.py embeddings > /tmp/req.txt \
    && pip install -r /tmp/req.txt && rm /tmp/req.txt /usr/local/bin/reqs.py

COPY --from=model /opt/model /opt/model
ENV EMBEDDING_BACKEND=onnx EMBEDDING_ONNX_DIR=/opt/model EMBEDDING_PRELOAD=true

# Never run as root inside the container.
RUN useradd --system --uid 10001 appuser

# The code, last. Owned by root and read-only for appuser.
ENV PYTHONPATH=/srv
COPY app ./app
COPY prompts ./prompts

USER appuser
EXPOSE 8000
# PORT: set by the host (Render), 8000 locally. --no-proxy-headers: X-Forwarded-For is read in
# exactly one place, app/ops/client_ip.py, with the hop count from TRUSTED_PROXY_HOPS. uvicorn's
# own handling would rewrite the client address first, by a different trust rule.
# exec: uvicorn becomes PID 1 and receives the host's SIGTERM for a clean shutdown.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --no-proxy-headers"]
