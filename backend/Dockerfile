FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

# Layers go from slowest-changing to fastest-changing, so a code change rebuilds in seconds:
#   1. dependencies (only when pyproject.toml changes)  2. embedding model  3. user  4. code

# 1. Dependencies only, read from pyproject.toml. The project itself is not pip-installed:
#    the code is copied last and imported from /srv (PYTHONPATH below), so changing it does not
#    invalidate this layer. CPU-only torch first: the default Linux wheel bundles ~2 GB of CUDA
#    libraries we cannot use.
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['embeddings']))" \
        > /tmp/requirements.txt \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# 2. Bake the embedding model into the image so the container never downloads anything at runtime.
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('intfloat/multilingual-e5-small')" \
    && chmod -R a+rX /opt/hf
ENV HF_HUB_OFFLINE=1

# 3. Never run as root inside the container.
RUN useradd --system --uid 10001 appuser

# 4. The code, last. Owned by root and read-only for appuser.
ENV PYTHONPATH=/srv
COPY app ./app
COPY prompts ./prompts

USER appuser
EXPOSE 8000
# --no-proxy-headers: X-Forwarded-For is read in exactly one place, app/ops/client_ip.py, with
# the hop count from TRUSTED_PROXY_HOPS. uvicorn's own handling would rewrite the client address
# first, by a different trust rule.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
