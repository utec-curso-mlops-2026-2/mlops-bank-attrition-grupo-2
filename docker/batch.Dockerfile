# Imagen BATCH: ECS Fargate -> `attrition score-batch --period <auto>`
# Build (desde la raiz del repo):  docker build -f docker/batch.Dockerfile -t attrition-batch .
ARG PYTHON_IMAGE=python:3.12.16-slim-bookworm

# ---------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY pyproject.toml requirements*.txt ./
COPY src ./src
# README referenciado por pyproject (readme = docs/DEVELOPMENT.md) si existe
COPY docs ./docs
RUN python -m pip install --upgrade pip wheel \
 && if [ -f requirements.txt ]; then pip wheel --wheel-dir /wheels -r requirements.txt; fi \
 && pip wheel --wheel-dir /wheels .

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    ATTRITION_CONFIG=/app/config/config.yaml \
    MPLCONFIGDIR=/tmp/matplotlib \
    BATCH_TIMEZONE=America/Lima
# libgomp1: requerido por LightGBM; tzdata: calculo del periodo en America/Lima
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 tzdata ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels attrition \
 && rm -rf /wheels \
 && mkdir -p /app/outputs /app/data \
 && chown -R app:app /app
COPY --chown=app:app config ./config
COPY --chown=app:app --chmod=0755 scripts/batch_entrypoint.sh /usr/local/bin/batch_entrypoint.sh
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/batch_entrypoint.sh"]
CMD []
