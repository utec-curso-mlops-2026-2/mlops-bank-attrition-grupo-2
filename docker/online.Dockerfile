# Imagen ONLINE: AWS Lambda (container image) con FastAPI + Mangum.
# Tambien corre localmente como API HTTP (docker-compose) sobreescribiendo ENTRYPOINT con uvicorn.
# Build: docker build --platform linux/amd64 -f docker/online.Dockerfile -t attrition-online .
ARG LAMBDA_IMAGE=public.ecr.aws/lambda/python:3.12.2026.11.04.21-x86_64

FROM ${LAMBDA_IMAGE} AS builder
WORKDIR /build
COPY pyproject.toml requirements*.txt ./
COPY src ./src
COPY docs ./docs
RUN python3 -m pip install --no-cache-dir --upgrade pip wheel \
 && if [ -f requirements.txt ]; then pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt; fi \
 && pip wheel --no-cache-dir --wheel-dir /wheels ".[serve]"

FROM ${LAMBDA_IMAGE} AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ATTRITION_CONFIG=${LAMBDA_TASK_ROOT}/config/config.yaml \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp
# libgomp: runtime OpenMP requerido por LightGBM (la imagen base AL2023 minimal no lo trae).
RUN dnf install -y libgomp \
 && dnf clean all \
 && rm -rf /var/cache/dnf
COPY --from=builder /wheels /wheels
# Se instala en LAMBDA_TASK_ROOT (/var/task), que es lo que el runtime agrega al sys.path.
RUN pip install --no-cache-dir --no-index --find-links=/wheels --target "${LAMBDA_TASK_ROOT}" "attrition[serve]" \
 && rm -rf /wheels
COPY config ${LAMBDA_TASK_ROOT}/config
# El runtime de Lambda corre como usuario sin privilegios (sbx_user); el FS es de solo lectura salvo /tmp.
CMD ["attrition.serving.lambda_handler.handler"]
