#!/usr/bin/env bash
# Entrypoint del contenedor batch (ECS Fargate / local).
#  - Sin argumentos: ejecuta `attrition score-batch --period $PERIOD`.
#  - PERIOD vacio o "auto": usa el mes ANTERIOR (YYYYMM) en la zona horaria BATCH_TIMEZONE
#    (por defecto America/Lima), p.ej. el 1 de dic-2026 procesa 202611.
#  - SKIP_DRIFT=true agrega --skip-drift.
#  - CLOUDWATCH_METRICS_ENABLED / CLOUDWATCH_NAMESPACE, DATA_SOURCE, SCORING_OUTPUT, DATA_BUCKET,
#    MODEL_NAME, MODEL_VERSION (version fija de config/model.json; vacio = MODEL_ALIAS), MODEL_ALIAS,
#    MLFLOW_TRACKING_URI: los lee directamente el paquete
#    (attrition.config.ENV_OVERRIDES), no hace falta derivar la configuracion.
#  - Con argumentos: los pasa tal cual al CLI, p.ej. `docker run img drift --period 202611`.
set -euo pipefail

log() { printf '[batch-entrypoint] %s\n' "$*" >&2; }

previous_period() {
  BATCH_TIMEZONE="${BATCH_TIMEZONE:-America/Lima}" python - <<'PY'
import datetime as dt
import os

try:
    from zoneinfo import ZoneInfo

    now = dt.datetime.now(ZoneInfo(os.environ["BATCH_TIMEZONE"]))
except Exception:  # tzdata ausente -> UTC
    now = dt.datetime.now(dt.timezone.utc)
first_of_month = now.date().replace(day=1)
print((first_of_month - dt.timedelta(days=1)).strftime("%Y%m"))
PY
}

if [[ $# -gt 0 ]]; then
  log "running: attrition $*"
  exec attrition "$@"
fi

PERIOD="${PERIOD:-auto}"
if [[ "$PERIOD" == "auto" || -z "$PERIOD" ]]; then
  PERIOD="$(previous_period)"
  log "PERIOD no definido -> mes anterior: ${PERIOD}"
fi

if [[ ! "$PERIOD" =~ ^[0-9]{6}$ ]]; then
  log "PERIOD invalido: '${PERIOD}' (formato esperado YYYYMM)"
  exit 2
fi
export PERIOD

args=(score-batch --period "$PERIOD")
if [[ "${SKIP_DRIFT:-false}" == "true" ]]; then
  args+=(--skip-drift)
fi

if [[ -n "${MODEL_VERSION:-}" ]]; then
  model_ref="${MODEL_NAME:-bank-attrition}/${MODEL_VERSION}"
else
  model_ref="${MODEL_NAME:-bank-attrition}@${MODEL_ALIAS:-champion}"
fi
log "env=${ENV:-local} bucket=${DATA_BUCKET:-<unset>} model=${model_ref} cloudwatch=${CLOUDWATCH_METRICS_ENABLED:-false}"
log "running: attrition ${args[*]}"
exec attrition "${args[@]}"
