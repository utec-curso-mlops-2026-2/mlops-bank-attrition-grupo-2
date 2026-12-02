#!/usr/bin/env bash
# Smoke test de la API online: GET /health, GET /model-info y POST /predict.
# Uso: API_URL=https://xxxx.execute-api.us-east-1.amazonaws.com ./scripts/smoke_test.sh [request.json]
# Variables opcionales:
#   REQUEST_FILE   payload para /predict (default examples/request.json)
#   SMOKE_OUT_DIR  carpeta donde guardar evidencia (default smoke-evidence)
#   RETRIES        reintentos para /health (cold start del modelo; default 10)
#   SIGV4=true     firma /predict con SigV4 (si PredictAuthorization=AWS_IAM); usa AWS_* del entorno
set -euo pipefail

: "${API_URL:?Definir API_URL (output ApiUrl del stack online)}"
API_URL="${API_URL%/}"
REQUEST_FILE="${1:-${REQUEST_FILE:-examples/request.json}}"
OUT_DIR="${SMOKE_OUT_DIR:-smoke-evidence}"
RETRIES="${RETRIES:-10}"
mkdir -p "$OUT_DIR"

if [[ ! -f "$REQUEST_FILE" ]]; then
  echo "No existe el payload $REQUEST_FILE" >&2
  exit 2
fi

fail() { echo "SMOKE TEST FAILED: $*" >&2; exit 1; }

request() { # method path outfile [data-file]
  local method="$1" path="$2" out="$3" data="${4:-}"
  local -a opts=(-sS -o "$out" -w '%{http_code} %{time_total}\n' -X "$method" --max-time 60)
  if [[ -n "$data" ]]; then
    opts+=(-H 'Content-Type: application/json' --data-binary "@${data}")
    if [[ "${SIGV4:-false}" == "true" ]]; then
      opts+=(--aws-sigv4 "aws:amz:${AWS_REGION:-us-east-1}:execute-api"
             --user "${AWS_ACCESS_KEY_ID}:${AWS_SECRET_ACCESS_KEY}")
      [[ -n "${AWS_SESSION_TOKEN:-}" ]] && opts+=(-H "x-amz-security-token: ${AWS_SESSION_TOKEN}")
    fi
  fi
  curl "${opts[@]}" "${API_URL}${path}"
}

echo "==> GET ${API_URL}/health"
status=""
for i in $(seq 1 "$RETRIES"); do
  # `|| true`: read devuelve 1 si no hay newline final; con set -e eso mataria el script.
  read -r status latency < <(request GET /health "$OUT_DIR/health.json" || echo "000 0") || true
  status="${status:-000}"; latency="${latency:-0}"
  echo "   intento $i: HTTP $status (${latency}s)"
  [[ "$status" == "200" ]] && break
  sleep $((i * 3))
done
[[ "$status" == "200" ]] || fail "/health devolvio HTTP $status"

echo "==> GET ${API_URL}/model-info"
read -r status latency < <(request GET /model-info "$OUT_DIR/model-info.json" || echo "000 0") || true
echo "   HTTP $status (${latency}s)"
[[ "$status" == "200" ]] || fail "/model-info devolvio HTTP $status"

echo "==> POST ${API_URL}/predict ($REQUEST_FILE)"
read -r status latency < <(request POST /predict "$OUT_DIR/predict.json" "$REQUEST_FILE" || echo "000 0") || true
echo "   HTTP $status (${latency}s)"
[[ "$status" == "200" ]] || { cat "$OUT_DIR/predict.json" >&2 || true; fail "/predict devolvio HTTP $status"; }

if command -v jq >/dev/null 2>&1; then
  jq . "$OUT_DIR/health.json" "$OUT_DIR/model-info.json" "$OUT_DIR/predict.json" > "$OUT_DIR/summary.txt" || true
fi
cat > "$OUT_DIR/result.txt" <<TXT
api_url=${API_URL}
timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
predict_status=${status}
predict_latency_s=${latency}
TXT
echo "SMOKE TEST OK -> evidencia en ${OUT_DIR}/"
