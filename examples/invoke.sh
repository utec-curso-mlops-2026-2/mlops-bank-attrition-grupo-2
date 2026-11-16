#!/usr/bin/env bash
# Invoca la API de attrition. Uso: API_URL=http://localhost:8000 ./examples/invoke.sh [request.json]
set -euo pipefail
API_URL="${API_URL:-http://localhost:8000}"
REQ="${1:-$(dirname "$0")/request.json}"

echo "== GET /health";     curl -sS "${API_URL}/health"; echo
echo "== GET /model-info"; curl -sS "${API_URL}/model-info"; echo
echo "== POST /predict"
curl -sS -X POST "${API_URL}/predict" \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: ${REQUEST_ID:-$(uuidgen 2>/dev/null || echo demo-request)}" \
  --data-binary @"${REQ}"
echo
