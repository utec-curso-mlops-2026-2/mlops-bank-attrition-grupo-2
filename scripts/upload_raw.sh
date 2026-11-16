#!/usr/bin/env bash
# Sube los CSV crudos de un periodo a s3://$DATA_BUCKET/raw/<YYYYMM>/
# Uso: DATA_BUCKET=mi-bucket ./scripts/upload_raw.sh 202611 [carpeta_local (default data/raw/<YYYYMM>)]
# Usa `attrition upload-raw` si el CLI esta instalado; si no, cae a `aws s3 cp`.
set -euo pipefail

PERIOD="${1:?Uso: $0 <YYYYMM> [carpeta_local]}"
SRC_DIR="${2:-${RAW_DATA_DIR:-data/raw/${PERIOD}}}"
[[ "$PERIOD" =~ ^[0-9]{6}$ ]] || { echo "Periodo invalido: $PERIOD" >&2; exit 2; }

if command -v attrition >/dev/null 2>&1 && [[ "${FORCE_AWS_CLI:-false}" != "true" ]]; then
  exec attrition upload-raw --period "$PERIOD" --local-dir "$SRC_DIR"
fi

: "${DATA_BUCKET:?Definir DATA_BUCKET}"
FILES=(train_clientes_sample.csv train_requerimientos_sample.csv oot_clientes_sample.csv oot_requerimientos_sample.csv)
for f in "${FILES[@]}"; do
  if [[ ! -f "$SRC_DIR/$f" ]]; then
    echo "Falta $SRC_DIR/$f" >&2
    exit 1
  fi
done
for f in "${FILES[@]}"; do
  aws s3 cp "$SRC_DIR/$f" "s3://${DATA_BUCKET}/raw/${PERIOD}/${f}" --only-show-errors
  echo "subido s3://${DATA_BUCKET}/raw/${PERIOD}/${f}"
done
