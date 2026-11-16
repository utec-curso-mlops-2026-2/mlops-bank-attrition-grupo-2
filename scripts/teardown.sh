#!/usr/bin/env bash
# Elimina los stacks en orden inverso para cortar costos despues de la demo.
# Orden: online -> batch -> feature-store (si existe) -> mlflow -> [base]
# Uso: ./scripts/teardown.sh [--include-base] [--yes]
#   --include-base  tambien borra el stack base (ECR, SNS, Budget, OIDC). El bucket S3 se
#                   CONSERVA (DeletionPolicy: Retain) para no perder datos/artefactos.
#   --yes           no pide confirmacion (CI)
set -euo pipefail

PROJECT="${PROJECT_NAME:-utec-bank-attrition}"
REGION="${AWS_REGION:-us-east-1}"
INCLUDE_BASE=false
ASSUME_YES=false
for arg in "$@"; do
  case "$arg" in
    --include-base) INCLUDE_BASE=true ;;
    --yes|-y) ASSUME_YES=true ;;
    *) echo "Argumento desconocido: $arg" >&2; exit 2 ;;
  esac
done

STACKS=(
  "${ONLINE_STACK:-${PROJECT}-online}"
  "${BATCH_STACK:-${PROJECT}-batch}"
  "${FEATURE_STORE_STACK:-${PROJECT}-feature-store}"
  "${MLFLOW_STACK:-${PROJECT}-mlflow}"
)
$INCLUDE_BASE && STACKS+=("${BASE_STACK:-${PROJECT}-base}")

stack_exists() {
  aws cloudformation describe-stacks --stack-name "$1" --region "$REGION" >/dev/null 2>&1
}

echo "Region: $REGION"
echo "Se eliminaran (si existen):"
printf '  - %s\n' "${STACKS[@]}"
if ! $ASSUME_YES; then
  read -r -p "Escribe 'borrar' para confirmar: " answer
  [[ "$answer" == "borrar" ]] || { echo "Cancelado."; exit 1; }
fi

for stack in "${STACKS[@]}"; do
  if ! stack_exists "$stack"; then
    echo "-- $stack no existe, se omite"
    continue
  fi
  if [[ "$stack" == *mlflow* ]]; then
    echo "-- Nota: la BD de MLflow se respalda cada 15 min en s3://<bucket>/mlflow-backups/ y se restaura al recrear el stack."
  fi
  echo "-- Eliminando $stack ..."
  aws cloudformation delete-stack --stack-name "$stack" --region "$REGION"
  aws cloudformation wait stack-delete-complete --stack-name "$stack" --region "$REGION"
  echo "   $stack eliminado"
done

echo "Listo. Queda el bucket S3 de datos (DeletionPolicy: Retain, costo ~centavos)."
echo "Para borrarlo: vaciarlo incluyendo versiones (consola > Empty) y luego 'aws s3 rb s3://<bucket>'."
