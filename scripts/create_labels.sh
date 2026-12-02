#!/usr/bin/env bash
# Crea (o actualiza) las etiquetas usadas por la convencion trunk-based + attrition-bot.
# Uso: ./scripts/create_labels.sh [owner/repo]   (requiere gh autenticado con permisos de admin/write)
set -euo pipefail

REPO="${1:-utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2}"

create() {
  local name="$1" color="$2" desc="$3"
  gh label create "$name" --repo "$REPO" --color "$color" --description "$desc" --force
}

create "agent:data"  "1D76DB" "attrition-bot - personalidad Data Engineering (scope data)"
create "agent:ml"    "5319E7" "attrition-bot - personalidad ML Engineering (scope ml)"
create "agent:mlops" "0E8A16" "attrition-bot - personalidad MLOps (scope mlops)"
create "devops"      "D93F0B" "CI/CD, IaC y automatizacion del repositorio (scope devops)"
create "dependencies" "0366D6" "Actualizacion de dependencias (dependabot)"
create "python"      "3572A5" "Dependencias Python"
create "ci"          "BFD4F2" "GitHub Actions"
create "docker"      "0DB7ED" "Imagenes Docker"

echo "Etiquetas listas en $REPO"
