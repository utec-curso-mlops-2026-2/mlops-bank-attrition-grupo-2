#!/usr/bin/env bash
# Crea (o actualiza) las etiquetas usadas por la convencion trunk-based + attrition-bot.
# Dependabot no usa etiquetas (labels: [] en .github/dependabot.yml).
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

echo "Etiquetas listas en $REPO"
