#!/usr/bin/env bash
# Abre un Pull Request hacia master como attrition-bot[bot] (GitHub App) con una "personalidad".
#
# Uso:
#   BOT_TOKEN=<token de instalacion de la App> ./scripts/bot_pr.sh <personalidad> <rama> "<titulo>"
#
#   personalidad : data | ml | mlops
#   rama         : bot/<personalidad>/<descripcion>   (p.ej. bot/ml/umbral-segmentos)
#   titulo       : Conventional Commit con scope = personalidad (p.ej. "feat(ml): ajusta umbrales")
#
# El token debe ser de la GitHub App (actions/create-github-app-token en Actions, o generado
# localmente): asi el PR dispara CI, cosa que no ocurre con GITHUB_TOKEN. Ver docs/infra/GITHUB_APP.md.
# El bot NUNCA mergea: todo PR requiere revision y aprobacion humana (squash merge).
set -euo pipefail

usage() {
  sed -n '2,13p' "$0" >&2
  exit 2
}

[[ $# -eq 3 ]] || usage
PERSONALITY="$1"
BRANCH="$2"
TITLE="$3"
REPO="${REPO:-utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2}"
BASE="${BASE:-master}"
TOKEN="${BOT_TOKEN:-${GH_TOKEN:-}}"

case "$PERSONALITY" in
  data)  ROLE="Data Engineering" ;;
  ml)    ROLE="ML Engineering" ;;
  mlops) ROLE="MLOps" ;;
  *) echo "Personalidad invalida: '$PERSONALITY' (usar data | ml | mlops)" >&2; exit 2 ;;
esac

if [[ -z "$TOKEN" ]]; then
  echo "Falta el token de la App: exportar BOT_TOKEN (o GH_TOKEN)" >&2
  exit 2
fi

if [[ "$BRANCH" != "bot/${PERSONALITY}/"* ]]; then
  echo "La rama debe empezar con bot/${PERSONALITY}/ (recibido: $BRANCH)" >&2
  exit 2
fi

title_re="^(feat|fix|docs|test|ci|refactor|chore|build|perf)\\(${PERSONALITY}\\)!?: .+"
if [[ ! "$TITLE" =~ $title_re ]]; then
  echo "Titulo invalido: debe ser '<tipo>(${PERSONALITY}): <descripcion>' (recibido: $TITLE)" >&2
  exit 2
fi

if ! git rev-parse --verify --quiet "$BRANCH" >/dev/null; then
  echo "La rama local $BRANCH no existe" >&2
  exit 2
fi

# Push de la rama con el token de la App. El autor de los commits es el configurado en git
# (para el bot: "attrition-bot[bot] <BOT_USER_ID+attrition-bot[bot]@users.noreply.github.com>").
git push "https://x-access-token:${TOKEN}@github.com/${REPO}.git" "${BRANCH}:refs/heads/${BRANCH}"

BODY=$(cat <<MD
## Qué cambia
PR generado por **attrition-bot[bot]**, personalidad **${ROLE}** (scope \`${PERSONALITY}\`).

## Revisión humana obligatoria
- [ ] Revisado por el responsable técnico (el bot no es integrante del equipo y no mergea).
- [ ] CI en verde (\`CI / ci-ok\`) y título Conventional Commit válido.
- [ ] Merge con **Squash and merge** (el título del PR es el commit en \`master\`).
MD
)

GH_TOKEN="$TOKEN" gh pr create \
  --repo "$REPO" \
  --base "$BASE" \
  --head "$BRANCH" \
  --title "$TITLE" \
  --body "$BODY"
