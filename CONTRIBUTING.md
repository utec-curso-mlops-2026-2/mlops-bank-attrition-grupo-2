# Guía de contribución

## 1. Modelo de ramas: trunk-based development

Un único trunk, **`master`**, siempre desplegable. Todo cambio entra por Pull Request desde una
rama de vida corta (horas, máximo 1-2 días) y se integra con **Squash and merge**.

| Rama | Propósito | Se crea desde | Se integra en | Protegida |
|---|---|---|---|---|
| `master` | Trunk único. Cada merge dispara `ci.yml` (re-valida), `cd.yml` (deploy a AWS) y `release-please.yml` (versión). | - | - | Sí |
| `feat/<desc>`, `fix/<desc>`, `docs/<desc>`, ... | Cambio humano acotado (p.ej. `feat/drift-psi`). | `master` | `master` (squash) | No |
| `bot/<personalidad>/<desc>` | Cambio propuesto por `attrition-bot[bot]` (`data`, `ml`, `mlops`). | `master` | `master` (squash, aprobación humana) | No |

No existen `develop`, `release/*` ni `hotfix/*`: las versiones se cortan desde `master` con
release-please y un hotfix es un PR `fix(...)` normal hacia `master`.

Reglas:
- **Nunca** push directo a `master`: todo entra por Pull Request con `CI / ci-ok` en verde.
- Ramas cortas, pequeñas y actualizadas (`git rebase origin/master` frecuente).
- Trabajo incompleto detrás de configuración (`config/config.yaml`) en lugar de ramas largas.

```bash
git switch master && git pull --ff-only
git switch -c feat/simulacion-drift
# ... commits atómicos ...
git push -u origin feat/simulacion-drift
gh pr create --base master --title "feat(ml): agrega simulacion de drift" --fill
```

## 2. Commits y títulos de PR: Conventional Commits

Formato: `<tipo>(<scope opcional>): <descripción en imperativo>`. Con squash merge **el título del
PR es el commit que queda en `master`**; lo valida el workflow `PR Title` y lo usa release-please
para calcular la versión.

| Tipo | Uso | Efecto SemVer |
|---|---|---|
| `feat` | Nueva funcionalidad | MINOR |
| `fix` | Corrección de bug | PATCH |
| `perf` | Rendimiento | PATCH |
| `docs` | Documentación | - |
| `test` | Tests | - |
| `refactor` | Cambio interno sin cambiar comportamiento | - |
| `ci` | Workflows de GitHub Actions | - |
| `build` | Docker, dependencias | - |
| `chore` | Mantenimiento (incluye `chore: release x.y.z`) | - |

`!` tras el tipo/scope (`feat(ml)!: ...`) o `BREAKING CHANGE:` en el cuerpo -> MAJOR.

| Scope (opcional) | Área | Etiqueta automática |
|---|---|---|
| `data` | Ingesta, features, Feature Store, validación de datos | `agent:data` |
| `ml` | Modelado, tuning, métricas, registry | `agent:ml` |
| `mlops` | Batch, API, monitoreo/drift, MLflow | `agent:mlops` |
| `devops` | CI/CD, IaC, Docker, configuración del repo | `devops` |
| `deps` / `deps-dev` | Dependencias (dependabot) | - |

Ejemplos: `feat(data): valida esquema de raw/<yyyymm>`, `fix(mlops): corrige PSI con bins vacíos`,
`ci(devops): agrega release-please`, `docs: actualiza guion de demo`.

- Commits **pequeños y atómicos**, que pasen `make lint test`.
- No incluir datos, modelos, `.env`, credenciales ni archivos generados (`outputs/`, `mlruns/`).

## 3. Pull Requests

1. Base: siempre `master`.
2. Completar la plantilla (`.github/pull_request_template.md`): qué cambia, por qué, evidencia.
3. Antes de abrir: `make lint test` en verde.
4. Checks requeridos: `CI / ci-ok` y `PR Title / Conventional Commit title`.
5. **Squash and merge** (única opción habilitada); la rama se borra automáticamente.

Checklist del revisor: el código está en `src/` (no en notebooks), hay tests para la lógica nueva,
los parámetros están en `config/config.yaml`, no hay secretos, la documentación se actualizó.

## 4. PRs del agente de IA `attrition-bot[bot]`

`attrition-bot[bot]` es una GitHub App (automatización, **no integrante del equipo**) con tres
personalidades: `data` (Data Engineering), `ml` (ML Engineering) y `mlops` (MLOps). Abre PRs desde
ramas `bot/<personalidad>/<desc>` con título `<tipo>(<personalidad>): ...` usando
`scripts/bot_pr.sh`. Configuración en [`docs/infra/GITHUB_APP.md`](docs/infra/GITHUB_APP.md).

- **Todo PR del bot requiere revisión y aprobación humana** del responsable técnico antes del merge.
- El bot nunca aprueba ni mergea; no figura en la lista de *bypass* del ruleset.

## 5. Protección de `master` (configurar una vez; ver `docs/SETUP_GITHUB.md`)

Settings > Rules > Rulesets > `master`:
- Require a pull request before merging: 1 approval, *Dismiss stale approvals*, *Require conversation resolution*.
- Require status checks: **`ci-ok`** y **`Conventional Commit title`**; *Require branches to be up to date*.
- Block force pushes y deletions.
- Bypass: solo el rol *Repository admin* (responsable técnico, para sus propios PRs ya que GitHub no
  permite auto-aprobarse). La GitHub App **no** se agrega al bypass, por lo que sus PRs siempre
  necesitan la aprobación humana.

Settings > General > Pull Requests: solo *Allow squash merging* (default message: *Pull request
title*), *Automatically delete head branches*.

## 6. Versionado y releases (SemVer)

`release-please.yml` mantiene un PR `chore: release x.y.z` que actualiza `CHANGELOG.md`,
`pyproject.toml` y `src/attrition/__init__.py`. Al mergearlo se crea el tag `vX.Y.Z` y el GitHub
Release. Versión inicial: `v1.0.0` (manifest `.release-please-manifest.json`).

## 7. Entorno de desarrollo

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -e ".[dev]"
make lint test          # ruff + shellcheck, pytest con cobertura
make format             # ruff format + autofix
```

Estilo: ruff (línea 100), type hints, docstrings breves en español, logs JSON vía
`attrition.logging_utils`. Nada de rutas, semillas o umbrales *hardcodeados*: todo en el config.
