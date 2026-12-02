# Configuración del repositorio en GitHub

Repositorio: <https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2> (Grupo 2),
creado desde la plantilla del curso. La versión `v1.0.0` se construyó con gitflow; desde entonces
el proyecto usa **trunk-based development** (trunk `master`, ramas cortas, squash merge,
Conventional Commits y SemVer con release-please; justificación en el README §8).

## 1. Repositorio y colaboradores

1. Creado desde <https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-template>
   (**Use this template**), owner `utec-curso-mlops-2026-2`.
2. Integrante activo: Max Houston Ramírez Martel (responsable técnico). El equipo original fue de
   4 integrantes; 3 no participaron (ver comunicación con docentes).
3. Automatización: GitHub App `attrition-bot[bot]` instalada solo en este repo
   ([`infra/GITHUB_APP.md`](infra/GITHUB_APP.md)).

## 2. Ajustes del repositorio (Settings > General)

- Default branch: `master`.
- Pull Requests: solo **Allow squash merging** (default commit message: *Pull request title*);
  desmarcar merge commits y rebase merging; marcar **Automatically delete head branches**.
- Actions > General > Workflow permissions: *Read repository contents*; marcar **Allow GitHub
  Actions to create and approve pull requests** (necesario para release-please con
  `GITHUB_TOKEN` si aún no existe la App).

## 3. Ruleset de `master`, CODEOWNERS y environment

**Ruleset** (Settings > Rules > Rulesets > New branch ruleset, target `master`):

| Regla | Valor |
|---|---|
| Require a pull request (approvals) | 1, *Dismiss stale approvals*, *Require conversation resolution* |
| Require status checks | `ci-ok` y `Conventional Commit title`; *Require branches up to date* |
| Block force pushes / deletions | sí |
| Bypass list | solo *Repository admin* (responsable técnico; GitHub no permite auto-aprobar sus propios PRs). La App **no** va en el bypass: sus PRs siempre necesitan aprobación humana |

Los checks aparecen en la lista recién después de su primera ejecución (abrir un PR de prueba).
`Conventional Commit title` (workflow `pr-title.yml`, `pull_request_target`) se ejecuta una vez que
el workflow está en `master`.

**CODEOWNERS:** reemplazar `@utec-curso-mlops-2026-2/equipo-mlops` en `.github/CODEOWNERS` por el
usuario del responsable técnico si el team no existe.

**Environment `production`** (Settings > Environments): *Required reviewers* = responsable técnico;
*Deployment branches* = `master`. El job `deploy` de `cd.yml` espera esa aprobación.

**Etiquetas:** `./scripts/create_labels.sh` (una vez) crea `agent:data`, `agent:ml`,
`agent:mlops`, `devops` y las de dependabot.

## 4. Secrets y variables de Actions

Valores obtenidos de los outputs de los stacks (ver `docs/infra/DEPLOY.md` §3-§4).

**Secrets** (Settings > Secrets and variables > Actions > Secrets):

| Nombre | Origen |
|---|---|
| `AWS_ROLE_ARN` | output `GitHubActionsRoleArn` del stack base (OIDC) |
| `CFN_EXECUTION_ROLE_ARN` | output `CfnExecutionRoleArn` del stack base |
| `MLFLOW_TRACKING_URI` | output `TrackingUri` del stack mlflow |
| `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | secreto de Secrets Manager `AuthSecretArn` |
| `APP_ID` / `APP_PRIVATE_KEY` | GitHub App `attrition-bot` (ver [`infra/GITHUB_APP.md`](infra/GITHUB_APP.md)) |

**Variables:** `AWS_REGION`, `PROJECT_NAME`, `ENV_NAME`, `DATA_BUCKET`, `VPC_ID`, `SUBNET_IDS`,
`MODEL_NAME`, `MODEL_ALIAS`, `ECR_BATCH_REPOSITORY`, `ECR_ONLINE_REPOSITORY`, `BASE_STACK_NAME`,
`MLFLOW_STACK_NAME`, `BATCH_STACK_NAME`, `ONLINE_STACK_NAME`, `RETRAIN_ENABLED`,
`ONLINE_DEPLOYMENT_PREFERENCE`, `BATCH_SCHEDULE_STATE` (tabla con ejemplos en
`docs/infra/DEPLOY.md` §4.2).

```bash
gh secret set AWS_ROLE_ARN --body "arn:aws:iam::<account>:role/..."
gh variable set DATA_BUCKET --body "<bucket>"
gh variable set RETRAIN_ENABLED --body "true"
```

El stack base configura la confianza OIDC con `GitHubRepo=<org>/<repo>`: si el nombre del repo
cambia, actualizar el parámetro y redeplegar el stack base.

## 5. Flujo de trabajo diario (trunk-based)

```bash
git switch master && git pull --ff-only
git switch -c feat/umbral-segmentos
# ... commits atómicos, make lint test ...
git push -u origin feat/umbral-segmentos
gh pr create --base master --title "feat(ml): ajusta umbrales de segmento"
# CI verde -> Squash and merge -> CD + release-please
```

PRs del agente: `attrition-bot[bot]` usa ramas `bot/<data|ml|mlops>/...` y
`scripts/bot_pr.sh`; cada PR lo revisa y aprueba el responsable técnico antes del squash merge.
Releases: mergear el PR `chore: release x.y.z` de release-please crea el tag `vX.Y.Z`.

## 6. Migración de gitflow a trunk-based (una vez)

1. Mergear (squash) el PR `feat/trunk-based` hacia `master`.
2. Aplicar §2 (solo squash, borrar ramas) y §3 (ruleset de `master`); eliminar la regla de `develop`.
3. Cerrar los PRs de dependabot abiertos contra `develop` (se recrean contra `master`).
4. Borrar `develop`: `git push origin --delete develop` (y ramas `release/*`, `hotfix/*` si existen).
5. Crear la GitHub App y los secrets `APP_ID` / `APP_PRIVATE_KEY`; ejecutar
   `./scripts/create_labels.sh`.
6. Ejecutar **Train** (workflow_dispatch) desde `master` cuando se necesite un nuevo champion.
