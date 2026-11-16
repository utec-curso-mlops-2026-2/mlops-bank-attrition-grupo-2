# Configuración del repositorio en GitHub

Guía para crear el repositorio del equipo desde la plantilla del curso, traer este código con
un historial que cumpla R1 (gitflow, commits y PRs de todos) y dejar listos secrets, variables,
environment y reglas de protección.

## 1. Crear el repositorio desde la plantilla

1. Ir a <https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-template> >
   **Use this template** > *Create a new repository*.
2. Owner: `utec-curso-mlops-2026-2`; nombre: `mlops-bank-attrition-<equipo>`; visibilidad según
   indicación del curso. **No** marcar "Include all branches".
3. Settings > Collaborators and teams: agregar a todos los integrantes con rol *Write* (y crear el
   team `equipo-<n>` si se usará en `CODEOWNERS`).

```bash
gh repo create utec-curso-mlops-2026-2/mlops-bank-attrition-<equipo> \
  --template utec-curso-mlops-2026-2/mlops-bank-attrition-template --private --clone
cd mlops-bank-attrition-<equipo>
git switch -c develop && git push -u origin develop
gh repo edit --default-branch develop        # opcional: PRs apuntan a develop por defecto
```

## 2. Traer este código **por PRs**, no en un solo commit

El historial se evalúa: no copiar todo en un commit de `master`. Copiar el código por bloques
funcionales, cada bloque en su `feature/*`, por el integrante responsable, con PR a `develop`
revisado por otro integrante (orden sugerido en §5).

```bash
# Cada integrante, en su máquina:
git switch develop && git pull
git switch -c feature/pipeline-features
cp -r <ruta_de_este_proyecto>/src/attrition/{features.py,data.py,io.py} src/attrition/
cp <ruta_de_este_proyecto>/tests/test_features.py tests/
git add -p && git commit -m "feat(features): construir features de clientes y requerimientos"
git push -u origin feature/pipeline-features && gh pr create --base develop --fill
```

Antes del primer push revisar que **no** se suban `data/`, `outputs/`, `mlruns/`, `mlflow.db`,
`.venv/`, `.env`, `infra/parameters/*.json` (`git status` + `.gitignore`).

## 3. Protección de ramas, CODEOWNERS y environment

**Rulesets / Branch protection** para `master` y `develop` (Settings > Rules > Rulesets):

| Regla | `master` | `develop` |
|---|---|---|
| Require a pull request (approvals) | 1 + Code Owners | 1 |
| Dismiss stale approvals on new commits | sí | sí |
| Require status checks: `ci-ok` | sí | sí |
| Require branches up to date | sí | sí |
| Require conversation resolution | sí | sí |
| Block force pushes / deletions | sí | sí |
| Bypass list | vacía | vacía |

El check `ci-ok` aparece en la lista recién después de la primera ejecución de `ci.yml` (abrir un
PR de prueba primero).

**CODEOWNERS:** reemplazar `@utec-curso-mlops-2026-2/equipo-mlops` en `.github/CODEOWNERS` por el
team real o por los usuarios (`@usuario1 @usuario2`), p.ej. `/infra/ @usuario3` y
`/src/attrition/ @usuario1 @usuario2`.

**Environment `production`** (Settings > Environments): *Required reviewers* = 1 integrante
distinto del autor; *Deployment branches* = `master`. El job `deploy` de `cd.yml` espera esa
aprobación.

## 4. Secrets y variables de Actions

Valores obtenidos de los outputs de los stacks (ver `docs/infra/DEPLOY.md` §3-§4).

**Secrets** (Settings > Secrets and variables > Actions > Secrets):

| Nombre | Origen |
|---|---|
| `AWS_ROLE_ARN` | output `GitHubActionsRoleArn` del stack base (OIDC) |
| `CFN_EXECUTION_ROLE_ARN` | output `CfnExecutionRoleArn` del stack base |
| `MLFLOW_TRACKING_URI` | output `TrackingUri` del stack mlflow |
| `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | secreto de Secrets Manager `AuthSecretArn` |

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

## 5. Reparto sugerido de ramas y PRs (4 integrantes)

Cada fila es un PR a `develop` con autor y revisor distintos. Ajustar a 3 integrantes fusionando
las columnas de I3 e I4.

| # | Rama | Autor | Revisor | Contenido |
|---|---|---|---|---|
| 1 | `feature/estructura-base` | I4 | I1 | `pyproject.toml`, `requirements*.txt`, `conda.yaml`, `.gitignore`, `Makefile`, `config/config.yaml` inicial, `src/attrition/{config,logging_utils,io}.py`, `tests/test_config.py` |
| 2 | `feature/datos-features` | I1 | I2 | `data.py`, `features.py`, `tests/test_features.py`, `upload-raw` |
| 3 | `feature/ci-workflow` | I3 | I4 | `.github/workflows/ci.yml`, composite action, PR template, CODEOWNERS, dependabot |
| 4 | `feature/preprocesamiento-modelos` | I1 | I3 | `preprocessing.py`, `models.py`, `metrics.py`, `plots.py`, tests |
| 5 | `feature/mlflow-tracking-train` | I2 | I1 | `tracking.py`, `train.py`, `tests/test_pipeline_e2e.py` (parte train) |
| 6 | `feature/optuna-tuning` | I1 | I2 | `tuning.py` (bonus B1) |
| 7 | `feature/model-registry` | I2 | I4 | `registry.py`, `promote`, `tests/test_registry.py` |
| 8 | `feature/batch-scoring` | I2 | I3 | `batch.py`, `offers.py`, `score-batch`, tests |
| 9 | `feature/drift-psi` | I4 | I2 | `monitoring.py`, `drift`, tests |
| 10 | `feature/api-online` | I4 | I1 | `serving/`, `examples/`, `tests/test_api.py`, `tests/test_schemas.py` |
| 11 | `feature/infra-base-mlflow` | I3 | I2 | `infra/cloudformation/{base,mlflow}.yaml`, parámetros ejemplo, `scripts/cfn_params.py` |
| 12 | `feature/docker` | I3 | I4 | `docker/`, `.dockerignore`, `docker-compose.yml`, `scripts/local_s3_init.py` |
| 13 | `feature/infra-batch-online` | I3 | I1 | `infra/cloudformation/{batch,online}.yaml`, `scripts/{batch_entrypoint,smoke_test}.sh` |
| 14 | `feature/train-cd-workflows` | I3 | I2 | `train.yml`, `cd.yml`, `scripts/mlflow_model_info.py` |
| 15 | `feature/feature-store` | I1 | I3 | `feature_store.py`, `publish-features`, `sagemaker-feature-store.yaml` |
| 16 | `feature/simulacion-drift` | I2 | I4 | `simulation.py`, `simulate-drift`, tests (bonus B3) |
| 17 | `feature/docs` | I4 + todos | I1 | README, `docs/`, `CONTRIBUTING.md`, `CHANGELOG.md` |
| 18 | `release/1.0.0` | I4 | I3 | PR `develop` -> `master` (dispara CD), tag `v1.0.0` |

Tras cada merge a `develop`, el resto hace `git pull` y rebase de sus ramas. Usar
Conventional Commits (ver `CONTRIBUTING.md`) y varios commits por PR (no uno gigante).

## 6. Primer flujo completo

1. PR #1-#3 mergeados -> el CI ya corre en cada PR.
2. Desplegar `base` y `mlflow` (DEPLOY.md), cargar secrets/vars, subir datos a S3.
3. Ejecutar **Train** (workflow_dispatch) desde `develop` -> modelo `@champion` en el Registry remoto.
4. PR `release/1.0.0` (o `develop`) -> `master`, aprobar el environment `production` -> CD
   despliega batch + online y corre el smoke test.
5. Ejecutar el batch manualmente una vez y esperar (o adelantar con `ScheduleExpression`) una
   ejecución **automática** del scheduler para la evidencia de R7.
