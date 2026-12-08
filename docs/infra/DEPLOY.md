# Runbook de despliegue - UTEC Bank Attrition (AWS + GitHub Actions)

Infraestructura como código con **CloudFormation** (`infra/cloudformation/`), imágenes Docker
(`docker/`) y CI/CD con **GitHub Actions** (`.github/workflows/`). Este documento explica cómo
levantar todo desde cero, operar la demo, controlar costos y limpiar.

---

## 1. Arquitectura

```
                    GitHub Actions (OIDC, sin access keys)
   PR -> ci.yml (ruff, pytest, cfn-lint, actionlint, docker build)
   dispatch/cron -> train.yml (train -> registro MLflow -> promote champion/challenger)
   push master -> cd.yml (build+push ECR -> deploy CFN batch+online -> smoke test)
                                   |
 ┌─────────────────────────────────┼──────────────────────────────────────────────────┐
 │ AWS                             v                                                  │
 │  [base]  S3 data bucket (raw/ scores/ monitoring/ mlflow-artifacts/ mlflow-backups/)│
 │          ECR batch + online · SNS alerts · Budget · Log groups · OIDC + roles       │
 │                                                                                     │
 │  [mlflow] EC2 t3.small + EIP ── MLflow server (basic-auth, SQLite, artefactos S3)   │
 │              ^             ^                                                        │
 │              │ models:/bank-attrition@champion                                      │
 │  [batch]  EventBridge Scheduler (día 1, 06:00 Lima) -> ECS Fargate RunTask          │
 │           score-batch --period <mes anterior> -> s3 scores/ + monitoring/ (PSI)     │
 │           CloudWatch max_psi > 0.25 -> alarma -> SNS (email)                         │
 │                                                                                     │
 │  [online] API Gateway HTTP API (/health, /model-info, /predict, throttling, logs)   │
 │           -> Lambda alias "live" (imagen online) + CodeDeploy canary/rollback        │
 │           alarmas 5XX / p95 / errores -> SNS                                         │
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

| Stack | Plantilla | Depende de | Contenido |
|---|---|---|---|
| `utec-bank-attrition-base` | `base.yaml` | - | S3 (versionado, cifrado, sin acceso público, lifecycle), ECR x2 (scan on push, lifecycle), log groups, SNS, AWS Budget, OIDC GitHub, rol GitHub Actions, rol de ejecución de CloudFormation |
| `utec-bank-attrition-mlflow` | `mlflow.yaml` | base | EC2 + EIP + SG por CIDR + instance profile (solo `mlflow-artifacts/` y `mlflow-backups/`), secreto basic-auth, systemd, backup SQLite a S3 |
| `utec-bank-attrition-batch` | `batch.yaml` | base, mlflow | ECS cluster + task def Fargate, roles task/execution, EventBridge Scheduler, alarma PSI, alertas de tareas fallidas |
| `utec-bank-attrition-online` | `online.yaml` | base, mlflow | Lambda (imagen), versión + alias `live`, CodeDeploy, HTTP API, alarmas |
| `utec-bank-attrition-feature-store` (opcional) | `sagemaker-feature-store.yaml` | base | Rol de SageMaker Feature Store y base Glue. El Feature Group lo crea `attrition publish-features` con el esquema exacto de `build_features` (`FEATURE_STORE_ENABLED=true FEATURE_STORE_ROLE_ARN=<output>`) |

---

## 2. Prerrequisitos

- Cuenta AWS con permisos de administrador para el **bootstrap** (solo los stacks `base` y `mlflow`).
- AWS CLI v2 configurado (`aws sts get-caller-identity`), región por defecto `us-east-1`.
- VPC con al menos **una subnet pública** (con ruta a Internet Gateway). La VPC por defecto sirve:
  ```bash
  aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query "Vpcs[0].VpcId" --output text
  aws ec2 describe-subnets --filters Name=vpc-id,Values=<vpc-id> Name=map-public-ip-on-launch,Values=true \
    --query "Subnets[].SubnetId" --output text
  ```
  No se usa NAT Gateway (~32 USD/mes): las tareas Fargate reciben IP pública (`AssignPublicIp=ENABLED`).
- Docker 24+ (para pruebas locales), Python 3.12, `make`.
- Repositorio `utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2` con trunk `master` (trunk-based).

---

## 3. Despliegue paso a paso

### 3.1 Parámetros

```bash
for s in base mlflow batch online; do cp infra/parameters/$s.example.json infra/parameters/$s.json; done
# Editar: AlertEmail, GitHubRepo, VpcId, SubnetId(s), AllowedCidr...
```
`ImageTag` de batch/online lo inyecta `make` (`IMAGE_TAG=<sha>`) o el workflow de CD. No hace falta editarlo.

### 3.2 Orden de stacks

| # | Comando | Quién | Parámetros clave |
|---|---|---|---|
| 1 | `make deploy-base` | admin (local) | `AlertEmail`, `MonthlyBudgetUSD`, `GitHubOrg`, `GitHubRepo`, `CreateOIDCProvider` (`false` si la cuenta ya tiene el proveedor de GitHub) |
| 2 | Confirmar la suscripción SNS en el email | admin | - |
| 3 | `make deploy-mlflow` | admin (local) | `VpcId`, `SubnetId` (pública), `AllowedCidr`, `InstanceType`, `MlflowVersion` (= versión de `mlflow` en `requirements.txt`) |
| 4 | Configurar GitHub (sección 4) | admin del repo | outputs de los stacks 1 y 3 |
| 5 | Subir datos: `DATA_BUCKET=<bucket> make upload-raw PERIOD=202408` | equipo | bucket = output `DataBucketName` |
| 6 | Actions > **Train** > Run workflow (`promote=true`) | equipo | crea la versión 1 y el alias `champion` |
| 7 | Merge a `master` -> **CD** (aprobar el environment `production`) | equipo | build + push ECR, deploy `batch` y `online`, smoke test |

> Por qué entrenar antes del CD: la Lambda carga `models:/bank-attrition@champion` en runtime; sin
> champion `/model-info` y `/predict` responden 503 y el smoke test falla.

Despliegue manual de batch/online (sin CD, p. ej. para depurar):
```bash
make ecr-push IMAGE_TAG=$(git rev-parse HEAD)
make deploy-batch  IMAGE_TAG=$(git rev-parse HEAD) CFN_ROLE_ARN=<CfnExecutionRoleArn>
make deploy-online IMAGE_TAG=$(git rev-parse HEAD) CFN_ROLE_ARN=<CfnExecutionRoleArn>
make smoke-test
```

### 3.3 Credenciales de MLflow

El stack `mlflow` genera el secreto (`AuthSecretArn`) con `username`/`password`:
```bash
aws secretsmanager get-secret-value --secret-id <AuthSecretArn> --query SecretString --output text
```
Copia los valores a los secrets de GitHub (no los pegues en issues/PRs ni en archivos).
El batch (ECS `secrets`) y la Lambda (dynamic reference `{{resolve:secretsmanager:...}}`) leen el mismo secreto.

---

## 4. Configuración de GitHub

### 4.1 Secrets (Settings > Secrets and variables > Actions > Secrets)

| Secret | Origen | Uso |
|---|---|---|
| `AWS_ROLE_ARN` | output `GitHubActionsRoleArn` (base) | `configure-aws-credentials` por OIDC (train, cd) |
| `CFN_EXECUTION_ROLE_ARN` | output `CfnExecutionRoleArn` (base) | `--role-arn` en `aws cloudformation deploy` (cd) |
| `MLFLOW_TRACKING_URI` | output `TrackingUri` (mlflow) | train/promote |
| `MLFLOW_TRACKING_USERNAME` | secreto `AuthSecretArn` -> `username` | train/promote |
| `MLFLOW_TRACKING_PASSWORD` | secreto `AuthSecretArn` -> `password` | train/promote |

### 4.2 Variables (Settings > Secrets and variables > Actions > Variables)

| Variable | Ejemplo | Uso |
|---|---|---|
| `AWS_REGION` | `us-east-1` | todos |
| `PROJECT_NAME` | `utec-bank-attrition` | nombres de stacks/repos por defecto |
| `ENV_NAME` | `prod` | parámetro `Env` |
| `ECR_BATCH_REPOSITORY` | `utec-bank-attrition-batch` | cd (output `BatchRepositoryName`) |
| `ECR_ONLINE_REPOSITORY` | `utec-bank-attrition-online` | cd (output `OnlineRepositoryName`) |
| `BASE_STACK_NAME` | `utec-bank-attrition-base` | cd |
| `MLFLOW_STACK_NAME` | `utec-bank-attrition-mlflow` | cd |
| `BATCH_STACK_NAME` | `utec-bank-attrition-batch` | cd |
| `ONLINE_STACK_NAME` | `utec-bank-attrition-online` | cd |
| `VPC_ID` | `vpc-...` | cd (batch) |
| `SUBNET_IDS` | `subnet-a,subnet-b` | cd (batch, lista separada por comas) |
| `DATA_BUCKET` | output `DataBucketName` | train (lee `raw/` de S3; vacío = datos locales del repo) |
| `MODEL_NAME` | `bank-attrition` | train/cd |
| `MODEL_ALIAS` | `champion` | train/cd (respaldo: la versión servida por batch y API sale de `config/model.json` -> `MODEL_VERSION`) |
| `RETRAIN_ENABLED` | `true` / `false` | habilita el cron mensual de `train.yml` (bonus B2) |
| `ONLINE_DEPLOYMENT_PREFERENCE` | `CodeDeployDefault.LambdaCanary10Percent5Minutes` | estrategia de despliegue de la Lambda |
| `BATCH_SCHEDULE_STATE` | `ENABLED` / `DISABLED` | activa/pausa el schedule mensual |

Regla: **identificadores no sensibles -> `vars`**, **ARNs de roles y credenciales -> `secrets`**.
Los workflows nunca imprimen secretos (se pasan por `env` y la contraseña de ECR se enmascara).

### 4.3 Environment `production`

Settings > Environments > New environment `production`:
- **Required reviewers**: el responsable técnico (aprueba cada despliegue a producción).
- **Deployment branches**: *Selected branches* -> `master`.
- (Opcional) mover aquí `CFN_EXECUTION_ROLE_ARN` como secret del environment.

El rol OIDC confía en `repo:<org>/<repo>:ref:refs/heads/master` y
`...:environment:production`, en formato clásico y en formato inmutable
(`repo:<org>@<orgId>/<repo>@<repoId>:...`, que GitHub usa cuando el repo tiene
`use_immutable_subject: true`); cualquier otra rama o fork no puede asumirlo. Los IDs se configuran
con los parámetros `GitHubOrgId` y `GitHubRepoId` de `base.json`
(`gh api repos/<org>/<repo> --jq '.owner.id, .id'`).

### 4.4 Ruleset de `master` (trunk-based; Settings > Rules > Rulesets)

| Regla | `master` |
|---|---|
| Require a pull request before merging | sí (1 aprobación; bypass solo *Repository admin*) |
| Dismiss stale approvals | sí |
| Require status checks to pass | `ci-ok` (workflow CI) y `Conventional Commit title` |
| Require branches to be up to date | sí |
| Require conversation resolution | sí |
| Restrict force pushes / deletions | sí |
| Merge method | solo squash (historia lineal) |

`ci-ok` agrega `lint-test`, `infra-lint` y `docker-build`, así basta un único check de CI.
Flujo: rama corta (`feat/*`, `fix/*`, `bot/<personalidad>/*`) -> PR a `master` -> squash merge
(dispara CD y release-please). Detalle en `docs/SETUP_GITHUB.md` y `CONTRIBUTING.md`.

---

## 5. Operación

| Tarea | Cómo |
|---|---|
| Ejecutar el batch fuera de calendario | output `RunTaskCommand` del stack batch (permite fijar `PERIOD`) |
| Ver scores / drift | `s3://<bucket>/scores/<yyyymm>/`, `s3://<bucket>/monitoring/<yyyymm>/` |
| Reentrenar | Actions > Train (manual) o cron mensual si `RETRAIN_ENABLED=true` |
| Cambiar el modelo servido (API online) | PR que edita `"version"` en `config/model.json` -> merge -> CD despliega `ModelVersion` -> versión nueva de la Lambda -> canary de CodeDeploy con rollback. Rollback manual = revertir el PR. Con `ModelVersion` vacío la API vuelve a cargar `@<ModelAlias>` en runtime (sin canary) |
| Cambiar el modelo servido (batch) | El mismo PR de `config/model.json`: el CD pasa `ModelVersion` al stack batch -> env `MODEL_VERSION` en una nueva revisión de la task definition (el schedule la referencia con `!Ref TaskDefinition`). Sin canary (offline): la próxima ejecución usa la versión nueva. Rollback = revertir el PR. Con `ModelVersion` vacío el batch carga `@<ModelAlias>` en runtime. Verificar: output `BatchModel` del stack o `aws ecs describe-task-definition --task-definition utec-bank-attrition-prod-batch-scoring --query "taskDefinition.containerDefinitions[0].environment[?name=='MODEL_VERSION']"` |
| Canary de la API | `ONLINE_DEPLOYMENT_PREFERENCE=CodeDeployDefault.LambdaCanary10Percent5Minutes`: 10 % del tráfico 5 min; si salta `online-lambda-errors`, `api-5xx` u `online-model-high-risk` (calidad del modelo), CodeDeploy hace rollback automático. Generar tráfico durante el canary: `make traffic` ([detalle](../mlops/canary_modelo.md)) |
| Pre-calentamiento (hook `BeforeAllowTraffic`) | Antes de mover tráfico (Canary, Linear y AllAtOnce) CodeDeploy invoca `CodeDeployHook_<proyecto>-<env>-online-prewarm` (misma imagen online, `Command` = `attrition.serving.prewarm_hook.handler`). El hook lee `TargetVersion` del AppSpec e invoca **esa versión directo** con `{"warmup": true}` (fuera del alias: no cuenta en las alarmas) hasta que `PrewarmConcurrency` (3) entornos tienen el modelo cargado; si no lo logra en `PrewarmTimeoutSeconds` (480 s) reporta `Failed` y el deployment falla **sin tráfico**. En deployments de rollback responde `Succeeded` sin calentar. Verificar: CodeDeploy > deployment > evento `BeforeAllowTraffic` Succeeded; logs en `/aws/lambda/CodeDeployHook_utec-bank-attrition-prod-online-prewarm`. Motivo: [incidente 08/12/2026](../incidentes/2026-12-08-rollback-cold-start.md) |
| Ajustar la compuerta de calidad | `max_high_risk_rate` / `min_predictions` en `config/model.json` (PR) -> parámetros `MaxHighRiskRate` / `MinPredictions` del stack online |
| Logs | CloudWatch: `/utec-bank-attrition/prod/batch`, `/aws/lambda/utec-bank-attrition-prod-online`, `/utec-bank-attrition/prod/api-access`, `/utec-bank-attrition/prod/mlflow` |
| Acceso a la EC2 de MLflow | SSM Session Manager (sin SSH ni key pair): `aws ssm start-session --target <InstanceId>` |

Alarmas (todas van al topic SNS -> email): `psi-drift` (max_psi > 0.25, bonus B3), `batch-task-failures`,
`scheduler-target-errors`, `api-5xx`, `api-latency-p95`, `online-lambda-errors`, `online-lambda-throttles`,
`online-model-high-risk`, `mlflow-status-check`, y el presupuesto mensual (80 % real, 100 % proyectado).

Alarmas del stack online (prefijo `utec-bank-attrition-prod-`):

| Alarma | Métrica | Condición | Rollback del canary |
|---|---|---|---|
| `api-5xx` | `AWS/ApiGateway 5xx` (ApiId, Stage) | Sum >= 3 en 2 de 5 min | Sí |
| `online-lambda-errors` | `AWS/Lambda Errors` (alias `live`) | Sum >= 1 en 1 de 2 min | Sí |
| `online-model-high-risk` | `UTEC/BankAttrition/Online HighRisk` (EMF, dimensión `ModelVersion=<ModelVersion>`) | `IF(SampleCount >= MinPredictions, Average, 0) > MaxHighRiskRate` en 2 de 2 min (`notBreaching` sin datos). Solo existe si `ModelVersion` no está vacío | Sí |
| `api-latency-p95` | `AWS/ApiGateway Latency` p95 | > `LatencyP95ThresholdMs` en 2 de 3 periodos de 5 min | No (solo SNS) |
| `online-lambda-throttles` | `AWS/Lambda Throttles` | Sum >= 5 en 5 min | No (solo SNS) |

---

## 6. Demo: subir y bajar para ahorrar

**Antes de la demo (≈10 min)**
```bash
make deploy-mlflow                  # restaura la BD desde s3://<bucket>/mlflow-backups/ (si existe)
# actualizar el secret MLFLOW_TRACKING_URI si cambió la EIP y las credenciales (el secreto se regenera)
# Actions > CD > Run workflow  (o make deploy-batch / deploy-online)
make smoke-test
```

**Después de la demo**
```bash
make teardown        # online -> batch -> feature-store -> mlflow (pide escribir "borrar")
```
`base` puede quedarse (casi sin costo: S3 + ECR + SNS). Alternativa intermedia: `make mlflow-stop`
(la EC2 deja de cobrar cómputo; EBS y EIP siguen cobrando) y `BATCH_SCHEDULE_STATE=DISABLED`.

> Al recrear `mlflow` cambian la EIP (nuevo `TrackingUri`) y la contraseña (nuevo secreto): actualizar
> los secrets de GitHub. Batch y online los toman del stack por `ImportValue`, por eso hay que
> desplegar `mlflow` **antes** que `batch`/`online` y eliminarlo **después**.

---

## 7. Costo mensual estimado (us-east-1, precios on-demand de referencia)

| Componente | Supuesto | 24/7 | Solo demo |
|---|---|---|---|
| EC2 MLflow t3.small | 730 h vs ~20 h | 15.20 | 0.42 |
| EBS gp3 20 GB | | 1.60 | 1.60 (o 0 si se borra el stack) |
| IPv4 pública / EIP | 0.005 USD/h | 3.65 | ~0.10 si se borra el stack |
| ECS Fargate batch | 1 vCPU, 2 GB, ~15 min/mes | 0.02 | 0.02 |
| Lambda | 2 GB, ~5 k invocaciones x 1 s | ~0.17 (free tier: 0) | ~0 |
| API Gateway HTTP API | 1 USD / millón | ~0.01 | ~0 |
| S3 | < 2 GB + requests | 0.05 | 0.05 |
| ECR | 2 repos, ~3 GB retenidos | 0.30 | 0.30 |
| CloudWatch | ~10 alarmas, logs < 1 GB, 3 métricas custom | 1.50 | 0.50 |
| Secrets Manager | 1 secreto | 0.40 | ~0.05 |
| SNS / Budgets / CodeDeploy (Lambda) / EventBridge Scheduler | | 0 | 0 |
| **Total aprox.** | | **≈ 23 USD** | **≈ 3 USD** |

El Budget (`MonthlyBudgetUSD`, default 20) avisa al 80 % real y al 100 % proyectado. Evitado a
propósito: NAT Gateway, ALB, RDS, SageMaker endpoints y Container Insights.

---

## 8. Limpieza total (orden inverso)

1. `make teardown-all` (online -> batch -> feature-store -> mlflow -> base). Los repos ECR se vacían
   solos (`EmptyOnDelete`).
2. El bucket S3 queda por `DeletionPolicy: Retain` (protege datos). Para borrarlo: consola S3 >
   *Empty* (incluye versiones) y luego `aws s3 rb s3://<bucket>`.
3. Log groups creados por servicios fuera de los stacks (si aparecen): borrarlos en CloudWatch.
4. Verificar en *Billing > Bills* al día siguiente que no queden recursos con costo.

---

## 9. Alternativa: SageMaker managed MLflow

En lugar de `mlflow.yaml` se puede crear un **SageMaker MLflow Tracking Server**
(`AWS::SageMaker::MlflowTrackingServer`, tamaño `Small`). Ventajas: sin servidor que administrar,
autenticación IAM (SigV4) en lugar de basic-auth, alta disponibilidad. Desventajas: costo fijo
mayor (~0.60 USD/h en tamaño Small, unos 430 USD/mes si queda encendido; solo conviene encenderlo
durante la demo) y el cliente necesita el plugin `sagemaker-mlflow` con `MLFLOW_TRACKING_URI=<ARN del tracking server>`.
Para usarlo: pasar `MlflowTrackingUri=<arn>` y un `MlflowAuthSecretArn` vacío/alternativo a los
stacks batch/online y dar a sus roles `sagemaker-mlflow:*` sobre el ARN del servidor.

---

## 10. Troubleshooting

| Síntoma | Causa probable / solución |
|---|---|
| `Not authorized to perform sts:AssumeRoleWithWebIdentity` | la rama no es `master`, el job no usa el environment `production`, o `GitHubRepo` no coincide con el repo |
| Stack `mlflow` en `CREATE_FAILED` por timeout de la señal | ver `/var/log/mlflow-bootstrap.log` vía SSM o el log group `/.../mlflow`; normalmente falló el `pip install` (versión inexistente) |
| Lambda `Image manifest ... not supported` | la imagen se construyó con attestations: `provenance: false` (ya configurado en cd.yml) |
| `/predict` 503 | no hay versión con alias `champion` o MLflow no es accesible desde la Lambda (revisar `AllowedCidr`, credenciales) |
| La alarma `psi-drift` nunca cambia de estado | `PublishMetrics=true` y revisar que el namespace/métrica (`MetricsNamespace`, `DriftMetricName`) coincidan con `monitoring.cloudwatch` del config |
| `cloudformation deploy` queda esperando varios minutos | con estrategia Canary, CodeDeploy desplaza tráfico durante 5 min antes de completar |
| Deployment de CodeDeploy falla en `BeforeAllowTraffic` | la versión nueva no cargó el modelo en `PrewarmTimeoutSeconds` (MLflow caído o lento, credenciales): ver logs del hook (`prewarm intento` trae el error de cada invocación) y de la Lambda online. No llegó tráfico a la versión nueva |
