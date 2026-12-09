# UTEC Bank - Predicción de fuga de clientes (MLOps de punta a punta)

[![CI](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/actions/workflows/ci.yml)
[![Train](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/actions/workflows/train.yml/badge.svg)](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/actions/workflows/train.yml)
[![CD](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/actions/workflows/cd.yml/badge.svg?branch=master)](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/actions/workflows/cd.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)

Trabajo Integrador del curso **MLOps - UTEC Posgrado**. Modelo que predice qué clientes del
segmento personas de UTEC Bank tienen mayor probabilidad de **fugar en los próximos 6 meses**,
desplegado con inferencia **batch programada** (campañas mensuales de retención) e inferencia
**online** (contact center), con trazabilidad completa en MLflow, CI/CD en GitHub Actions,
infraestructura como código en AWS y monitoreo de drift.

| Documento | Contenido |
|---|---|
| [`docs/informe/informe_tecnico.md`](docs/informe/informe_tecnico.md) | Informe técnico (8 secciones + anexo de evidencias; PDF en `docs/informe/informe_tecnico.pdf`) |
| [`docs/architecture/architecture.md`](docs/architecture/architecture.md) | Diagrama de arquitectura y secuencias |
| [`docs/monitoring/PLAN_MONITOREO.md`](docs/monitoring/PLAN_MONITOREO.md) | Data drift, simulación y plan de model/concept drift |
| [`docs/infra/DEPLOY.md`](docs/infra/DEPLOY.md) / [`SECURITY.md`](docs/infra/SECURITY.md) | Runbook de despliegue AWS, costos, seguridad |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) | Contrato del CLI, variables de entorno, diseño del paquete |
| [`docs/demo/GUION_DEMO.md`](docs/demo/GUION_DEMO.md) | Guion de la demo (20 min) |
| [`docs/EVIDENCIAS.md`](docs/EVIDENCIAS.md) / [`docs/AUTOEVALUACION.md`](docs/AUTOEVALUACION.md) | Checklist de evidencias por criterio y autoevaluación |
| [`docs/SETUP_GITHUB.md`](docs/SETUP_GITHUB.md) / [`CONTRIBUTING.md`](CONTRIBUTING.md) | Creación del repo, trunk-based, protección de `master`, Conventional Commits |
| [`docs/infra/GITHUB_APP.md`](docs/infra/GITHUB_APP.md) | GitHub App `attrition-bot[bot]` (agente de IA que abre PRs) |

---

## 1. Problema

La tasa de fuga del segmento personas aumentó en el último año (15.5 % de los clientes de la
base histórica fugó en los 6 meses siguientes). El negocio consume el modelo de dos formas:

- **Campañas mensuales (batch):** el día 1 de cada mes el área de retención recibe en S3 la lista
  de clientes ordenada por probabilidad de fuga, con decil, segmento de riesgo, oferta sugerida y
  versión del modelo.
- **Atención en canales (online):** el sistema del asesor consulta en tiempo real la probabilidad
  de fuga de un cliente para decidir si ofrecerle una propuesta de retención.

**Resultados del último entrenamiento (protocolo train/valid/test 60/20/20, sin DICTAMEN:
`lightgbm_optuna` elegido por AUC en valid = 0.838 y calibrado con Platt sobre valid; el test de
11 200 clientes se evalúa una sola vez). Desde el 08/12/2026 la API online sirve `bank-attrition`
v2 (este modelo, entrenado en AWS con `train.yml`; mismas métricas que la corrida local), fijada en
`config/model.json` y promovida por canary (deployment `d-XRDOSCY8N`, ver
[`docs/evidencias/README.md`](docs/evidencias/README.md)); reemplazó a la v1 = HistGradientBoosting
con DICTAMEN (AUC test 0.840). Desde el PR #39 el batch también lee la versión de `config/model.json` (`MODEL_VERSION=2`): batch y API sirven la misma v2:**

| AUC | Gini | KS | Lift top 10 % | Captura top 10 % | Captura top 20 % | Precisión top 20 % | ECE |
|---|---|---|---|---|---|---|---|
| **0.839** | 0.678 | 0.514 | 4.06 | **40.6 %** | **59.9 %** | 0.463 | 0.009 |

Se excluye DICTAMEN siguiendo la guía: es el resultado del requerimiento y puede no estar
disponible al momento de puntuar (riesgo de fuga). Costo: AUC test 0.8394 -> 0.8391.

Contactando al 20 % de clientes con mayor score se alcanza el 60 % de las fugas (3 veces más
eficiente que al azar). Detalle y comparación de 5 modelos en el [informe](docs/informe/informe_tecnico.md#4-modelado).

## 2. Arquitectura

```mermaid
flowchart LR
    DEV["rama corta / bot/*"] -->|"PR a master"| CI["GitHub Actions CI<br/>ruff + pytest + cfn-lint"]
    CI -->|merge master| CD["CD: ECR + CloudFormation<br/>+ smoke test"]
    DISP["dispatch / cron"] --> TR["train.yml"]
    TR -->|runs, métricas, artefactos| MLF["MLflow Tracking<br/>(EC2 + S3)"]
    TR -->|"@challenger (compuerta)"| REG["MLflow Model Registry"]
    RAW[("S3 raw/yyyymm")] --> TR
    SCH["EventBridge Scheduler<br/>día 1, 06:00 Lima"] --> ECS["ECS Fargate<br/>score-batch + drift"]
    CD --> ECS
    CD --> LMB
    RAW --> ECS
    REG -->|"models:/bank-attrition/2<br/>(config/model.json)"| ECS
    ECS --> OUT[("S3 scores/ + monitoring/")]
    ECS -->|max_psi| CW["CloudWatch alarmas"] --> SNS["SNS email"]
    APIGW["API Gateway HTTP API"] --> LMB["Lambda (contenedor)<br/>FastAPI, prewarm + canary"]
    REG -->|"models:/bank-attrition/2"| LMB
    FS["SageMaker Feature Store<br/>(opcional)"] -.-> TR
```

Diagrama completo (GitHub, MLflow, S3, Feature Store, ECR, ECS, Lambda, CloudWatch/SNS,
Budgets, disparadores PR/merge/schedule) y diagramas de secuencia en
[`docs/architecture/architecture.md`](docs/architecture/architecture.md).

## 3. Requisitos y configuración

| Herramienta | Versión | Uso |
|---|---|---|
| Python | 3.12 (>= 3.11) | paquete `attrition` |
| [uv](https://docs.astral.sh/uv/) o pip | - | entorno virtual |
| Docker + Compose | 24+ | imágenes y entorno local sin AWS (opcional) |
| AWS CLI v2 + cuenta AWS personal | - | despliegue (opcional para correr local) |

```bash
git clone https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2.git && cd mlops-bank-attrition-grupo-2
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"            # o: make setup   (pip clásico)
cp .env.example .env                   # variables locales (nunca se versiona)
```

**Datos** (no se versionan): descargar de Kaggle *Bank Attrition Detection* y copiar a
`data/raw/202408/` (`train_clientes_sample.csv`, `train_requerimientos_sample.csv`,
`oot_clientes_sample.csv`, `oot_requerimientos_sample.csv`, `diccionario_datos.xlsx`).

**Configuración:** todos los parámetros (rutas, semillas, hiperparámetros, umbrales de
compuerta, PSI, segmentos, ofertas) están en [`config/config.yaml`](config/config.yaml). Las
variables de entorno sobreescriben lo necesario por entorno:

| Variable | Sobreescribe | Ejemplo |
|---|---|---|
| `ATTRITION_CONFIG` | ruta del YAML | `/app/config/config.yaml` |
| `MLFLOW_TRACKING_URI` (+ `MLFLOW_TRACKING_USERNAME/PASSWORD`) | `mlflow.tracking_uri` | `http://<eip>:5000` |
| `DATA_SOURCE` / `SCORING_OUTPUT` / `DATA_BUCKET` | origen de datos / destino de salidas | `s3` / `s3` / `utec-bank-attrition-data-...` |
| `MODEL_NAME` / `MODEL_ALIAS` | modelo y alias de respaldo de batch y API (solo si `MODEL_VERSION` está vacío) | `bank-attrition` / `champion` |
| `MODEL_VERSION` | versión fija que cargan la API **y el batch** (`models:/<name>/<version>`); vacío = usa `MODEL_ALIAS`. En AWS la inyecta el CD desde `config/model.json` en la Lambda y en la task definition del batch | `2` |
| `CLOUDWATCH_METRICS_ENABLED` / `CLOUDWATCH_NAMESPACE` | publicación de métricas de drift | `true` / `UTEC/BankAttrition` |
| `PREDICTION_METRICS_ENABLED` / `PREDICTION_METRICS_NAMESPACE` | métricas EMF por predicción de la API (compuerta del canary); por defecto solo en Lambda | `true` / `UTEC/BankAttrition/Online` |
| `FEATURE_STORE_ENABLED` / `FEATURE_GROUP_NAME` / `FEATURE_STORE_ROLE_ARN` | SageMaker Feature Store | `true` / ... |
| `AWS_REGION`, `LOG_LEVEL`, `TRAIN_PERIOD` | región, logs, periodo de train | `us-east-1`, `INFO`, `202408` |

Lista completa en [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md#variables-de-entorno).

## 4. Cómo ejecutar cada pipeline

### 4.1 Local (sin AWS; MLflow en `sqlite:///mlflow.db`)

```bash
make lint test                                     # ruff + shellcheck, pytest (186 tests, 95 % cobertura)
attrition train --tune                             # 4 modelos + Optuna, registro @challenger y promoción @champion
attrition promote                                  # re-evaluar challenger vs champion (compuerta)
attrition score-batch --period 202408              # scores + drift -> outputs/scores, outputs/monitoring
attrition drift --period 202408                    # solo el reporte de drift (PSI)
attrition simulate-drift -p 202408 -s all          # simulación de data/concept drift (bonus B3)
attrition serve --port 8000                        # API local; luego ./examples/invoke.sh
mlflow ui --backend-store-uri sqlite:///mlflow.db  # UI en http://localhost:5000
```

Entorno local con contenedores (S3 compatible + MLflow server + API, mismo código que AWS):

```bash
make compose-up                                    # SeaweedFS :8333, MLflow :5000, API :8080
MLFLOW_TRACKING_URI=http://localhost:5000 attrition train
make compose-batch PERIOD=202408                   # contenedor batch (ver docs/demo/GUION_DEMO.md)
```

### 4.2 AWS (resumen; runbook completo en [`docs/infra/DEPLOY.md`](docs/infra/DEPLOY.md))

| Pipeline | Cómo se ejecuta | Resultado |
|---|---|---|
| Infraestructura | `make deploy-base deploy-mlflow` (una vez; parámetros en `infra/parameters/*.json`, a partir de los `*.example.json`) | Bucket S3, ECR, SNS, Budget, rol OIDC, MLflow server |
| Datos | `DATA_BUCKET=<bucket> attrition upload-raw --period 202408` | `s3://<bucket>/raw/202408/` |
| CI | Abrir un PR hacia `master` (y en cada push a `master`) | `ci.yml`: lint + tests + IaC lint + docker build (check `ci-ok`) |
| Entrenamiento | Actions > **Train** > *Run workflow* (`period`, `run_optuna`, `promote`) o cron mensual (`RETRAIN_ENABLED=true`) | Runs en MLflow, versión `@challenger`, promoción `@champion` si pasa la compuerta |
| CD | Merge a `master` (o *Run workflow*) | Imágenes en ECR (tag = SHA), stacks `batch` y `online`, smoke test |
| Release | Merge a `master` -> `release-please.yml` (PR `chore: release x.y.z`) | Tag SemVer `vX.Y.Z`, GitHub Release, `CHANGELOG.md` |
| Batch | Automático: EventBridge Scheduler día 1 06:00 (America/Lima). Manual: comando `RunTaskCommand` (output del stack batch) | `s3://<bucket>/scores/<yyyymm>/`, `monitoring/<yyyymm>/`, logs en CloudWatch |
| Online | API Gateway -> Lambda (URL = output `ApiUrl`) | `/health`, `/model-info`, `/predict` |
| Promover modelo (API + batch) | PR que edita `config/model.json` (`"version"`) -> merge -> CD | API: nueva versión de la Lambda + hook de pre-calentamiento + canary 10 % / 10 min con rollback automático (errores, 5XX y **calidad del modelo**). Batch: nueva revisión de la task definition con `MODEL_VERSION`; la próxima ejecución usa esa versión |

**Cómo promover un modelo.** La versión servida en producción se fija en
[`config/model.json`](config/model.json) (fuente única de verdad), no en el alias del registry. Un
solo PR cambia **la API online (con canary) y el batch** (próxima ejecución programada o manual):

1. Entrenar/promover en MLflow como siempre (`attrition train` / `attrition promote`) y anotar la
   versión nueva (p. ej. `2`).
2. Abrir un PR que cambie `"version": "1"` por `"version": "2"` en `config/model.json`; CI valida y
   el equipo revisa.
3. Al mergear, `cd.yml` despliega el stack online con `ModelVersion=2`: se publica una versión nueva
   de la Lambda; el hook `BeforeAllowTraffic` la pre-calienta (sin tráfico de usuarios) y luego
   CodeDeploy hace el canary (10 % por 10 min en producción, variable `ONLINE_DEPLOYMENT_PREFERENCE`;
   5 min por defecto) con rollback automático por alarmas.
   `/health` (`model_target`, `model_version`) y `/predict` (`version_modelo`) muestran qué versión
   respondió. Rollback = revertir el PR.
   En el mismo deploy el stack batch recibe `ModelVersion=2` (env `MODEL_VERSION` de la task
   definition, nueva revisión a la que apunta el schedule). El batch **no tiene canary**: es offline,
   la próxima ejecución simplemente puntúa con la versión nueva; rollback = revertir el PR (la
   ejecución siguiente vuelve a la versión anterior). Los scores (`version_modelo`, `run_id`), el
   reporte de drift (`model_version`, `model_uri`, `reference_run_id`), los tags de MLflow y la
   métrica `max_psi` con dimensión `ModelVersion` muestran qué versión puntuó; la referencia de drift
   es la del run de entrenamiento de esa misma versión.
4. Durante el canary, generar tráfico para que la compuerta de calidad tenga datos y se vea el
   reparto: `make traffic` (1500 requests en 5 min con clientes reales del OOT, ajustable con
   `TRAFFIC_MINUTES=10` para el canary de 10 min, o `make traffic-live`; `DRY_RUN=1` solo
   muestra el plan). Imprime cuántas respuestas dio cada `version_modelo` y su tasa de "alto".

**Compuerta de calidad del canary.** Un modelo que responde `200` pero predice mal no lo detectan
las alarmas de errores/5XX. Por eso la API emite por cada predicción una métrica EMF
(`UTEC/BankAttrition/Online`, `HighRisk` = 1 si el segmento es `alto` (prob >= 0.35), dimensión
`ModelVersion`) y el stack online crea la alarma `online-model-high-risk`, conectada a CodeDeploy:
si **la versión nueva** clasifica como "alto" más del umbral durante 2 minutos seguidos (con al
menos `min_predictions` predicciones por minuto), CodeDeploy detiene el canary y hace rollback.
El umbral vive junto a la versión en [`config/model.json`](config/model.json):

| Campo | Valor | Cómo se calculó |
|---|---|---|
| `max_high_risk_rate` | `0.23` | baseline del modelo v2 = **13.1 %** de "alto" en el OOT 202408 (13.0 % en el test) × 1.75 -> 0.23 (tope 0.95; PR #37). Con la v1 era 12.49 % × 1.75 -> 0.22 |
| `min_predictions` | `30` | mínimo de predicciones/min de la versión nueva para que la alarma pueda disparar (con 10 % de canary ≈ 5 req/s totales, lo que genera `make traffic`) |

Al promover un modelo cuyo comportamiento esperado cambia, recalcular el baseline y ajustar el
umbral en el mismo PR. Explicación con diagrama: [`docs/mlops/canary_modelo.md`](docs/mlops/canary_modelo.md).

Batch y API leen la misma versión de `config/model.json`; el alias (`MODEL_ALIAS`, `@champion`) solo se usa si `MODEL_VERSION` está vacío (p. ej. en local).

**Apagar:** `make teardown` (conserva base y datos): sin costo de cómputo.

## 5. Cómo invocar el endpoint

```bash
export API_URL=https://<api-id>.execute-api.us-east-1.amazonaws.com   # o http://localhost:8000
curl -s "$API_URL/health"
curl -s "$API_URL/model-info"
curl -s -X POST "$API_URL/predict" -H "Content-Type: application/json" \
     -H "X-Request-ID: demo-0001" --data-binary @examples/request.json
# o: API_URL=$API_URL ./examples/invoke.sh   |   API_URL=$API_URL ./scripts/smoke_test.sh
```

**Request** ([`examples/request.json`](examples/request.json), resumido): datos del cliente
(mismas columnas que `oot_clientes_sample.csv`) y, opcionalmente, sus requerimientos.

```json
{
  "cliente": {
    "ID_CORRELATIVO": 31419, "CODMES": 202408, "FLG_BANCARIZADO": 0,
    "RANG_INGRESO": "Rang_ingreso_04", "FLAG_LIMA_PROVINCIA": "Lima", "EDAD": 28.0,
    "ANTIGUEDAD": 3.0, "RANG_SDO_PASIVO_MENOS0": "Cero", "FLG_NOMINA": 0,
    "RANG_NRO_PRODUCTOS_MENOS0": "Rango_02",
    "SDO_ACTIVO_MENOS0": 0, "...": "... series _MENOS0.._MENOS5 de SDO_ACTIVO, FLG_SEGURO, NRO_ACCES_CANAL1/2/3, NRO_ENTID_SSFF, FLG_SDO_OTSSFF"
  },
  "requerimientos": [
    {"ID_CORRELATIVO": 31419, "TIPO_REQUERIMIENTO2": "Reclamo", "DICTAMEN": "NO PROCEDE",
     "CODMES": 202404, "PRODUCTO_SERVICIO_2": "Producto 21", "SUBMOTIVO_2": "Submotivo 40"}
  ]
}
```

**Response 200** (respuesta real del endpoint desplegado en AWS, modelo `bank-attrition` v1 `@champion`, 02/12/2026; `request_id` es el header `X-Request-ID` enviado; desde el 08/12/2026 `version_modelo` es `"2"`):

```json
{
  "id_cliente": 31419,
  "probabilidad_fuga": 0.547646,
  "segmento_riesgo": "alto",
  "oferta_retencion_sugerida": "Atencion preferente: ejecutivo dedicado y resolucion prioritaria de reclamos",
  "regla_oferta": "atencion_preferente",
  "version_modelo": "1",
  "model_alias": "champion",
  "request_id": "demo-0001"
}
```

**Errores:** entrada inválida -> `422` con la lista de campos y motivos, p.ej.
`{"detail": "Entrada invalida", "errors": [{"loc": ["body","cliente","EDAD"], "msg": "Input should be greater than or equal to 18", ...}]}`;
modelo no disponible -> `503`. `GET /model-info` devuelve nombre, alias, versión, `run_id` y
número de features del modelo cargado.

## 6. Estructura del repositorio

```
.
├── .github/
│   ├── workflows/            # ci.yml (PR/master), train.yml, cd.yml (merge a master),
│   │                         # release-please.yml, pr-title.yml, pr-label.yml
│   ├── actions/              # composite action setup-python-project
│   ├── CODEOWNERS, pull_request_template.md, dependabot.yml, ISSUE_TEMPLATE/
├── config/config.yaml        # parámetros del pipeline (sin valores sensibles)
├── docker/                   # batch.Dockerfile (ECS), online.Dockerfile (Lambda), mlflow.Dockerfile (local)
├── docker-compose.yml        # entorno local: S3 compatible + MLflow + API (+ batch)
├── docs/                     # informe, arquitectura, monitoreo, demo, infra, evidencias
├── examples/                 # request.json, response.json, invoke.sh
├── infra/
│   ├── cloudformation/       # base, mlflow, batch, online, sagemaker-feature-store
│   └── parameters/           # *.example.json (los *.json reales están en .gitignore)
├── notebooks/                # solo exploración (opcional)
├── scripts/                  # entrypoint batch, smoke test, upload, teardown, utilidades
├── src/attrition/            # data, features, preprocessing, models, train, tuning, metrics,
│   │                         # registry, batch, monitoring, simulation, feature_store, offers, cli
│   └── serving/              # FastAPI app, schemas pydantic, handler Lambda (Mangum)
├── tests/                    # pytest (unitarios + integración local sin AWS)
├── Makefile, pyproject.toml, requirements.txt, requirements-dev.txt, conda.yaml
├── CONTRIBUTING.md, CHANGELOG.md, .gitignore, .dockerignore, .env.example
└── README.md
```

## 7. Mapeo de requerimientos (R1-R10)

| Req. | Qué pide | Dónde está implementado |
|---|---|---|
| **R1** Git / GitHub | Repo desde plantilla, modelo de ramas (se pidió gitflow; se usa **trunk-based**, ver §8), PRs revisados, protección de ramas, `.gitignore` | [`CONTRIBUTING.md`](CONTRIBUTING.md), [`docs/SETUP_GITHUB.md`](docs/SETUP_GITHUB.md), `release-please.yml`, `pr-title.yml`, `.github/CODEOWNERS`, `.github/pull_request_template.md`, [`.gitignore`](.gitignore) (datos, modelos, venv, credenciales, `infra/parameters/*.json`) |
| **R2** Pipeline de entrenamiento | Scripts modulares en `src/`, >= 3 modelos, selección explícita, scoring OOT, métricas de negocio, parámetros en config | `src/attrition/{data,features,preprocessing,models,train,metrics}.py`, `attrition train`, `config/config.yaml` (secciones `models`, `selection`, `evaluation`) |
| R2-bonus Optuna | Runs anidados con mejora medida | `src/attrition/tuning.py`, `attrition train --tune` (CV AUC sobre train 0.8316 -> 0.8333, valid 0.8361 -> 0.8378; la selección del modelo se hace en valid y el test se evalúa una sola vez) |
| **R3** Datos / Feature Store | S3 `raw/<yyyymm>/`, versión de datos en cada run, Feature Store opcional | `attrition upload-raw`, `src/attrition/data.py` (SHA-256 + `data_version` en MLflow), `src/attrition/feature_store.py`, `attrition publish-features`, `infra/cloudformation/sagemaker-feature-store.yaml` |
| **R4** MLflow tracking | Servidor remoto, experimentos/runs, params, métricas train/test/OOT, artefactos, tags, autolog | `infra/cloudformation/mlflow.yaml`, `src/attrition/tracking.py`, `src/attrition/train.py` (ROC, KS, gain/lift, matriz de confusión, importancia, tags `git_commit`/`data_version`/autor) |
| **R5** Modelos / Registry | Entorno + signature + input example, aliases champion/challenger, criterio de validación, carga por alias | `src/attrition/train.py` (`log_model`), `src/attrition/registry.py` (compuerta, `promote`, `load_model_by_alias`), `attrition promote` |
| **R6** CI/CD | CI en PR con pytest, train por dispatch, CD a AWS en merge a master, secretos | [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`train.yml`](.github/workflows/train.yml), [`cd.yml`](.github/workflows/cd.yml), OIDC (`base.yaml`), `docs/infra/DEPLOY.md` §4 |
| **R7** Batch en AWS | Lee S3, carga por alias, escribe id/prob/decil/segmento/fecha/versión, programado, logs | `src/attrition/batch.py`, `docker/batch.Dockerfile`, `scripts/batch_entrypoint.sh`, `infra/cloudformation/batch.yaml` (ECS Fargate + EventBridge Scheduler + CloudWatch Logs) |
| **R8** Online en AWS | Endpoint REST, JSON, versión del modelo, validación y errores claros | `src/attrition/serving/{app,schemas,lambda_handler}.py`, `docker/online.Dockerfile`, `infra/cloudformation/online.yaml` (API Gateway + Lambda + canary), `examples/` |
| **R9** Monitoreo | PSI por variable y score con semáforo, reporte en S3/MLflow, plan de model/concept drift | `src/attrition/monitoring.py`, paso de drift en `score-batch`, [`docs/monitoring/PLAN_MONITOREO.md`](docs/monitoring/PLAN_MONITOREO.md) |
| R9-bonus | Alertas CloudWatch + SNS, simulación de drift, reentrenamiento continuo champion/challenger | Alarma `psi-drift` en `batch.yaml`, `src/attrition/simulation.py` (`attrition simulate-drift`), cron + job `promote` en `train.yml` |
| **R10** Arquitectura y docs | Diagrama con AWS, GitHub, MLflow, Feature Store, flujos y disparadores; README | [`docs/architecture/architecture.md`](docs/architecture/architecture.md), este README |
| Costos y seguridad | Budgets, apagar recursos, sin credenciales en el repo | `base.yaml` (AWS Budgets), `make teardown`, `make mlflow-stop`, [`docs/infra/SECURITY.md`](docs/infra/SECURITY.md) |

## 8. Flujo de trabajo: trunk-based (en lugar de gitflow)

Los lineamientos (R1) piden gitflow; el proyecto migró a **trunk-based development**, justificado
por su naturaleza de entrega continua: un único trunk `master` siempre desplegable, ramas de vida
corta (horas) integradas por PR con *squash merge* y CI obligatorio, despliegue continuo con
`cd.yml` en cada merge y versiones **SemVer** automáticas con release-please a partir de
Conventional Commits. Se elimina el costo de sincronizar `develop`/`release/*`/`hotfix/*` sin
perder revisión ni trazabilidad (cada versión es un tag `vX.Y.Z` con su changelog). Detalle en
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## 9. Equipo

| Integrante | GitHub | Rol | Responsabilidad |
|---|---|---|---|
| Max Houston Ramirez Martel | `@soyHouston256` | Data Scientist y DevOps Engineer | Responsable técnico: revisa, aprueba y mergea todos los PRs |
| Alexander Rodríguez Carreño | `@alexrc1025` | Contribuidor (ML) | PR #28: split train/valid/test, calibración y métricas top 20 % |

> El equipo original fue de 4 integrantes; 2 no participaron (ver comunicación con docentes).

### Agente de IA: attrition-bot[bot] (automatización, no integrante)

Una GitHub App ([`docs/infra/GITHUB_APP.md`](docs/infra/GITHUB_APP.md)) que abre PRs con tres
personalidades. **No son integrantes del equipo**: no aprueban ni mergean; cada PR del bot lo
revisa y aprueba el responsable técnico.

| Personalidad | Área | Ramas | Título de PR | Etiqueta |
|---|---|---|---|---|
| `data` | Data Engineering | `bot/data/...` | `feat(data): ...` | `agent:data` |
| `ml` | ML Engineering | `bot/ml/...` | `feat(ml): ...` | `agent:ml` |
| `mlops` | MLOps | `bot/mlops/...` | `feat(mlops): ...` | `agent:mlops` |

## 10. Uso de IA (declaración)

- **Claude Code (Anthropic)** se usó como asistente para código, infraestructura como código,
  tests y documentación. Todo el código fue revisado, integrado y es defendido por el autor.
- **attrition-bot[bot]** abre PRs automatizados; la revisión y el merge son siempre humanos.

Declaración completa en el [informe](docs/informe/informe_tecnico.md#equipo-agente-de-ia-y-declaración-de-uso-de-ia).
