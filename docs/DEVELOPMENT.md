# Desarrollo - paquete `attrition`

Paquete Python (src layout) del Trabajo Integrador MLOps UTEC: prediccion de fuga de clientes
(ATTRITION) de UTEC Bank. Incluye pipeline de entrenamiento, registro MLflow con
champion/challenger, scoring batch, API online (FastAPI / Lambda) y monitoreo de drift (PSI).

## 1. Setup

```bash
# Python 3.12 (>=3.11). Con uv:
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate

# o con pip clasico (versiones fijadas):
pip install -r requirements-dev.txt && pip install --no-deps -e .

cp .env.example .env   # opcional
```

Datos crudos (no versionados, `data/` esta en `.gitignore`):

```
data/raw/202408/train_clientes_sample.csv
data/raw/202408/train_requerimientos_sample.csv
data/raw/202408/oot_clientes_sample.csv
data/raw/202408/oot_requerimientos_sample.csv
data/raw/202408/diccionario_datos.xlsx
```

## 2. Comandos (flujo local completo)

```bash
ruff check . && pytest                         # lint + tests (+ cobertura)
attrition train                                # entrena, registra v(N) @challenger, promueve @champion si pasa
attrition train --tune                         # idem + Optuna (nested runs)
attrition promote                              # re-evalua challenger vs champion
attrition score-batch --period 202408          # scores + drift (outputs/ o S3)
attrition drift --period 202408                # solo drift
attrition simulate-drift -p 202408 -s all      # SIMULACION de data/concept drift (bonus B3)
attrition serve --port 8000                    # API (uvicorn attrition.serving.app:app)
./examples/invoke.sh                           # curl /health, /model-info, /predict
mlflow ui --backend-store-uri sqlite:///mlflow.db   # UI local
```

Por defecto MLflow usa `sqlite:///mlflow.db` y artefactos en `./mlruns/` (ambos gitignored).

## 3. Contrato CLI

Opciones globales: `--config/-c PATH` (o `ATTRITION_CONFIG`), `--log-level` (o `LOG_LEVEL`).
Todas las salidas por stdout son JSON; los logs son JSON por linea (CloudWatch friendly).

| Comando | Flags | Efecto | Exit |
|---|---|---|---|
| `upload-raw` | `--period/-p` (req), `--local-dir`, `--bucket` (o `DATA_BUCKET`) | Sube los archivos de `data.files` + `extra_upload_files` a `s3://<bucket>/raw/<period>/` | 0; !=0 si falta bucket |
| `train` | `--tune/--no-tune` (default config `tuning.enabled`), `--register/--no-register`, `--summary-path` (default `outputs/train_summary.json`), `--period/-p YYYYMM` (o `TRAIN_PERIOD`; default `data.train_period`), `--auto-promote/--no-auto-promote` (default `registry.auto_promote`) | Run padre + hijos por modelo, seleccion, OOT stats, registro `@challenger`, promocion `@champion` si `registry.auto_promote` | 0 |
| `promote` | `--version`, `--force` | Compuerta (auc_min, ks_min, gap) + compara vs champion en `gate.metric`; mueve alias `champion` | 0; 1 si no hay challenger |
| `score-batch` | `--period/-p` (req), `--skip-drift` | Carga `models:/<name>@<MODEL_ALIAS>`, puntua OOT del periodo, escribe scores, corre drift | 0 |
| `drift` | `--period/-p` (req) | PSI variables + score vs referencia del run del modelo | 0 |
| `simulate-drift` | `--period/-p` (req), `--scenario/-s` (`income_shift`, `digital_decline`, `complaints_spike`, `payroll_loss`, `new_customers`, `combined`, `concept_shift`, `all`), `--intensity` 0-1, `--seed`, `--publish-cloudwatch`, `--mlflow/--no-mlflow` | Perturba el OOT crudo (o las etiquetas de train en `concept_shift`), calcula PSI / caida de AUC y el criterio de reentrenamiento. Escribe en `monitoring/simulations/<period>/<scenario>/` | 0 |
| `publish-features` | `--period/-p` (req), `--dataset train\|oot`, `--dry-run` (solo esquema, sin AWS) | Ingesta a SageMaker Feature Store (crea el FeatureGroup con el esquema de `build_features`) | 0; 2 si `feature_store.enabled=false` |
| `serve` | `--host` (`HOST`, def 0.0.0.0), `--port` (`PORT`, def 8000), `--workers` | uvicorn | - |

### Variables de entorno

| Variable | Override de | Default |
|---|---|---|
| `ATTRITION_CONFIG` | ruta del YAML | `config/config.yaml` |
| `MLFLOW_TRACKING_URI` | `mlflow.tracking_uri` (tambien registry) | `sqlite:///mlflow.db` |
| `MLFLOW_EXPERIMENT_NAME` | `mlflow.experiment_name` | `bank-attrition` |
| `DATA_SOURCE` | `data.source` (`local`/`s3`) | `local` |
| `DATA_BUCKET` | `data.bucket` (raw, scores, monitoring) | - |
| `SCORING_OUTPUT` | `scoring.output` (`local`/`s3`) | `local` |
| `MODEL_NAME` | `registry.model_name` | `bank-attrition` |
| `MODEL_ALIAS` | `registry.serving_alias` (batch + API) | `champion` |
| `MODEL_VERSION` | `registry.serving_version` (solo API; vacío = usa `MODEL_ALIAS`) | vacío (en AWS: `config/model.json`) |
| `AWS_REGION` | `aws.region` | `us-east-1` |
| `CLOUDWATCH_METRICS_ENABLED` | `monitoring.cloudwatch.enabled` (`true`/`false`) | `false` |
| `CLOUDWATCH_NAMESPACE` | `monitoring.cloudwatch.namespace` | `UTEC/BankAttrition` |
| `PREDICTION_METRICS_ENABLED` | métricas EMF por `/predict` (`HighRisk`, `Probability`; `true`/`false`) | ON solo si existe `AWS_LAMBDA_FUNCTION_NAME` |
| `PREDICTION_METRICS_NAMESPACE` | namespace de esas métricas | `UTEC/BankAttrition/Online` |
| `FEATURE_STORE_ENABLED` / `FEATURE_GROUP_NAME` / `FEATURE_STORE_ROLE_ARN` | `feature_store.*` | `false` / `bank-attrition-features` / - |
| `TRAIN_PERIOD` | `train --period` | `data.train_period` |
| `GITHUB_SHA` / `GIT_COMMIT` | tag `git_commit` | `git rev-parse HEAD` o `unknown` |
| `LOG_LEVEL`, `HOST`, `PORT` | CLI | `INFO`, `0.0.0.0`, `8000` |

### Rutas de datos / salidas

| Uso | Local | S3 (`DATA_SOURCE=s3` / `SCORING_OUTPUT=s3`) |
|---|---|---|
| raw | `data/raw/<period>/<file>` | `s3://<bucket>/raw/<period>/<file>` |
| scores | `outputs/scores/<period>/scores_<period>.{csv,parquet}` | `s3://<bucket>/scores/<period>/...` |
| drift | `outputs/monitoring/<period>/drift_{summary.json,psi.csv,report.html}` | `s3://<bucket>/monitoring/<period>/...` |

S3 se accede solo con boto3 (sin s3fs): lectura `get_object` en memoria, escritura `put_object`.

## 4. API

- `GET /health` -> `{"status":"ok","model_loaded":bool}` (no carga el modelo; apto para health checks).
- `GET /model-info` -> `{model_name, model_alias, model_version, run_id, model_uri, n_features}`.
- `POST /predict` -> body `{"cliente": {...campos crudos...}, "requerimientos": [ ... ]}`.
  Ver `examples/request.json` (cliente real del OOT) y `examples/response.json` (respuesta real).
  - `cliente`: `ID_CORRELATIVO`, `CODMES` (yyyymm), `FLG_BANCARIZADO`, `RANG_SDO_PASIVO_MENOS0`,
    `RANG_NRO_PRODUCTOS_MENOS0`, `FLG_NOMINA` y las 42 series `<PREFIJO>_MENOS0..5` son obligatorios;
    `EDAD`, `ANTIGUEDAD`, `RANG_INGRESO`, `FLAG_LIMA_PROVINCIA` aceptan null. Campos extra -> 422.
  - `requerimientos` (opcional, <=500): `CODMES`, `TIPO_REQUERIMIENTO2`, `DICTAMEN` (nullable),
    `PRODUCTO_SERVICIO_2`, `SUBMOTIVO_2`, `ID_CORRELATIVO` opcional (si viene debe coincidir).
  - Respuesta: `{id_cliente, probabilidad_fuga, segmento_riesgo, oferta_retencion_sugerida,
    regla_oferta, version_modelo, model_alias, request_id}`.
  - Errores: 422 validacion (`{"detail":"Entrada invalida","errors":[...]}`), 400 error al construir
    features, 503 modelo no disponible en el registry.
  - Header `X-Request-ID` opcional (se propaga); cada request loguea `request_id` y `latency_ms`.
- Lambda: `attrition.serving.lambda_handler.handler` (Mangum, `lifespan="off"`).

## 5. Diseno (resumen)

- `features.build_features(clientes, requerimientos, ...)` es la UNICA funcion de FE y se usa en
  train, batch y API (verificado: la API devuelve la misma probabilidad que el batch para el
  mismo cliente). No aprende estado; imputacion/one-hot viven en el `Pipeline` sklearn
  (`ColumnTransformer`) que se ajusta solo con train y se registra en MLflow.
- Requerimientos: se agregan en la ventana `[mes0-5, mes0]` relativa al `CODMES` del cliente
  (los de fuera de ventana o futuros se descartan -> sin fuga de informacion).
- Anomalia de datos: el train trae `CODMES=201208`, pero sus requerimientos son 202403-202407 y
  el diccionario indica que `_MENOS0` = 202408. Se corrige con `data.codmes_aliases: {201208: 202408}`.
- Split estratificado train / valid / test = 60 / 20 / 20 (`split.valid_size`, `split.test_size`,
  seed 42). El test se separa primero con la misma semilla y fraccion que el split historico
  80/20, asi el test no cambia entre versiones del pipeline.
- Seleccion: max `valid_auc` sujeto a `train_auc - valid_auc <= selection.max_overfit_gap`.
  Optuna (si esta activo) optimiza CV solo sobre train. **El test es intocable**: no participa en
  la seleccion ni en la calibracion; se evalua una sola vez, con el modelo final.
- Calibracion (`calibration.method`, default isotonica): el modelo elegido se envuelve en
  `CalibratedClassifierCV(FrozenEstimator(pipeline))` ajustado sobre valid (no re-entrena el
  pipeline). Es necesaria porque `scoring.segments` usa umbrales ABSOLUTOS (alto >= 0.35,
  medio >= 0.15). Se registran `test_brier`/`test_ece` (calibrado) vs `test_brier_raw`/
  `test_ece_raw`, la curva `evaluation/calibration.png` y la tasa real por segmento en test
  (`test_tasa_segmento_*`, `evaluation/segments_test.csv`).
- Metricas de negocio al contactar el top `evaluation.contact_pct` = 20 %: `precision_top20`,
  `recall_top20` (= `capture_top20`), `f1_top20`, `score_cutoff_top20` y matriz de confusion
  `confusion_matrix_top.png`. Reemplazan a precision/recall/f1 con umbral 0.5, que no tenia
  sentido operativo con ~15 % de fuga.
- MLflow: un run hijo por candidato (metricas train/valid, graficos sobre valid) y un run hijo
  `final-<modelo>` con el modelo calibrado, metricas de test, `drift_reference.json` y el MLflow
  Model que se registra.
- Registro: nueva version -> `@challenger`; compuerta `auc_min`, `ks_min`, `max_overfit_gap`,
  `max_ece` (calibracion en test; versiones antiguas sin `test_ece` no se penalizan);
  promueve a `@champion` si pasa y supera al champion en `gate.metric` (+`min_improvement`).
- Referencia de drift (`monitoring/drift_reference.json`: bins por cuantiles de train, categorias,
  distribucion del score train) se guarda en el run del modelo; `score-batch`/`drift` la descargan
  usando el `run_id` de la version servida.
- Feature Store (`feature_store.py`) solo con boto3, import perezoso, apagado por defecto.

## 6. Resultados reales (corrida local, `attrition train --tune`)

> **Nota:** esta tabla corresponde al protocolo anterior (split 80/20, seleccion por CV sobre
> train, precision/recall con umbral 0.5). Con el protocolo actual (train/valid/test 60/20/20,
> calibracion, metricas top 20 %) hay que re-ejecutar `attrition train --tune` (o el workflow
> `train.yml`) y actualizar esta seccion y `docs/results/metrics_summary.json`. El test es el
> mismo conjunto de 11,200 clientes.

Datos: 56,000 clientes train (tasa de fuga 15.46%), split estratificado 80/20 (seed 42):
44,800 train / 11,200 test; 150 features; data_version `202408-e2bd96e2ac84`.
OOT 202408: 14,000 clientes (sin target). Numeros completos en `docs/results/metrics_summary.json`.

| Modelo | AUC train | AUC CV (train, 3-fold) | Gap train-CV | AUC test | Gap train-test | Gini | KS | Lift@10 | Captura@10 | Lift@20 | Captura@20 | Prec@0.5 | Recall@0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.8006 | 0.7947 ± 0.0040 | 0.0059 | 0.7965 | 0.0041 | 0.5931 | 0.4466 | 3.51 | 35.1% | 2.74 | 54.7% | 0.625 | 0.126 |
| random_forest | 0.8505 | 0.8221 ± 0.0063 | 0.0284 | 0.8244 | 0.0261 | 0.6489 | 0.4985 | 3.68 | 36.8% | 2.86 | 57.2% | 0.796 | 0.113 |
| lightgbm | 0.8639 | 0.8343 ± 0.0043 | 0.0296 | 0.8392 | 0.0247 | 0.6784 | 0.5151 | 3.95 | 39.5% | 2.98 | 59.6% | 0.675 | 0.299 |
| hist_gradient_boosting | 0.8793 | 0.8332 ± 0.0053 | 0.0461 | 0.8398 | 0.0395 | 0.6796 | 0.5156 | 4.01 | 40.1% | 3.01 | 60.2% | 0.682 | 0.312 |
| **lightgbm_optuna (seleccionado)** | 0.8857 | **0.8369 ± 0.0038** | 0.0488 | 0.8417 | 0.0440 | 0.6835 | 0.5158 | 4.05 | 40.5% | 3.02 | 60.4% | 0.688 | 0.314 |

- Criterio (corregido): max `cv_auc` con `overfit_gap_cv_auc = train_auc - cv_auc <= 0.05` ->
  `lightgbm_optuna` (CV 0.8369). El test solo se reporta y alimenta la compuerta del registry.
  Antes se elegia por `test_auc` y se reportaba ese mismo test (sesgo de seleccion, detectado en
  revision de pares). En esta corrida el elegido no cambia y las metricas de test son identicas.
- Optuna (15 trials, CV 3-fold solo en train): CV AUC 0.8343 -> 0.8369 (+0.0027). Nota: el
  `cv_auc` de `lightgbm_optuna` usa los mismos folds que optimizo Optuna, por lo que es algo
  optimista; las diferencias entre los 3 mejores (~0.003) estan dentro de la std entre folds.
- Historia del registry local: v1 (HGB) champion -> v2 (HGB, mismo AUC; con la regla actual
  un empate ya no promueve) -> **v3 (lightgbm_optuna) `@champion` y `@challenger`** (0.8417 > 0.8398).
  Nota: en una primera corrida, LightGBM con hojas grandes tuvo AUC 0.843 pero gap 0.058 y fue
  descartado por el criterio; se regularizo (num_leaves 15, min_child_samples 200).
- Batch OOT 202408 (v3): 14,000 scoreados; segmentos alto=1,785 / medio=2,926 / bajo=9,289;
  score OOT medio 0.156 (p50 0.084, p90 0.410).
- Consistencia online/batch: el cliente 31419 de `examples/request.json` obtiene 0.491248 en
  la API y en `scores_202408.csv`.

Drift (OOT 202408 vs train): estado global **estable**; 150/150 variables estables;
PSI del score = 0.00059. Top PSI:

| Variable | PSI | Estado |
|---|---|---|
| NRO_ACCES_TOTAL_mean | 0.00137 | estable |
| RANG_SDO_PASIVO_MENOS0 | 0.00126 | estable |
| NRO_ACCES_TOTAL_last_vs_mean | 0.00097 | estable |
| NRO_ACCES_CANAL3_std | 0.00087 | estable |
| NRO_ACCES_TOTAL_std | 0.00087 | estable |
| NRO_ACCES_CANAL3_mean | 0.00084 | estable |
| NRO_ACCES_CANAL3_max | 0.00079 | estable |
| EDAD | 0.00078 | estable |
| NRO_ENTID_SSFF_mean | 0.00073 | estable |
| NRO_ACCES_TOTAL_max | 0.00072 | estable |

(La muestra OOT proviene de la misma distribucion que train, de ahi PSI ~0.)

## 7. Tests

`pytest`: 79 tests, cobertura total 97% (sin `feature_store.py`, excluido por requerir AWS).
Incluye un test de integracion local (datos sinteticos + MLflow sqlite en tmp) que ejecuta
train (con Optuna 2 trials) -> registry -> score-batch -> drift -> promote -> CLI. Sin red ni AWS.
