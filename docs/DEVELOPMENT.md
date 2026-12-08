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
| `upload-raw` | `--period/-p` (req), `--local-dir`, `--bucket` (o `DATA_BUCKET`), `--labels` | Sube los archivos de `data.files` + `extra_upload_files` a `s3://<bucket>/raw/<period>/` (y `labels/<period>/etiquetas.csv` con `--labels`) | 0; !=0 si falta bucket |
| `prepare-lotes` | `LOTES...` (xlsx), `--out-root` (default `data.local_root`), `--force`, `--json` | Separa los lotes Excel de la guia de drift por CODMES: `raw/<p>/oot_*.csv` + `labels/<p>/etiquetas.csv`; valida esquema; idempotente (ver `docs/monitoring/LOTES.md`) | 0; 1 si el esquema es invalido o un archivo existente difiere sin `--force` |
| `evaluate-labels` | `--period/-p` (req), `--eval-date YYYY-MM-DD` (default hoy), `--control-period`, `--mlflow/--no-mlflow` | Scores + etiquetas con `FECHA_DISPONIBLE <= eval-date`: tasa observada vs prob. media, AUC, KS, captura top 20 %, tasa por rango de antiguedad (+ comparacion vs control). Escribe `monitoring/<p>/evaluacion_etiquetas_<p>.{json,md}` | 0 |
| `monitor-lotes` | `--periods`, `--reference-periods` (def 202409-202411), `--control-period` (def 202412), `--eval-date`, `--output-md`, `--note` | score-batch + drift (ref. train y ref. sep-nov) + KS canal 2 + % provincia + evaluate-labels por periodo; tabla consolidada en `docs/results/monitoreo_lotes.md` | 0 |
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
- Calibracion (`calibration.method`, default `sigmoid`/Platt; `isotonic` disponible pero crea
  empates de score en el corte top 20 %, ver §6): el modelo elegido se envuelve en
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

> **Ultimo entrenamiento (protocolo train/valid/test)**, MLflow local. **Produccion en AWS sigue
> sirviendo `bank-attrition` v1 `@champion` = HistGradientBoosting (AUC test 0.840)**, fijada en
> `config/model.json`; este modelo no se registra ni se promueve en AWS antes de la presentacion.

Datos: 56,000 clientes train (tasa de fuga 15.46%), split estratificado 60/20/20 (seed 42):
33,600 train / 11,200 valid / 11,200 test (el mismo test que el split historico 80/20); 150
features; data_version `202408-e2bd96e2ac84`. OOT 202408: 14,000 clientes (sin target).
Numeros completos en `docs/results/metrics_summary.json`.

Candidatos (seleccion en valid; el test no participa):

| Modelo | AUC train | AUC valid | Gap train-valid | Gini valid | KS valid | Lift@10 | Captura@10 | Lift@20 | Captura@20 | Prec@top20 |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 0.8012 | 0.7969 | 0.0043 | 0.5938 | 0.4620 | 3.41 | 34.1% | 2.72 | 54.5% | 0.421 |
| random_forest | 0.8512 | 0.8222 | 0.0290 | 0.6445 | 0.5049 | 3.79 | 37.9% | 2.87 | 57.3% | 0.443 |
| lightgbm | 0.8695 | 0.8361 | 0.0334 | 0.6721 | 0.5156 | 3.94 | 39.4% | 2.99 | 59.7% | 0.462 |
| hist_gradient_boosting | 0.8957 | 0.8356 | **0.0601 (> 0.05, descartado)** | 0.6712 | 0.5181 | 3.91 | 39.1% | 3.00 | 59.9% | 0.463 |
| **lightgbm_optuna (seleccionado)** | 0.8736 | **0.8376** | 0.0360 | 0.6752 | 0.5189 | 3.95 | 39.5% | 3.03 | 60.5% | 0.468 |

Modelo final `lightgbm_optuna` calibrado (sigmoid/Platt sobre valid), evaluado **una sola vez**
en test (11,200 clientes):

| Metrica (test) | Valor |
|---|---|
| AUC (calibrado = sin calibrar: Platt es monotona) | **0.8394** (gap train-test 0.034) |
| Gini / KS | 0.679 / 0.512 |
| Lift / captura top 10 % | 4.03 / 40.3% |
| Lift / captura top 20 % | 2.97 / 59.4% |
| Precision / recall / F1 al contactar el top 20 % | 0.459 / 0.594 / 0.518 |
| `score_cutoff_top20` | 0.259 (20.00% del test con score >= corte; 11,067 scores distintos, sin empates en el corte) |
| ECE sin calibrar -> calibrado | 0.0104 -> **0.0077** |
| Brier sin calibrar -> calibrado | 0.0969 -> 0.0967 |

Segmentos en test (umbrales absolutos alto >= 0.35, medio >= 0.15): alto 13.0% de los
clientes con fuga real **56.3%**; medio 20.2% (fuga real 22.1%); bajo 66.8% (fuga real 5.5%).

- Criterio: max `valid_auc` con `train_auc - valid_auc <= 0.05` -> `lightgbm_optuna` (0.8376).
  HGB queda fuera por gap (0.060). El test solo se reporta y alimenta la compuerta del registry.
- **Correccion del sesgo de seleccion (revision de pares).** Antes se elegia por `test_auc` y se
  reportaba ese mismo test. #25 lo corrigio eligiendo por CV sobre train; #28 (alexrc1025) lo
  llevo a un split de validacion dedicado, que ademas sirve para calibrar, y a metricas top 20 %.
- **Por que el modelo final se entrena con el 60 % (sin refit en train+valid).** El calibrador
  debe ajustarse con datos que el modelo no vio; reentrenar con train+valid dejaria al
  calibrador sin datos limpios. Costo medido: test AUC 0.8394 frente a 0.8417 de la corrida
  80/20 anterior (~0.002 AUC). No se implementa refit.
- **Calibracion sigmoid vs isotonica.** La primera corrida del protocolo uso isotonica: la
  funcion escalonada dejaba solo 65 scores distintos en test, 483 clientes empatados en el corte
  y un "top 20 %" que en realidad era 22.0 % del test. Con Platt (monotona estricta) hay 11,067
  scores distintos, el corte es exacto (20.0 %) y la calibracion es igual o mejor (ECE 0.0077
  vs 0.0087; AUC 0.8394 vs 0.8388).
- Optuna (15 trials, CV 3-fold solo en train): CV AUC 0.8321 -> 0.8333 (+0.0012); en valid
  0.8361 -> 0.8376 (+0.0015). Mejora modesta: el *feature engineering* aporta mas que el tuning.
- Historia del registry local de corridas anteriores (protocolo 80/20): v1 (HGB) champion -> v2
  (HGB, mismo AUC; un empate ya no promueve) -> v3 (lightgbm_optuna, 0.8417 > 0.8398).
- Batch OOT 202408 (modelo calibrado, MLflow local): 14,000 scoreados; segmentos alto=1,828
  (13.1%) / medio=2,838 (20.3%) / bajo=9,334 (66.7%); score OOT medio 0.156 (p50 0.079, p90 0.414).
  Con produccion (v1) el alto es 12.5%: si se promueve un modelo calibrado hay que recalcular
  `max_high_risk_rate` del canary (ver `docs/mlops/canary_modelo.md`).
- Consistencia online/batch: el cliente 31419 de `examples/request.json` obtuvo 0.491248 en la
  API y en `scores_202408.csv` (verificado con v3); la calibracion envuelve al mismo pipeline y
  expone el mismo `predict_proba`, asi que batch y API siguen usando el mismo camino.

Drift (OOT 202408 vs train, referencia de esta corrida): estado global **estable**; 150/150
variables estables; PSI del score = 0.0011. Top PSI:

| Variable | PSI | Estado |
|---|---|---|
| NRO_ACCES_TOTAL_last_vs_mean | 0.00148 | estable |
| NRO_ACCES_TOTAL_mean | 0.00144 | estable |
| NRO_ACCES_CANAL3_mean | 0.00118 | estable |
| RANG_SDO_PASIVO_MENOS0 | 0.00115 | estable |
| NRO_ACCES_TOTAL_std | 0.00110 | estable |
| NRO_ACCES_CANAL3_std | 0.00096 | estable |
| NRO_ACCES_CANAL3_slope | 0.00095 | estable |
| NRO_ACCES_CANAL3_MENOS2 | 0.00089 | estable |
| NRO_ACCES_TOTAL_delta | 0.00084 | estable |
| NRO_ACCES_CANAL3_last_vs_mean | 0.00082 | estable |

(La muestra OOT proviene de la misma distribucion que train, de ahi PSI ~0.)

## 7. Tests

`pytest`: 145 tests, cobertura total 97% (sin `feature_store.py`, excluido por requerir AWS).
Incluye un test de integracion local (datos sinteticos + MLflow sqlite en tmp) que ejecuta
train (con Optuna 2 trials) -> registry -> score-batch -> drift -> promote -> CLI. Sin red ni AWS.
