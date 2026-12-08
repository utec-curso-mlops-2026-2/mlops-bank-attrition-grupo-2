# Plan de monitoreo - data drift, model drift y concept drift

Modelo: `bank-attrition@champion` (en AWS: v1 HistGradientBoosting; el último entrenamiento
local, seleccionado por CV sobre train, es LightGBM + Optuna). Horizonte del target: fuga en los
**6 meses siguientes** al mes de referencia, por lo que la etiqueta real de un periodo `P` recién
se conoce en `P + 6`. El monitoreo se divide en dos capas:

| Capa | ¿Qué detecta? | ¿Cuándo está disponible? | Implementación |
|---|---|---|---|
| 1. Data drift (sin etiquetas) | Cambios en la distribución de las variables P(X) y del score | Cada mes, en el mismo batch | `attrition score-batch` / `attrition drift` (PSI) -> S3 + MLflow + CloudWatch |
| 2. Model / concept drift (con etiquetas) | Caída de la capacidad de discriminación y de priorización; cambio de P(y\|X) | Mes `P + 6` (llegan las fugas reales) | Backtesting de scores guardados vs etiquetas; criterios en `monitoring.performance` |
| 0. Salud operativa | Fallas del batch, errores/latencia de la API | Tiempo real | Alarmas CloudWatch -> SNS (`batch.yaml`, `online.yaml`) |

---

> Prueba con los lotes reales de la guia de drift (sep-2024 a feb-2025): ver
> [`LOTES.md`](LOTES.md) y la tabla en [`../results/monitoreo_lotes.md`](../results/monitoreo_lotes.md).

## 1. Data drift (implementado)

**Métrica:** Population Stability Index por variable (150 features de entrada al modelo) y sobre
la distribución del score. Referencia = población de entrenamiento, guardada como artefacto
`monitoring/drift_reference.json` en el run del modelo (los cortes de bins se calculan con
cuantiles de train y se reutilizan idénticos en inferencia).

`PSI = Σ (a_i - e_i) · ln(a_i / e_i)`, con 10 bins por cuantiles (numéricas), categorías de train +
`__otros__` + nulos (categóricas) y suavizado `ε = 1e-4`.

**Semáforo (config `monitoring.psi_thresholds`):**

| PSI | Estado | Acción |
|---|---|---|
| < 0.10 | estable | Ninguna. |
| 0.10 - 0.25 | alerta | Revisión del analista en el comité mensual; seguir 2 meses. |
| > 0.25 | crítico | Alarma CloudWatch `psi-drift` -> SNS. Análisis de causa raíz; evaluar reentrenamiento (ver §3). |

**Salidas por periodo:** `s3://<bucket>/monitoring/<yyyymm>/drift_summary_<yyyymm>.json`,
`drift_psi_<yyyymm>.csv`, `drift_report_<yyyymm>.html` + run `drift-<yyyymm>` en MLflow
(métricas `max_psi`, `score_psi`, `n_alerta`, `n_critico`, tag `estado_global`) + métricas
CloudWatch `UTEC/BankAttrition`: `max_psi`, `n_variables_criticas`, `score_psi`
(dimensiones `ModelName`, `Period`).

**Resultado real (OOT 202408 vs train):** `estado_global = estable`, `max_psi = 0.0014`
(`NRO_ACCES_TOTAL_mean`), `score_psi = 0.0006`, 150/150 variables estables. Es lo esperado:
la muestra OOT proviene de la misma población que train.

### 1.1 Simulación reproducible de drift (bonus B3)

Como el OOT real no tiene drift, `attrition simulate-drift` perturba los datos **crudos** del OOT
con escenarios de negocio y ejecuta exactamente el mismo cálculo de PSI y semáforo
(`src/attrition/simulation.py`, determinista por `--seed`). Los reportes quedan en
`monitoring/simulations/<yyyymm>/<escenario>/` y en MLflow (runs `drift-sim-*`, tag
`simulation=true`); no se tocan los scores reales.

```bash
attrition simulate-drift --period 202408 --scenario all --intensity 0.5
attrition simulate-drift --period 202408 --scenario combined --publish-cloudwatch  # dispara la alarma en AWS
```

Resultados reales (intensidad 0.5, seed 42, modelo champion v3):

| Escenario | Qué simula | Estado | max PSI (variable) | PSI score | Score medio base -> sim |
|---|---|---|---|---|---|
| `income_shift` | 50 % de clientes baja 2 rangos de ingreso y 1 de saldo pasivo | alerta | 0.154 (RANG_INGRESO) | 0.021 | 0.156 -> 0.178 |
| `digital_decline` | Cae 50 % el uso de canales en los últimos 3 meses | **crítico** | 0.252 (NRO_ACCES_TOTAL_recent_vs_old) | 0.003 | 0.156 -> 0.156 |
| `complaints_spike` | Ola de reclamos "NO PROCEDE" en el mes de referencia | **crítico** | 1.028 (req_months_since_last) | 0.038 | 0.156 -> 0.192 |
| `payroll_loss` | Clientes con nómina la pierden (competidor) | alerta | 0.182 (FLG_NOMINA) | 0.007 | 0.156 -> 0.162 |
| `new_customers` | Ingreso masivo de clientes jóvenes y nuevos | **crítico** | 0.659 (EDAD) | 0.026 | 0.156 -> 0.181 |
| `combined` | income + digital + complaints | **crítico** | 1.028 (req_months_since_last) | **0.113 (alerta)** | 0.156 -> 0.220 |

Lectura: el PSI por variable detecta todos los escenarios; el PSI del score solo se mueve cuando
el cambio afecta variables importantes para el modelo (en `combined` el % de clientes en
segmento alto sube y la tasa de fuga esperada pasa de 15.6 % a 22.0 %). Por eso se monitorean
ambos.

---

## 2. Model drift y concept drift (plan + simulación)

**Concept drift**: cambia la relación P(y|X) (p.ej. un competidor lanza una oferta agresiva y
empiezan a fugar clientes que el modelo considera de bajo riesgo). P(X) no cambia, por lo que
**el PSI no lo detecta**: solo se ve al comparar predicciones con etiquetas reales.

### 2.1 Proceso mensual de backtesting (cuando llegan las etiquetas)

1. Cada batch guarda `scores_<P>.parquet` con `id_cliente`, `probabilidad_fuga`, `decil` y
   `version_modelo` (ya implementado).
2. En `P + 6` Data Engineering publica la marca de fuga real (`ATTRITION`) del periodo `P`.
3. Se cruzan scores y etiquetas por `id_cliente` y se calculan, con `attrition.metrics.evaluate`:
   AUC, KS, Gini, captura y lift en top 10 % / 20 %, tasa de fuga real vs. score medio
   (calibración) y tabla de ganancia por decil.
4. Se registran en MLflow como run `performance-<P>` (tags `model_version`, `periodo_score`) y
   se publican en CloudWatch (métricas `auc_real`, `capture_top20_real`).

### 2.2 Métricas, frecuencia y umbrales

| Métrica | Referencia | Umbral de alerta | Frecuencia | Config |
|---|---|---|---|---|
| AUC real | test AUC del modelo servido (v1: 0.840; último entrenamiento, protocolo train/valid/test: 0.839) | caída > 0.05 o AUC < 0.70 | mensual (P+6) | `monitoring.performance.max_auc_drop`, `registry.gate.auc_min` |
| KS real | test KS (0.516) | caída > 0.08 | mensual | `max_ks_drop` |
| Captura top 20 % | 60.2 % (v1) / 60.4 % | < 50 % | mensual | `min_capture_top20` |
| Calibración (tasa real / score medio) | ~1.0 | fuera de [0.8, 1.25] dos meses seguidos | mensual | - |
| PSI score | 0 | > 0.10 alerta, > 0.25 crítico | mensual (batch) | `psi_thresholds` |
| PSI variables top 15 por importancia | 0 | > 0.25 en alguna | mensual (batch) | `psi_thresholds` |

### 2.3 Criterio para disparar reentrenamiento

Se reentrena (workflow `train.yml`, manual o automático) si se cumple **cualquiera** de:

1. **Performance** (con etiquetas): AUC cae > 0.05 vs. la referencia, KS cae > 0.08, captura
   top 20 % < 50 % o AUC < 0.70.
2. **Drift severo sostenido**: PSI del score > 0.25, o >= 3 variables del top 15 de importancia
   en estado crítico, durante 2 batches consecutivos.
3. **Calendario**: reentrenamiento trimestral con la ventana de datos más reciente (cron de
   `train.yml`, habilitable con la variable `RETRAIN_ENABLED`).

El nuevo modelo entra como `@challenger` y **solo** pasa a `@champion` si supera la compuerta
(AUC >= 0.70, KS >= 0.30, gap train-test <= 0.05) **y** mejora al champion en la métrica de test
(job `promote`). Batch y API toman el nuevo champion sin redeploy. Rollback: mover el alias
`champion` a la versión anterior (`attrition promote --version <N> --force`).

### 2.4 Simulación de concept drift (implementada)

`attrition simulate-drift --scenario concept_shift --intensity X` usa la data de entrenamiento
(única con etiquetas), mantiene X intacta y hace fugar a una fracción de clientes de bajo score
(nuevo driver no observado). Luego aplica el criterio de §2.3 con `performance_decision`.

| Intensidad | Tasa de fuga | AUC (base 0.877*) | KS (base 0.582*) | Captura top 20 % | ¿Reentrenar? | Motivos |
|---|---|---|---|---|---|---|
| 0.10 | 18.0 % | 0.792 (-0.085) | 0.464 (-0.118) | 56.8 % | sí | caída AUC, caída KS |
| 0.20 | 20.3 % | 0.729 (-0.148) | 0.385 (-0.197) | 50.2 % | sí | caída AUC, caída KS |
| 0.50 | 27.8 % | 0.592 (-0.285) | 0.234 (-0.348) | 36.8 % | sí | caída AUC, KS, captura < 50 %, AUC < 0.70 |

\* La base se mide sobre toda la data de entrenamiento (80 % vista por el modelo), por eso es
mayor que el AUC de test del modelo simulado (LightGBM + Optuna local de la corrida 80/20, 0.842); la comparación base vs. simulado es sobre las mismas filas.
En todos los casos el PSI de X es 0: **sin el backtesting con etiquetas este deterioro pasaría
inadvertido**.

---

## 3. Alertas automáticas (implementadas en IaC)

| Alarma | Fuente | Umbral | Destino |
|---|---|---|---|
| `<proj>-<env>-psi-drift` | Metrics Insights `MAX(max_psi)` de `UTEC/BankAttrition` por `ModelName` | > 0.25 (`PsiAlarmThreshold`) | SNS (email) |
| `<proj>-<env>-batch-task-failures` | EventBridge rule (tarea ECS con exit code != 0) | >= 1 | SNS |
| `<proj>-<env>-scheduler-target-errors` | `AWS/Scheduler TargetErrorCount` | >= 1 | SNS |
| `<proj>-<env>-api-5xx` / `api-latency-p95` | API Gateway | >= 3 5xx/min, p95 > 3 s | SNS (+ rollback del canary) |
| `<proj>-<env>-online-lambda-errors` | Lambda alias `live` | >= 1 | SNS + rollback CodeDeploy |
| Budget mensual | AWS Budgets | 80 % real / 100 % proyectado | SNS / email |

## 4. Roles y cadencia

| Actividad | Frecuencia | Responsable (rol) |
|---|---|---|
| Revisión del reporte de drift (HTML en S3 / MLflow) | mensual (día 1-2) | ML Engineer de turno |
| Backtesting de performance (P+6) | mensual | Data Scientist |
| Comité de modelo (decisión de reentrenar / rollback) | mensual o ante alarma crítica | DS + MLE + negocio (gerente segmento personas) |
| Revisión de costos (Budgets) | mensual | Líder técnico |
