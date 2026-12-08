# Lotes de la guía de drift (sep-2024 a abr-2025)

La guía del integrador ("Pruebas de drift en un modelo de abandono bancario") entrega cada mes
1.200 clientes simulados y, dos meses después, su etiqueta de abandono. Este documento explica
cómo se mapea cada paso de la guía a comandos del repo, cómo correrlo en local y en AWS, y qué
desviaciones conocidas tiene nuestro pipeline respecto de la guía.

Resultados de la corrida local: [`docs/results/monitoreo_lotes.md`](../results/monitoreo_lotes.md)
(**smoke run con el modelo del MLflow local, no con la v1 productiva de AWS**).

## 1. Insumos

| Archivo | Hojas | CODMES | Notas |
|---|---|---|---|
| `Lote_1_Sep-Dic_2024.xlsx` | `Clientes` (4.800), `Requerimientos`, `Etiquetas` | 202409-202412 | Requerimientos desde 202404 |
| `Lote_2_Ene-Feb_2025.xlsx` | ídem (2.400) | 202501-202502 | Requerimientos desde 202408 |
| Lote 3 (mar-abr 2025) | - | 202503-202504 | **No se entrega** |
| `Guia_drift_attrition.docx` | - | - | Instrucciones |

- `Clientes` tiene las mismas 52 columnas que `oot_clientes_sample.csv` (sin `ATTRITION`).
- `Etiquetas`: `ID_CORRELATIVO`, `CODMES`, `ATTRITION` (1 = abandona **el mes siguiente**),
  `FECHA_DISPONIBLE` = día 1 del segundo mes después del corte (dic-2024 → 2025-02-01).
- Los Excel no se versionan (`data/` está en `.gitignore`).

## 2. Mapeo guía → comandos

| Paso de la guía | Comando | Salida |
|---|---|---|
| Preparar una predicción por cliente (Clientes + Requerimientos del mes de corte y los 5 anteriores, ceros si no hay eventos) | `attrition prepare-lotes Lote_*.xlsx` (`make prepare-lotes LOTES_DIR=...`) y luego `attrition score-batch --period <p>` | `data/raw/<p>/oot_*.csv`, `data/labels/<p>/etiquetas.csv`; scores en `outputs/scores/<p>/` (o S3) |
| Modelo fijo, guardar probabilidad por cliente y corte | `score-batch` usa la versión fija `MODEL_VERSION` (en AWS = `config/model.json`, la misma que la API; `models:/bank-attrition/<v>`) o, si está vacía (local), `@champion`; no reentrena | `scores_<p>.csv/.parquet` (`probabilidad_fuga`, `segmento_riesgo`, `version_modelo`) |
| Referencia de entradas = sep-nov | `attrition monitor-lotes --reference-periods 202409,202410,202411` construye el perfil PSI de sep-nov (mismos bins que el de entrenamiento) | `monitoring/<p>/drift_psi_ref_sep_nov_<p>.csv` |
| Diciembre (control): aplicar umbrales y registrar alertas | `monitor-lotes --control-period 202412` (semáforo PSI `monitoring.psi_thresholds`: < 0,10 estable, 0,10-0,25 alerta, > 0,25 crítico) | fila 202412 de la tabla consolidada |
| Ene-feb (cambio): Δ % provincia en pp; canal 2 vs referencia con KS o PSI | `monitor-lotes` calcula Δ pp de `FLAG_LIMA_PROVINCIA` (sobre clientes con dato), PSI y KS (`scipy.stats.ks_2samp`) de `NRO_ACCES_CANAL2_MENOS0` | columnas "Δ pp vs ref", "PSI canal 2", "KS canal 2" |
| Evaluar cuando llega el resultado (filtrar `FECHA_DISPONIBLE` ≤ fecha de evaluación, unir por ID + CODMES; tasa observada vs prob. media; AUC) | `attrition evaluate-labels --period <p> --eval-date YYYY-MM-DD [--control-period 202412]` | `monitoring/<p>/evaluacion_etiquetas_<p>.{json,md}` |
| Tasa por rango de antigüedad vs diciembre; AUC vs diciembre | `evaluate-labels --control-period 202412` (rangos `monitoring.performance.tenure_bands`: 0, 1-2, 3-5, 6-10, 11+, sin dato) | sección "Comparación vs control" |
| Indicar qué alertas se detectan al puntuar y cuáles requieren etiquetas | `monitor-lotes` (tabla 3) | `docs/results/monitoreo_lotes.md` |

Umbrales de las alertas con etiquetas (`config/config.yaml`, `monitoring.performance`): caída de
AUC > 0,05 o de KS > 0,08 vs control, captura top 20 % < 0,50, AUC < `gate.auc_min` (0,70),
|tasa observada − prob. media| > 0,05 y diferencia de tasa por rango de antigüedad > 10 pp
(solo rangos con ≥ 30 clientes en ambos periodos). Alertas al puntuar: estado PSI ≠ estable,
PSI del score ≠ estable, KS del canal 2 con p < 0,01, |Δ % provincia| ≥ 10 pp.

## 3. Línea de tiempo

| Corte | Rol en la guía | Se puntúa | Etiquetas disponibles desde |
|---|---|---|---|
| 202409, 202410, 202411 | Referencia de las variables de entrada | inicio de oct / nov / dic-2024 | 2024-11-01 / 2024-12-01 / 2025-01-01 |
| 202412 | Control (mes estable: registrar alertas con los umbrales) | inicio de ene-2025 | 2025-02-01 |
| 202501, 202502 | Cambio en las entradas (provincia, canal 2) | inicio de feb / mar-2025 | 2025-03-01 / 2025-04-01 |
| 202503, 202504 | Tercer lote (antigüedad, AUC vs diciembre) | **no se entrega** | - |

`evaluate-labels` respeta esa línea de tiempo: con `--eval-date 2025-03-15` el periodo 202502
queda `sin_etiquetas` (sus etiquetas llegan el 2025-04-01) y solo hay alertas de drift de entrada.

## 4. Corrida local

```bash
make setup                                    # incluye openpyxl (extra dev; o pip install -e ".[lotes]")
make prepare-lotes LOTES_DIR=../data/archive  # idempotente: re-correr no cambia nada
# Smoke run SIN AWS: modelo del MLflow local (mlflow.db). No exportar MLFLOW_TRACKING_URI ni AWS_*.
env -u MLFLOW_TRACKING_URI -u DATA_BUCKET make monitor-lotes EVAL_DATE=2025-04-01
make evaluate-labels PERIOD=202501 EVAL_DATE=2025-04-01 CONTROL_PERIOD=202412
```

`prepare-lotes` falla (exit 1) si falta una hoja o columna requerida, si hay `(ID, CODMES)`
duplicados, si un CODMES aparece en dos lotes, o si un archivo de destino ya existe con otro
contenido (protege `data/raw/202408/`; usar `--force` para reemplazar).

## 5. Ejecución en AWS (modelo productivo v1)

Requiere credenciales AWS y el bucket del stack base. Después del merge, el CD publica la imagen
batch con estos comandos y redeploya el stack batch (el rol de la tarea ahora puede leer
`labels/*`). La tarea ECS trae `MODEL_VERSION` (= `"version"` de `config/model.json`, la misma de
la API online), así que todos los cortes se puntúan con esa versión fija y el drift se compara con
la referencia de su run de entrenamiento; `version_modelo` en los scores y `model_version` /
`reference_run_id` en `drift_summary_<p>.json` lo evidencian.

```bash
export DATA_BUCKET=utec-bank-attrition-prod-data-<ACCOUNT_ID>
# 1) subir cada periodo (clientes + requerimientos + etiquetas)
for p in 202409 202410 202411 202412 202501 202502; do
  attrition upload-raw --period "$p" --labels      # = make upload-lote PERIOD=$p
done

# 2) batch por periodo en ECS (output RunTaskCommand del stack batch, cambiando PERIOD)
aws cloudformation describe-stacks --stack-name utec-bank-attrition-batch \
  --query "Stacks[0].Outputs[?OutputKey=='RunTaskCommand'].OutputValue" --output text
#    ... --overrides '{"containerOverrides":[{"name":"batch","environment":[{"name":"PERIOD","value":"202409"}]}]}'

# 3) evaluación con etiquetas y tabla consolidada en ECS (el entrypoint pasa los argumentos al CLI)
#    ... --overrides '{"containerOverrides":[{"name":"batch","command":["monitor-lotes",
#        "--eval-date","2025-04-01","--output-md","/tmp/monitoreo_lotes.md"]}]}'
#    JSON consolidado: s3://$DATA_BUCKET/monitoring/lotes/monitoreo_lotes.json
#    Por periodo:      s3://$DATA_BUCKET/monitoring/<p>/evaluacion_etiquetas_<p>.{json,md}
```

Alternativa desde una máquina con credenciales (sin ECS), apuntando al MLflow remoto:
`DATA_SOURCE=s3 SCORING_OUTPUT=s3 MLFLOW_TRACKING_URI=http://<mlflow>:5000 attrition
monitor-lotes --eval-date 2025-04-01` (reescribe los scores de los 6 periodos con el mismo modelo
y deja el markdown en `docs/results/monitoreo_lotes.md`).

Efectos esperados en AWS: los runs `batch-score-<p>` y `drift-<p>` en MLflow; para 202501 y 202502
el drift vs entrenamiento sale **crítico**, por lo que la alarma de PSI de CloudWatch → SNS se
dispara (si `CLOUDWATCH_METRICS_ENABLED=true` en la tarea).

## 6. Desviaciones conocidas respecto de la guía

1. **Referencia del drift productivo = entrenamiento 202408**, no sep-nov. `score-batch`/`drift`
   comparan contra `drift_reference.json` del run de entrenamiento de la versión servida
   (`MODEL_VERSION`; es lo que alimenta CloudWatch).
   La referencia sep-nov que pide la guía se calcula aparte en `monitor-lotes`, con los mismos
   bins; la tabla reporta **ambas**.
2. **`DICTAMEN` se usa en las features** (`req_n_dictamen_*`, `req_n_reclamo_no_procede`) y la guía
   pide excluirlo. Quitarlo cambia el vector de entrada y obliga a reentrenar y registrar una
   nueva versión, lo que contradice "mantén el modelo fijo"; se documenta como desviación.
3. **Horizonte del target distinto**: el modelo se entrenó con fuga en los 6 meses siguientes
   (ver `PLAN_MONITOREO.md`); las etiquetas de la guía miden abandono el **mes siguiente**. Las
   métricas con etiquetas no son comparables 1:1 con las de test del registry (AUC test ≈ 0,84 vs
   ≈ 0,72-0,75 en los lotes en la corrida local); por eso las comparaciones de la guía se hacen
   contra **diciembre** y no contra el test.
4. `% provincia` se calcula sobre clientes con `FLAG_LIMA_PROVINCIA` informado (≈ 3,5 % nulos).
5. Lote 3 (mar-abr 2025) no se entrega: las comparaciones de antigüedad y AUC vs diciembre se
   implementan y se aplican a sep-feb; quedan listas para el lote 3 con
   `make prepare-lotes` + `monitor-lotes --periods ...,202503,202504`.
