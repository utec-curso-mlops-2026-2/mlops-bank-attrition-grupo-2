# Evidencias de la solución desplegada en AWS

Evidencias reales recolectadas el 02/12/2026 en us-east-1, con la v1 en producción (cuenta compartida del curso; el ID
de cuenta se reemplazó por `<ACCOUNT_ID>`). No contienen secretos, tokens ni credenciales.

| Archivo | Qué evidencia | Criterio |
|---|---|---|
| [`batch_202408.md`](batch_202408.md) | CD del release 1.0.1, ejecución manual y **ejecución automática** del batch (EventBridge Scheduler -> ECS), outputs en S3, logs, PSI y alarmas | R7, R9 |
| [`online.md`](online.md) | Invocación real a `POST /predict` del endpoint, latencias y alarma de latencia | R8, B3 |
| [`artifacts/ecs_task_programada.json`](artifacts/ecs_task_programada.json) | `describe-tasks` (recortado) de la tarea con `startedBy = chronos-schedule/...`, exit 0 | R7 |
| [`artifacts/ecs_task_manual.json`](artifacts/ecs_task_manual.json) | Tarea de la ejecución manual (`manual-evidencia-r7`) | R7 |
| [`artifacts/schedule_mensual.json`](artifacts/schedule_mensual.json) | `get-schedule` tras restaurar: `cron(0 6 1 * ? *)`, America/Lima, ENABLED | R7 |
| [`artifacts/scores_202408_top20.csv`](artifacts/scores_202408_top20.csv) | Primeras 20 filas de `s3://.../scores/202408/scores_202408.csv` (14 000 filas en total) | R7 |
| [`artifacts/drift_summary_202408.json`](artifacts/drift_summary_202408.json) | Resumen PSI: 150/150 estables, max PSI 0.0014, PSI score 0.0006 | R9 |
| [`artifacts/drift_psi_202408.csv`](artifacts/drift_psi_202408.csv) | PSI por variable (150 filas) | R9 |
| [`artifacts/cloudtrail_runtask_scheduler.json`](artifacts/cloudtrail_runtask_scheduler.json) | Evento CloudTrail `RunTask` (2026-12-02T13:01:14Z) del rol `SchedulerRole`, `startedBy = chronos-schedule/utec-bank-attrition` (reemplaza la captura de ECS) | R7 |

## Capturas (tomadas el 02-03/12/2026)

Guardadas en `docs/evidencias/img/` e incluidas en el anexo del PDF (`./docs/informe/build_pdf.sh`).
El PDF entregable se genera con `build_pdf.sh` (pandoc + xelatex); `build_pdf_typst.py` (Typst, sin
LaTeX) es una alternativa opcional con otro estilo.
En las capturas de consola se taparon el ID de cuenta, el correo de la cuenta y la IP pública del
servidor MLflow.

| # | Archivo | Qué muestra |
|---|---|---|
| 1 | `c04_mlflow_runs.png` | MLflow: runs `train-202408`, `batch-score-202408` y `drift-202408`. |
| 2 | `c05_mlflow_registry_champion.png` | `bank-attrition` v1 con aliases `@champion`/`@challenger` y tags de validación. |
| 3 | `c06_actions_cd_verde.png` | `cd.yml`: build -> Deploy CloudFormation -> Smoke test online en verde. |
| 4 | `c06_actions_ci_pr.png` | PR #16 con causa raíz, corrección y "7 checks passed". |
| 5 | `c01_github_prs_release.png` | PRs #8, #9, #14, #15, #16 mergeados con checks en verde (no incluye la página de la release). |
| 6 | `c07_scheduler_cron.png` | Schedule `utec-bank-attrition-prod-monthly-scoring`, `cron(0 6 1 * ? *)`, America/Lima, Enabled. |
| 7 | `c07_ecs_task_chronos.png` | **No capturada**: ECS deja de listar tareas detenidas tras un tiempo. Se reemplaza por `artifacts/cloudtrail_runtask_scheduler.json`. |
| 8 | `c07_cloudwatch_logs_batch.png` | Stream `scoring/batch/9f792f98...`: carga de `bank-attrition@champion` para 202408. |
| 9 | `c07_s3_scores_monitoring.png` | `scores/202408/` con "Show versions": 2 versiones de CSV y Parquet. |
| 10 | `c08_curl_predict.png` | `POST /predict` -> 200 (versión 1, champion) y request inválido -> 422. |
| 11 | `c09_drift_report.png` | Reporte de drift 202408 (extracto): 150 estables. |
| 12 | `c09_alarmas_sns.png` | Las 8 alarmas `utec-bank-attrition-prod-*` en OK. |
| 13 | `c00_budget.png` | Budget USD 20 en "Exceeded": mide toda la cuenta compartida del curso, no solo el proyecto. |

## Canary real v1 -> v2 (08/12/2026)

Promoción real del modelo sin DICTAMEN (PR #36): `train.yml` run 47991870942 registró
`bank-attrition` v2 `@challenger` (AUC test 0.8391, KS 0.5135, ECE 0.0088; `promote=false`, así
que `@champion` siguió en v1; el batch pasó a la v2 con el PR #39); el PR #37 cambió `config/model.json` a `version: "2"`
(`max_high_risk_rate` 0.23) y el CD run 47994328066 desplegó con
`CodeDeployDefault.LambdaCanary10Percent10Minutes`: deployment `d-XRDOSCY8N`, creado 00:30:53,
**Succeeded** 00:40:56 (Lima), Lambda versión 17 -> 18, alarmas `api-5xx`, `lambda-errors` y
`model-high-risk` en OK todo el canary. `/health` -> `model_target models:/bank-attrition/2`.
Las capturas originales se guardan fuera del repo; en `c10_canary_v2_cd.png` se tapó el ID de
cuenta de las URIs de ECR (las capturas de terminal no lo contienen).

| # | Archivo | Qué muestra |
|---|---|---|
| 14 | `c10_canary_v2_inicio.png` | `make canary-watch` detecta el deployment (00:30:53), reparto v1 90 % / v2 10 %; `make traffic-live` muestra las primeras respuestas de v2 (11-12 s de *cold start*). |
| 15 | `c10_canary_v2_trafico.png` | Canary InProgress con las 3 alarmas en OK; resumen "min 13: v1=422 (89 %, alto 11 %) \| v2=53 (11 %, alto 9 %) \| errores 0". |
| 16 | `c10_canary_v2_cd.png` | GitHub Actions `cd.yml` del PR #37: builds en verde y "Deploy CloudFormation" (10m41s) esperando al canary. |
| 17 | `c10_canary_v2_promoted.png` | "Canary: Succeeded · live: v2 100 %", "Canary terminado: promoted", Lambda versión 18; todo el tráfico en v2. |
| 18 | `c10_canary_v2_highrisk.png` | Gráfico (generado con matplotlib desde CloudWatch `HighRisk`, `ModelVersion=2`): % alto por minuto vs umbral 0.23; a las 00:33 un solo minuto sobre el umbral (23.8 %, n = 42) no gatilla rollback (regla 2 de 2). |

`HighRisk` de v2 por minuto (hora Lima): 00:31 n=54 9.3 % · 00:32 43 9.3 % · 00:33 42 **23.8 %** ·
00:34 58 8.6 % · 00:35 61 21.3 % · 00:36 51 9.8 % · 00:37 56 8.9 % · 00:38 54 9.3 % ·
00:39 50 10.0 % · 00:40 56 19.6 % · 00:41 545 15.6 % (100 % v2). Tráfico del cliente
(`make traffic-live`, ~8 req/s): "min 10: v1=421 (90 %, alto 12 %) | v2=49 (10 %, alto 8 %) |
errores 6" (*timeouts* del cliente durante el *cold start*; la alarma de 5xx siguió en OK).

## Rollback por *cold start* y corrección verificada (08/12/2026)

El CD del PR #39 abrió el canary `d-9RGTWNZ8N` (Lambda versión 19); el *cold start* produjo 5
errores, la alarma `online-lambda-errors` lo detuvo y CodeDeploy hizo *rollback* (`d-WFOV4PZ8N`)
a la versión 18 (postmortem en `docs/incidentes/2026-12-08-rollback-cold-start.md`). El PR #40
agregó el hook `BeforeAllowTraffic` de pre-calentamiento; su primer despliegue, `d-XFC37409N`
(02:00:19 -> 02:11:34 Lima, `LambdaCanary10Percent10Minutes`), terminó **Succeeded**: el hook
tardó 73 s (02:00:20.796 -> 02:01:33.386) antes de mover tráfico y la métrica `Errors` del alias
`live` fue 0 durante el canary.

| # | Archivo | Qué muestra |
|---|---|---|
| 19 | `c11_hook_prewarm.png` | Salida resumida de `aws deploy get-deployment-target --deployment-id d-XFC37409N`, renderizada como imagen de terminal (matplotlib; no existe captura de pantalla): `BeforeAllowTraffic`, `AllowTraffic` y `AfterAllowTraffic` en Succeeded con sus horas, y 0 errores de Lambda en el alias `live`. |
| 20 | `c11_codedeploy_historial.png` | Consola de CodeDeploy, *Deployment history*: `d-XRDOSCY8N` (promoción v1 -> v2), `d-9RGTWNZ8N` (Stopped), `d-WFOV4PZ8N` (Succeeded, evento "CodeDeploy rollback") y `d-XFC37409N` (en curso al capturar; luego Succeeded 02:11), sobre los despliegues desde el 02/12. No contiene ID de cuenta ni correo (la columna *Revision location* es un hash del AppSpec). |

Opcional: video de respaldo de la demo (checklist en `docs/demo/GUION_DEMO.md` §6), enlazado en
`docs/EVIDENCIAS.md`.
