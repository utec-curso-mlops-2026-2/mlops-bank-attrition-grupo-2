# Evidencias de la solución desplegada en AWS

Evidencias reales recolectadas el 02/12/2026 en us-east-1 (cuenta compartida del curso; el ID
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

Opcional: video de respaldo de la demo (checklist en `docs/demo/GUION_DEMO.md` §6), enlazado en
`docs/EVIDENCIAS.md`.
