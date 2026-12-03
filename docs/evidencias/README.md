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

## Capturas pendientes (las toma el responsable humano)

Guardar cada imagen en `docs/evidencias/img/` con **exactamente** este nombre y regenerar el PDF
con `./docs/informe/build_pdf.sh` (mientras falten, el PDF muestra un recuadro "Captura
pendiente"). Tapar cualquier correo personal, IP pública del servidor MLflow o valor de secreto.

| # | Archivo | Qué capturar |
|---|---|---|
| 1 | `c04_mlflow_runs.png` | MLflow UI (tracking server en AWS): experimento con los runs de entrenamiento y los runs `batch-score-202408` y `drift-202408`. Requiere `AWS_PROFILE=mlops-labs make mlflow-start`. |
| 2 | `c05_mlflow_registry_champion.png` | Models > `bank-attrition`: versión 1 con alias `@champion` (idealmente con signature visible). |
| 3 | `c06_actions_cd_verde.png` | Actions > CD > run 46884448996 (release 1.0.1): jobs build batch/online, deploy y smoke test en verde. |
| 4 | `c06_actions_ci_pr.png` | PR #16 (o el PR de este informe) con los checks de CI y PR Title en verde. |
| 5 | `c01_github_prs_release.png` | Lista de PRs cerrados (#8, #9, #14, #15, #16 mergeados por squash) y la release v1.0.1. |
| 6 | `c07_scheduler_cron.png` | Consola EventBridge Scheduler: `utec-bank-attrition-prod-monthly-scoring`, `cron(0 6 1 * ? *)`, America/Lima, ENABLED. |
| 7 | `c07_ecs_task_chronos.png` | ECS > cluster `utec-bank-attrition-prod-batch` > tareas detenidas: tarea `9f792f98...` con *Started by* `chronos-schedule/utec-bank-attrition` y exit code 0. |
| 8 | `c07_cloudwatch_logs_batch.png` | CloudWatch Logs `/utec-bank-attrition/prod/batch`, stream `scoring/batch/9f792f98683243f99139c4ef5ba15f22`. |
| 9 | `c07_s3_scores_monitoring.png` | S3 `scores/202408/` con "Show versions" activado (2 versiones) y `monitoring/202408/`. |
| 10 | `c08_curl_predict.png` | Terminal: `curl` a `/predict` con `examples/request.json` (200, versión 1) y un request inválido (422). |
| 11 | `c09_drift_report.png` | `monitoring/202408/drift_report_202408.html` abierto en el navegador. |
| 12 | `c09_alarmas_sns.png` | CloudWatch > Alarms filtrado por `utec-bank-attrition` + el correo SNS de la alarma `api-latency-p95` (**tapar la dirección de correo**). |
| 13 | `c00_budget.png` | AWS Budgets: presupuesto de USD 20. |

Opcional: video de respaldo de la demo (checklist en `docs/demo/GUION_DEMO.md` §6), enlazado en
`docs/EVIDENCIAS.md`.
