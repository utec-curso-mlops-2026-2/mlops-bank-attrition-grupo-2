# Checklist de evidencias por criterio de la rúbrica

Estado final (08/12/2026, release v1.3.0). Evidencias reales (batch manual + automático, scores,
drift, online, canary v1 -> v2, *rollback* y hook de pre-calentamiento) en
[`docs/evidencias/`](evidencias/README.md), con el índice de capturas (`docs/evidencias/img/`,
incluidas en el anexo del informe). `[x]` = evidenciado (se indica dónde); `[ ]` = no capturado o
no aplica (se indica el motivo).

## A. Solución del problema (75 pts)

### 1. Control de versiones y trabajo colaborativo (8)
- [ ] Repo en `utec-curso-mlops-2026-2` creado desde la plantilla (captura de "generated from"). *GitHub*
- [ ] Trunk-based: trunk `master` + ramas cortas (`feat/*`, `bot/<personalidad>/*`) integradas por squash (Insights > Network o `git log --graph --oneline --all`). *GitHub*
- [ ] Ruleset de `master` (PR + `ci-ok` + `Conventional Commit title`; aprobación humana para PRs del bot). *No aplica: GitHub Free no permite branch protection en repos privados (informe §8).*
- [x] PR de `attrition-bot[bot]` (PR de release #9) mergeado por el responsable técnico. `c01_github_prs_release.png`
- [x] Release SemVer generado por release-please (PR `chore: release x.y.z` + tags `v1.0.0` ... `v1.3.0`). *GitHub*
- [ ] Un PR bloqueado por CI fallido (opcional, muy convincente). *GitHub*
- [ ] Insights > Contributors: commits del integrante (el equipo original fue de 4; 3 no participaron, ver comunicación con docentes). *GitHub*
- [x] `.gitignore` excluye datos, modelos, venv, credenciales (`git ls-files data outputs mlruns` vacío). *Local*

### 2. Pipeline de entrenamiento (10)
- [ ] Salida de `attrition train --tune` (JSON con best_model y selection_reason). *Local* (`outputs/train_summary.json`)
- [x] Tabla comparativa de 5 modelos (AUC/Gini/KS/lift/captura) - `docs/results/metrics_summary.json` / MLflow. *Local*
- [x] `config/config.yaml` (parámetros fuera del código). *Repo*
- [x] Scores del OOT (primeras filas). `evidencias/artifacts/scores_202408_top20.csv`, informe A1

### 3. Datos / Feature Store (7)
- [ ] S3 `raw/202408/` con los 5 archivos y versionado del bucket habilitado. *AWS*
- [x] Run de MLflow con params `data_uri_*`, `data_sha256_*` y tag `data_version`. `c05_mlflow_registry_champion.png` (tag `data_version`)
- [ ] (Opcional) Feature Group en SageMaker + `attrition publish-features`. *No desplegado por costo (informe §3); `--dry-run` verificado.*

### 4. MLflow tracking (8)
- [x] UI del tracking server **remoto**. `c04_mlflow_runs.png`
- [ ] Experimento con run padre + runs hijos + trials Optuna anidados. *AWS*
- [ ] Artefactos: ROC, KS, gain/lift, matriz de confusión, importancia de variables. *AWS*
- [x] Tags `git_commit`, `data_version` en el Registry. `c05_mlflow_registry_champion.png`

### 5. Modelos / Registry (7)
- [x] Model Registry `bank-attrition` con versiones y aliases `@champion` / `@challenger` (v1; la v2 se registró como `@challenger` con `train.yml`). `c05_mlflow_registry_champion.png`
- [ ] Página del modelo: signature, input example, `conda.yaml` / `requirements.txt`. *AWS*
- [ ] Salida de `attrition promote` (compuerta aprobada / "no supera champion"). *Local/AWS*

### 6. CI/CD (10)
- [x] Run de `ci.yml` en un PR. `c06_actions_ci_pr.png`
- [x] Run de `train.yml` (dispatch, run 47991870942, registró la v2; `promote=false`). Informe §6, caso real
- [x] Run de `cd.yml` (build/push ECR, deploy, smoke test). `c06_actions_cd_verde.png`, `c10_canary_v2_cd.png`
- [ ] Settings > Secrets and variables (solo nombres, nunca valores). *GitHub*

### 7. Batch en AWS (8)
- [x] EventBridge Scheduler (cron, zona horaria, estado ENABLED). `c07_scheduler_cron.png`
- [x] **Al menos una ejecución automática** de la tarea ECS (`startedBy` = scheduler). `evidencias/artifacts/cloudtrail_runtask_scheduler.json`
- [x] Logs de la tarea en CloudWatch. `c07_cloudwatch_logs_batch.png`
- [x] S3 `scores/<yyyymm>/scores_<yyyymm>.csv` con id, probabilidad, decil, segmento, fecha, versión. `c07_s3_scores_monitoring.png`

### 8. Online en AWS (8)
- [x] `curl` a `/predict` con request/response y `version_modelo`. `c08_curl_predict.png`
- [x] Request inválido -> 422 con errores. `c08_curl_predict.png`
- [x] Stack online: Lambda alias `live`, despliegue CodeDeploy (canary, *rollback*, hook de pre-calentamiento). `c10_canary_v2_*.png`, `c11_hook_prewarm.png`, `c11_codedeploy_historial.png`
- [ ] Artefacto `smoke-evidence` del job de CD. *GitHub*

### 9. Monitoreo (6)
- [x] Reporte de drift real 202408. `c09_drift_report.png`
- [x] Run `drift-202408` en MLflow. `c04_mlflow_runs.png`
- [x] `docs/monitoring/PLAN_MONITOREO.md` (plan de model/concept drift). *Repo*

### 10. Arquitectura y documentación (3)
- [x] Diagrama renderizado (`docs/architecture/architecture.md` en GitHub o PNG). *Repo*
- [x] README completo (problema, arquitectura, ejecución, endpoint, estructura, integrantes). *Repo*

## B. Informe técnico (10)
- [x] `docs/informe/informe_tecnico.pdf` (<= 10 páginas sin anexos) en `docs/`. [ ] Enviado por correo.
- [x] Resumen ejecutivo de 1 página para el gerente; anexo de evidencias con capturas.

## C. Presentación y defensa (15)
- [ ] Ensayo cronometrado del guion (`docs/demo/GUION_DEMO.md`).
- [ ] Video de respaldo grabado y enlazado aquí: `<URL del video>`.
- [ ] Ensayar respuestas sobre todos los componentes (incluido por qué trunk-based y no gitflow).

## Bonus
- **B1 Optuna:** [x] Run `optuna-lightgbm` con trials anidados; mejora CV (train) 0.8316 -> 0.8333 y valid 0.8361 -> 0.8378 (protocolo train/valid/test). Informe §4.2
- **B2 Reentrenamiento continuo:** [ ] Variable `RETRAIN_ENABLED=true` + una ejecución por `schedule` de `train.yml` (o captura del cron) + job `promote` mostrando champion antes/después. *GitHub*
- **B3 Monitoreo automatizado:** [ ] Alarma `psi-drift` en ALARM tras `simulate-drift --publish-cloudwatch` (no capturada; sí probadas en real la alarma de latencia con correo SNS y `lambda-errors` con *rollback*, informe §6-§7); [x] tabla de `simulate-drift -s all` (informe §7); [ ] reporte HTML simulado (`monitoring/simulations/202408/combined/`). *AWS/Local*

## Checklist de entrega (lineamientos §7)
- [x] Repo desde plantilla con trunk `master`, ramas cortas y PRs revisados (trunk-based en lugar de gitflow, justificado en README §8).
- [x] Pipeline de entrenamiento modular y parametrizado de punta a punta.
- [x] Datos en S3. [ ] Features en el Feature Store (opcional, no desplegado).
- [x] Experimentos en el tracking server; modelo en el Registry con alias.
- [x] Workflows CI, train y CD con ejecuciones exitosas.
- [x] Batch programado en AWS escribiendo scores en S3.
- [x] Endpoint online en AWS documentado y probado.
- [x] Reporte de drift generado por el batch.
- [x] Diagrama de arquitectura y README completos.
- [x] Informe en PDF. [ ] Presentación (2026-12-10) y video de respaldo.
- [x] Sin credenciales, datos ni modelos en el repo.
