# Checklist de evidencias por criterio de la rúbrica

Evidencias reales ya recolectadas (batch manual + automático, scores, drift, online) en
[`docs/evidencias/`](evidencias/README.md), que también lista las capturas pendientes con su
nombre de archivo exacto. Guardar las capturas en `docs/evidencias/img/` con el prefijo del criterio (p.ej.
`c04_mlflow_runs_anidados.png`) e insertarlas en el anexo del informe (§9). Marcar `[x]` al
capturar. "Local" = ya se puede capturar con la corrida local; "AWS" = requiere el despliegue.

## A. Solución del problema (75 pts)

### 1. Control de versiones y trabajo colaborativo (8)
- [ ] Repo en `utec-curso-mlops-2026-2` creado desde la plantilla (captura de "generated from"). *GitHub*
- [ ] Trunk-based: trunk `master` + ramas cortas (`feat/*`, `bot/<personalidad>/*`) integradas por squash (Insights > Network o `git log --graph --oneline --all`). *GitHub*
- [ ] Ruleset de `master` (PR + `ci-ok` + `Conventional Commit title`; aprobación humana para PRs del bot). *GitHub*
- [ ] PR de `attrition-bot[bot]` con etiqueta `agent:*`, aprobado y mergeado por el responsable técnico. *GitHub*
- [ ] Release SemVer generado por release-please (PR `chore: release x.y.z` + tag `vX.Y.Z`). *GitHub*
- [ ] Un PR bloqueado por CI fallido (opcional, muy convincente). *GitHub*
- [ ] Insights > Contributors: commits del integrante (el equipo original fue de 4; 3 no participaron, ver comunicación con docentes). *GitHub*
- [ ] `.gitignore` excluye datos, modelos, venv, credenciales (`git ls-files data outputs mlruns` vacío). *Local*

### 2. Pipeline de entrenamiento (10)
- [ ] Salida de `attrition train --tune` (JSON con best_model y selection_reason). *Local* (`outputs/train_summary.json`)
- [ ] Tabla comparativa de 5 modelos (AUC/Gini/KS/lift/captura) - `docs/results/metrics_summary.json` / MLflow. *Local*
- [ ] `config/config.yaml` (parámetros fuera del código). *Repo*
- [ ] Scores del OOT (`outputs/scores/202408/scores_202408.csv`, primeras filas). *Local*

### 3. Datos / Feature Store (7)
- [ ] S3 `raw/202408/` con los 5 archivos y versionado del bucket habilitado. *AWS*
- [ ] Run de MLflow con params `data_uri_*`, `data_sha256_*` y tag `data_version`. *Local/AWS*
- [ ] (Opcional) Feature Group en SageMaker + `attrition publish-features` (o `--dry-run` con el esquema). *AWS/Local*

### 4. MLflow tracking (8)
- [ ] UI del tracking server **remoto** (URL de la EC2, login). *AWS*
- [ ] Experimento con run padre + runs hijos + trials Optuna anidados. *AWS*
- [ ] Artefactos: ROC, KS, gain/lift, matriz de confusión, importancia de variables. *AWS*
- [ ] Tags `git_commit`, `author`, `data_version`, `pipeline_step`. *AWS*

### 5. Modelos / Registry (7)
- [ ] Model Registry `bank-attrition` con versiones y aliases `@champion` / `@challenger`. *AWS*
- [ ] Página del modelo: signature, input example, `conda.yaml` / `requirements.txt`. *AWS*
- [ ] Salida de `attrition promote` (compuerta aprobada / "no supera champion"). *Local/AWS*

### 6. CI/CD (10)
- [ ] Run de `ci.yml` en un PR (4 jobs verdes + summary de cobertura). *GitHub*
- [ ] Run de `train.yml` (dispatch) + job `promote` con outputs entre jobs y summary. *GitHub*
- [ ] Run de `cd.yml` (build/push ECR, deploy, smoke test) con aprobación del environment `production`. *GitHub*
- [ ] Settings > Secrets and variables (solo nombres, nunca valores). *GitHub*

### 7. Batch en AWS (8)
- [ ] EventBridge Scheduler (cron, zona horaria, estado ENABLED). *AWS*
- [ ] **Al menos una ejecución automática** de la tarea ECS (historial de tareas con `startedBy` = scheduler). *AWS*
- [ ] Logs de la tarea en CloudWatch (`/utec-bank-attrition/prod/batch`). *AWS*
- [ ] S3 `scores/<yyyymm>/scores_<yyyymm>.csv` con id, probabilidad, decil, segmento, fecha, versión. *AWS*

### 8. Online en AWS (8)
- [ ] `curl` a `/predict` con request/response y `version_modelo`. *AWS*
- [ ] Request inválido -> 422 con errores. *AWS*
- [ ] Stack online: API Gateway, Lambda alias `live`, despliegue CodeDeploy (canary). *AWS*
- [ ] Artefacto `smoke-evidence` del job de CD. *GitHub*

### 9. Monitoreo (6)
- [ ] Reporte de drift HTML real (`monitoring/202408/drift_report_202408.html`). *Local/AWS*
- [ ] Run `drift-202408` en MLflow (métricas `max_psi`, `score_psi`). *Local/AWS*
- [ ] `docs/monitoring/PLAN_MONITOREO.md` (plan de model/concept drift). *Repo*

### 10. Arquitectura y documentación (3)
- [ ] Diagrama renderizado (`docs/architecture/architecture.md` en GitHub o PNG). *Repo*
- [ ] README completo (problema, arquitectura, ejecución, endpoint, estructura, integrantes). *Repo*

## B. Informe técnico (10)
- [ ] `docs/informe/informe_tecnico.pdf` (<= 10 páginas sin anexos) en `docs/` y enviado por correo.
- [ ] Resumen ejecutivo de 1 página para el gerente; anexo de evidencias con capturas.

## C. Presentación y defensa (15)
- [ ] Ensayo cronometrado del guion (`docs/demo/GUION_DEMO.md`).
- [ ] Video de respaldo grabado y enlazado aquí: `<URL del video>`.
- [ ] Ensayar respuestas sobre todos los componentes (incluido por qué trunk-based y no gitflow).

## Bonus
- **B1 Optuna:** [ ] MLflow con el run `optuna-lightgbm` y trials anidados; mejora CV (train) 0.8321 -> 0.8333 y valid +0.0015 (protocolo train/valid/test). *Local/AWS*
- **B2 Reentrenamiento continuo:** [ ] Variable `RETRAIN_ENABLED=true` + una ejecución por `schedule` de `train.yml` (o captura del cron) + job `promote` mostrando champion antes/después. *GitHub*
- **B3 Monitoreo automatizado:** [ ] Alarma `psi-drift` en ALARM tras `simulate-drift --publish-cloudwatch` y email SNS recibido; [ ] tabla de `simulate-drift -s all`; [ ] reporte HTML simulado (`monitoring/simulations/202408/combined/`). *AWS/Local*

## Checklist de entrega (lineamientos §7)
- [ ] Repo desde plantilla con trunk `master`, ramas cortas y PRs revisados (trunk-based en lugar de gitflow, justificado en README §8).
- [ ] Pipeline de entrenamiento modular y parametrizado de punta a punta.
- [ ] Datos en S3 y features en el Feature Store.
- [ ] Experimentos en el tracking server; modelo en el Registry con alias.
- [ ] Workflows CI, train y CD con ejecuciones exitosas.
- [ ] Batch programado en AWS escribiendo scores en S3.
- [ ] Endpoint online en AWS documentado y probado.
- [ ] Reporte de drift generado por el batch.
- [ ] Diagrama de arquitectura y README completos.
- [ ] Informe en PDF, presentación y video de respaldo.
- [ ] Sin credenciales, datos ni modelos en el repo.
