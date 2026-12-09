# Autoevaluación frente a la rúbrica

Fecha: 2026-12-08 (estado final, release v1.3.0). Estado: **desplegado y operando en AWS**
(batch programado + API online con canary), repo en la organización del curso con historial
de PRs, informe en PDF (10 páginas + anexo). La primera versión de esta autoevaluación
(2026-11-16, antes del despliegue) está en el historial de Git. Niveles: Excelente (100 %),
Bueno (75 %), En desarrollo (50 %), Insuficiente (25 %).

## Resumen

| # | Criterio | Pts | Nivel estimado | Evidencia / brecha restante |
|---|---|---|---|---|
| 1 | Git / GitHub | 8 | Bueno-Excelente | PRs con Conventional Commits, squash, release-please (v1.0.0 -> v1.3.0), bot. Brecha: un responsable técnico revisa y mergea todo (un integrante más contribuyó con el PR #28); GitHub Free no permite *branch protection* en repos privados. |
| 2 | Pipeline de entrenamiento | 10 | **Excelente** | 5 modelos, split 60/20/20, selección en valid, calibración, test intocable. |
| 3 | Datos / Feature Store | 7 | Bueno | S3 `raw/<yyyymm>/` + SHA-256 en cada run. Feature Store implementado pero no desplegado (costo). |
| 4 | MLflow tracking | 8 | **Excelente** | Tracking server remoto (EC2 + S3) usado por `train.yml` y el batch. |
| 5 | Modelos / Registry | 7 | **Excelente** | v1 y v2 en el Registry remoto, compuerta, versión fija en `config/model.json`. |
| 6 | CI/CD GitHub Actions | 10 | **Excelente** | CI, `train.yml` (v2), CD con canary y rollback automático reales. |
| 7 | Batch en AWS | 8 | **Excelente** | Ejecución automática del scheduler (CloudTrail), scores en S3, batch con la v2. |
| 8 | Online en AWS | 8 | **Excelente** | `/predict` real, 422, canary v1 -> v2, hook de pre-calentamiento. |
| 9 | Monitoreo | 6 | **Excelente** | PSI en S3/MLflow, alarmas, monitoreo de los 6 cortes de lotes con la v2. |
| 10 | Arquitectura y docs | 3 | **Excelente** | Diagrama, secuencias, README, mapeo R1-R10. |
| 11 | Contenido del informe | 6 | **Excelente** | PDF <= 10 páginas sin anexos, anexo con capturas. |
| 12 | Comunicación / negocio | 4 | Bueno-Excelente | Resumen ejecutivo e impacto; supuestos económicos sin validar con Finanzas. |
| 13 | Demo funcional | 7 | n/a | Demo el 2026-12-10 (guion en `docs/demo/GUION_DEMO.md`). |
| 14 | Calidad de exposición | 3 | n/a | Depende del expositor. |
| 15 | Defensa individual | 5 | n/a | El integrante debe dominar todos los componentes. |
| B1 | Optuna en MLflow | 3 | **Excelente** | Runs anidados; mejora medida pero modesta (+0.0017 CV AUC y +0.0017 AUC valid). |
| B2 | Reentrenamiento continuo | 4 | Bueno | `train.yml` (dispatch real, v2) + cron `RETRAIN_ENABLED` + promote. Falta una ejecución por schedule y el disparo por drift. |
| B3 | Monitoreo automatizado | 3 | **Excelente** | Alarmas reales (correo de latencia, *rollback* por `lambda-errors`), simulación de drift. |

## Detalle por criterio

**1. Git / GitHub.** `.gitignore` completo (datos, modelos, venv, credenciales, parámetros
reales), `CODEOWNERS`, plantilla de PR e issues, dependabot, `CONTRIBUTING.md` (trunk-based,
Conventional Commits validados en el título del PR, squash merge), release-please (SemVer, de
v1.0.0 a v1.3.0) y etiquetado automático por scope. Desviación consciente: los lineamientos
piden gitflow y se usa trunk-based (justificado en README §8 e informe §6). Equipo: Max Houston
Ramirez Martel (responsable técnico) y Alexander Rodríguez Carreño (PR #28: split
train/valid/test, calibración y métricas top 20 %); el original fue de 4 y 2 no participaron (ver
comunicación con docentes); los PRs
automatizados los abre `attrition-bot[bot]` y todos los revisa y mergea el responsable técnico.

**2. Pipeline de entrenamiento.** Scripts modulares en `src/attrition`, cruce clientes +
requerimientos, split estratificado train/valid/test 60/20/20, preprocesamiento ajustado solo en
train dentro del `Pipeline`, 5 modelos (4 + Optuna), selección por AUC en valid con gap <= 0.05,
calibración Platt sobre valid, test evaluado una sola vez, scoring OOT, métricas de negocio
(AUC/Gini/KS/lift/captura top 10/20, precisión/recall top 20 %), todo parametrizado en
`config/config.yaml`. 186 tests, 95 % de cobertura. Modelo en producción (v2, LightGBM + Optuna,
sin DICTAMEN, 144 variables): AUC test 0.8391, KS 0.5135, ECE 0.0088.

**3. Datos / Feature Store.** `upload-raw` a `s3://<bucket>/raw/<yyyymm>/`, SHA-256 y
`data_version` en cada run, Feature Store implementado (esquema alineado con `build_features`,
`--dry-run` verificado) y stack IaC. No desplegado en la cuenta del curso por costo y tiempo
(opcional en la rúbrica).

**4. MLflow tracking.** Servidor remoto en EC2 (artefactos en S3, basic-auth); experimento con
run padre + hijos + trials anidados, params, métricas train/valid/test/OOT, artefactos (ROC, KS,
gain/lift, matriz de confusión, importancia), tags (commit, autor, versión de datos). La v2 se
entrenó con `train.yml` en Actions contra este servidor.

**5. Modelos / Registry.** MLflow Model con signature, input example y requirements;
`@challenger`/`@champion`; compuerta AUC/KS/gap + mejora estricta; batch y API cargan la versión
fija de `config/model.json` (hoy v2). Evidencia local real: v4 empató con v3 y **no** se promovió.

**6. CI/CD.** `ci.yml` (PR, pytest, ruff, IaC lint, docker build, check agregador), `train.yml`
(dispatch + cron, outputs entre jobs, promote separado; run real 47991870942 registró la v2),
`cd.yml` (ECR + CFN + smoke test) con ejecuciones reales en verde, OIDC sin access keys.
Despliegue online con hook de pre-calentamiento + canary 10 % / 10 min + rollback automático por
3 alarmas (5xx, errores de Lambda y calidad del modelo, umbral 0.23); probado en real: promoción
v1 -> v2 (d-XRDOSCY8N), *rollback* automático por *cold start* (d-9RGTWNZ8N -> d-WFOV4PZ8N) y
corrección verificada (d-XFC37409N).

**7. Batch en AWS.** ECS Fargate + EventBridge Scheduler mensual en hora de Lima, logs en
CloudWatch, alarmas de falla. Ejecución automática real del 02/12/2026 (CloudTrail
`startedBy = chronos-schedule`), 14 000 clientes en 42 s. Desde el PR #39 usa la v2 de
`config/model.json` (`MODEL_VERSION=2`).

**8. Online en AWS.** FastAPI + Mangum en Lambda container detrás de API Gateway, validación
pydantic con 422 detallado, 503 si el modelo no está disponible, `/model-info`, versión del
modelo en la respuesta. Invocación real (200 y 422) y canary real v1 -> v2.

**9. Monitoreo.** PSI por variable y del score con semáforo, reporte JSON/CSV/HTML en S3 y
MLflow, métricas y alarma CloudWatch, plan de model/concept drift con criterios cuantitativos,
simulaciones y monitoreo real de los 6 cortes de lotes con la v2 (drift de entradas detectado
en ene-feb sin degradación del modelo; informe §7).

**10. Arquitectura y docs.** Diagrama Mermaid con todos los componentes y disparadores,
secuencias, justificación de servicios, README con todas las secciones pedidas y mapeo R1-R10.
Diagramas exportados a PNG (`docs/architecture/*.png`).

**11-12. Informe.** 8 secciones + anexo de evidencias, números reales, dos casos reales de
despliegue (promoción y *rollback*) e impacto de negocio con supuestos explícitos. PDF generado
con `docs/informe/build_pdf.sh` (cuerpo <= 10 páginas).

**Bonus.** B1 completo. B2: `train.yml` real + cron mensual condicionado a `RETRAIN_ENABLED` +
promoción champion/challenger; para el máximo faltaría una ejecución por schedule y conectar la
alarma de drift a un `repository_dispatch` (trabajo futuro). B3: alarmas CloudWatch + SNS
probadas en real y simulación de data y concept drift.

## Pendiente antes de la presentación (2026-12-10)

1. Ensayar la demo y grabar el video de respaldo (`docs/demo/GUION_DEMO.md`).
2. Tras la presentación, apagar recursos (`make teardown`, `make mlflow-stop`) y revisar AWS
   Budgets.
