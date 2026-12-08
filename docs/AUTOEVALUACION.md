# Autoevaluación frente a la rúbrica

Fecha: 2026-11-16. Estado: **código, IaC y documentación completos y validados localmente; aún
NO desplegado en AWS ni publicado en GitHub**. Niveles: Excelente (100 %), Bueno (75 %), En
desarrollo (50 %), Insuficiente (25 %). La columna "Hoy" refleja lo verificable ahora; "Potencial"
es el nivel alcanzable al cerrar las brechas listadas.

## Resumen

| # | Criterio | Pts | Hoy | Potencial | Brecha principal |
|---|---|---|---|---|---|
| 1 | Git / GitHub | 8 | Insuficiente | Excelente | El repo aún no existe en la organización; falta historial con PRs de todos. |
| 2 | Pipeline de entrenamiento | 10 | **Excelente** | Excelente | - |
| 3 | Datos / Feature Store | 7 | Bueno | Excelente | Subir datos a S3 y ejecutar `publish-features` en AWS. |
| 4 | MLflow tracking | 8 | Bueno | Excelente | Tracking server remoto desplegado y usado por el equipo. |
| 5 | Modelos / Registry | 7 | **Excelente** (local) | Excelente | Repetir en el Registry remoto. |
| 6 | CI/CD GitHub Actions | 10 | En desarrollo | Excelente | Workflows validados (actionlint) pero sin ejecuciones reales. |
| 7 | Batch en AWS | 8 | En desarrollo | Excelente | Deploy + al menos una ejecución automática del scheduler. |
| 8 | Online en AWS | 8 | En desarrollo | Excelente | Deploy + invocación real del endpoint. |
| 9 | Monitoreo | 6 | **Excelente** | Excelente | Evidenciar el reporte en S3. |
| 10 | Arquitectura y docs | 3 | **Excelente** | Excelente | - |
| 11 | Contenido del informe | 6 | Bueno | Excelente | Completar capturas del anexo y exportar a PDF <= 10 págs. |
| 12 | Comunicación / negocio | 4 | Bueno | Excelente | Validar supuestos económicos; pulir resumen ejecutivo. |
| 13 | Demo funcional | 7 | n/a | Excelente | Ensayar guion; video de respaldo. |
| 14 | Calidad de exposición | 3 | n/a | - | Depende del expositor. |
| 15 | Defensa individual | 5 | n/a | - | El integrante debe dominar todos los componentes. |
| B1 | Optuna en MLflow | 3 | **Excelente** | 3/3 | Mejora medida pero modesta (+0.0012 CV AUC, +0.0015 AUC valid). |
| B2 | Reentrenamiento continuo | 4 | Bueno | 3-4/4 | Cron + champion/challenger implementados; falta una ejecución por schedule y disparo por drift. |
| B3 | Monitoreo automatizado | 3 | Bueno | 3/3 | Simulación implementada; falta ver la alarma en ALARM + email SNS en AWS. |

## Detalle por criterio

**1. Git / GitHub.** Hecho: `.gitignore` completo (datos, modelos, venv, credenciales, parámetros
reales), `CODEOWNERS`, plantilla de PR e issues, dependabot, `CONTRIBUTING.md` (trunk-based,
Conventional Commits validados en el título del PR, squash merge), release-please (SemVer) y
etiquetado automático por scope. Desviación consciente: los lineamientos piden gitflow y se usa
trunk-based (justificado en README §8 e informe §6). Equipo: un integrante activo (el original
fue de 4; 3 no participaron, ver comunicación con docentes); los PRs automatizados los abre
`attrition-bot[bot]` y todos los revisa y mergea el responsable técnico.

**2. Pipeline de entrenamiento.** Scripts modulares en `src/attrition`, cruce clientes +
requerimientos, split estratificado, preprocesamiento ajustado solo en train dentro del
`Pipeline`, 5 modelos (4 + Optuna), criterio de selección explícito (AUC con gap <= 0.05),
scoring OOT, métricas de negocio (AUC/Gini/KS/lift/captura top 10/20), todo parametrizado en
`config/config.yaml`. 96 tests, 97 % de cobertura. Corre de punta a punta (`attrition train
--tune`, ~4 min).

**3. Datos / Feature Store.** Hecho: `upload-raw` a `s3://<bucket>/raw/<yyyymm>/`, SHA-256 y
`data_version` en cada run, Feature Store implementado (esquema alineado con `build_features`,
`--dry-run` verificado) y stack IaC. Falta: ejecución real en AWS. Nota: el uso del Feature Store
en entrenamiento/inferencia es opcional y está desactivado por defecto.

**4. MLflow tracking.** Hecho: experimento con run padre + hijos + trials anidados, params,
métricas train/test/OOT, artefactos (ROC, KS, gain/lift, matriz de confusión, importancia),
tags (commit, autor, versión de datos), autolog. Servidor remoto definido en `mlflow.yaml`.
Falta: desplegarlo y ejecutar `train.yml` contra él (hoy los runs están en sqlite local).

**5. Modelos / Registry.** MLflow Model con signature, input example y requirements;
`@challenger`/`@champion`; compuerta AUC/KS/gap + mejora estricta; batch y API cargan la versión fija de `config/model.json` (hoy v2).
Evidencia local real: v4 empató con v3 y **no** se promovió.

**6. CI/CD.** `ci.yml` (PR, pytest, ruff, IaC lint, docker build, check agregador), `train.yml`
(dispatch + cron, outputs entre jobs, artefactos, promote separado), `cd.yml` (ECR + CFN +
environment con aprobación + smoke test), OIDC sin access keys. Validados con actionlint y
shellcheck. Falta: ejecuciones exitosas reales. **El build de imágenes Docker no se pudo
verificar localmente** (las descargas de imágenes base se colgaron); el primer run de `ci.yml`
lo validará.

**7. Batch en AWS.** Código y IaC completos (ECS Fargate, EventBridge Scheduler mensual en hora
de Lima, logs CloudWatch, alarmas de falla). Salida con id, probabilidad, decil, segmento, fecha,
versión, alias, run_id y oferta. Falta: despliegue y **al menos una ejecución automática**
(requisito explícito).

**8. Online en AWS.** FastAPI + Mangum en Lambda container detrás de API Gateway, validación
pydantic con 422 detallado, 503 si el modelo no está disponible, `/model-info`, versión del
modelo en la respuesta, canary con rollback. Probado localmente (200 y 422). Falta: despliegue e
invocación real.

**9. Monitoreo.** PSI por variable y del score con semáforo, reporte JSON/CSV/HTML en
S3/local y MLflow, métricas y alarma CloudWatch, plan de model/concept drift con métricas,
frecuencia y criterios cuantitativos, y simulaciones con resultados reales.

**10. Arquitectura y docs.** Diagrama Mermaid con todos los componentes y disparadores,
secuencias, justificación de servicios, README con todas las secciones pedidas y mapeo R1-R10.
Diagramas exportados a PNG (`docs/architecture/*.png`).

**11-12. Informe.** Borrador completo con las 9 secciones, números reales e impacto de negocio
con supuestos explícitos. Falta: capturas, exportar a PDF y verificar <= 10 páginas.

**Bonus.** B1 completo. B2: cron mensual condicionado a `RETRAIN_ENABLED` + promoción
champion/challenger; para el máximo, mostrar una ejecución por schedule y, idealmente, conectar
la alarma de drift a un `repository_dispatch` (documentado como trabajo futuro). B3: alarmas
CloudWatch + SNS + simulación de data y concept drift implementadas; falta la evidencia en AWS.

## Lo que el equipo debe hacer (en orden)

1. Crear el repo desde la plantilla y subir el código por PRs según `docs/SETUP_GITHUB.md` §5
   (todos con commits/PRs propios y reviews cruzados); configurar protección y CODEOWNERS.
2. Desplegar `base` y `mlflow` (`docs/infra/DEPLOY.md`), confirmar el email de SNS, cargar
   secrets/variables, subir datos (`upload-raw`).
3. Ejecutar `train.yml` (con Optuna) -> modelo `@champion` en el Registry remoto.
4. PR a `master` -> aprobar `production` -> CD despliega batch + online; verificar smoke test.
5. Ejecutar el batch manualmente y conseguir **una ejecución automática** del scheduler.
6. (Opcional) `publish-features` al Feature Store; `simulate-drift --publish-cloudwatch` para
   ver la alarma y el email.
7. Capturas según `docs/EVIDENCIAS.md`; exportar el informe a PDF (los diagramas ya están en PNG).
8. Ensayar la demo, grabar el video de respaldo, apagar recursos (`make teardown`,
   `make mlflow-stop`) y revisar AWS Budgets.
