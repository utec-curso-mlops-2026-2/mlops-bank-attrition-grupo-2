# Guion de la demo (sesión 16) - 20 min + 10 min de preguntas

Objetivo (lineamientos §5.3): mostrar el flujo de punta a punta: **un PR que dispara el CI, el
modelo en el Registry, el resultado del batch en S3 y una invocación al endpoint online**.
Presenta Max Houston Ramírez Martel (único integrante activo; el equipo original fue de 4 y 3 no
participaron, ver comunicación con docentes) y responde sobre cualquier componente.

## 0. Preparación (T-1 día y T-60 min)

| Cuándo | Tarea | Responsable |
|---|---|---|
| T-1 día | `make mlflow-start` (o redeploy del stack mlflow) y verificar login en la UI | MLOps |
| T-1 día | Actions > **CD** > Run workflow (stacks batch + online) y smoke test en verde | MLOps |
| T-1 día | Ejecutar el batch una vez (`RunTaskCommand`) para tener `scores/` y `monitoring/` frescos | MLE |
| T-1 día | Crear la rama corta `feat/demo-umbral-segmento` desde `master` con un cambio pequeño (p.ej. comentario en `config.yaml` o test nuevo) **sin abrir el PR**. Opcional: dejar listo un PR de `attrition-bot[bot]` (`bot/ml/...`) para mostrar la revisión humana | DS |
| T-1 día | Grabar el **video de respaldo** (checklist §6) | Max |
| T-60 min | `ProvisionedConcurrency=1` en el stack online (evita cold start) o invocar `/health` 2-3 veces | MLOps |
| T-60 min | Pestañas abiertas: GitHub (PRs, Actions), MLflow (experimento + Registry), consola S3, CloudWatch (alarmas + logs), terminal con `API_URL` exportada | Todos |
| T-60 min | Plan B local probado: `make compose-up` + `curl localhost:8080/health` | MLE |

## 1. Guion minuto a minuto

| Min | Bloque | Quién | Qué se muestra / dice |
|---|---|---|---|
| 0-2 | Problema y valor | Max | Fuga 15.5 %; dos formas de consumo (campaña mensual y contact center); resultado: contactando al 20 % de mayor riesgo se captura el 60.4 % de las fugas (3x vs azar). |
| 2-5 | Arquitectura | Max | Diagrama (`docs/architecture/architecture.md`): GitHub -> MLflow -> ECR -> ECS/Lambda; S3 por fecha de corte; disparadores PR / merge / schedule; por qué Fargate y Lambda (costo, cold start, tamaño). |
| 5-8 | **PR que dispara el CI** | Max | Abrir PR `feat/demo-umbral-segmento` -> `master` con título `feat(ml): ajusta umbral de segmento` (trunk-based). Mostrar checks corriendo (`lint-test`, `infra-lint`, `docker-build`, `ci-ok`, `Conventional Commit title`), etiqueta automática `agent:ml`, plantilla de PR, ruleset de `master` (no se puede mergear sin CI verde; los PRs de `attrition-bot[bot]` requieren aprobación humana). Explicar en 30 s por qué trunk-based en vez de gitflow y cómo release-please genera la versión SemVer. Mientras corre, mostrar un PR anterior ya mergeado con review aprobado y su job summary (cobertura). |
| 8-11 | Datos y entrenamiento | Max | S3 `raw/202408/`; run de `train.yml` previo (summary: versión, champion antes/después). En MLflow: run padre + hijos (5 modelos, trials Optuna anidados), comparación AUC/KS/captura, ROC e importancia, tags `git_commit` y `data_version`. |
| 11-13 | **Modelo en el Registry** | Max | `bank-attrition`: versiones, alias `@champion` / `@challenger`, compuerta (AUC >= 0.70, KS >= 0.30, gap <= 0.05). Contar el caso real: v4 empató con v3 y **no** se promovió. Signature + input example + requirements del modelo. |
| 13-15 | **Batch en S3** | Max | EventBridge Scheduler (cron día 1) -> ejecución ECS y logs en CloudWatch. S3 `scores/202408/scores_202408.csv` (columnas id, probabilidad, decil, segmento, fecha, versión, oferta). Reporte `monitoring/202408/drift_report_202408.html` (estable, max PSI 0.0014). |
| 15-17 | Monitoreo y simulación | Max | `attrition simulate-drift -p 202408 -s combined --publish-cloudwatch` (o mostrar el resultado pregrabado): semáforo crítico, alarma `psi-drift` en ALARM y email SNS. Concept shift: PSI 0 pero AUC cae -> criterio de reentrenamiento (plan de monitoreo). |
| 17-19 | **Invocación online** | Max | `./scripts/smoke_test.sh` o `curl` a `/model-info` y `/predict` con `examples/request.json` (prob 0.49, segmento alto, oferta, versión 3). Un request inválido -> 422 con errores claros. Mencionar canary 10 % + rollback por alarma. |
| 19-20 | Cierre | Max | Costos (~USD 3/mes demo, Budget), limitaciones y trabajo futuro (next-best-offer, reentrenamiento por drift). |

Al terminar: si el CI del PR quedó en verde, hacer **Squash and merge** en vivo y mostrar cómo
release-please actualiza el PR `chore: release x.y.z` (opcional, solo si sobra tiempo).

## 2. Comandos listos para copiar

```bash
export API_URL=$(aws cloudformation describe-stacks --stack-name utec-bank-attrition-online \
  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" --output text)
curl -s "$API_URL/model-info" | jq .
curl -s -X POST "$API_URL/predict" -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-utec' --data-binary @examples/request.json | jq .
curl -s -X POST "$API_URL/predict" -H 'Content-Type: application/json' \
  -d '{"cliente": {"ID_CORRELATIVO": 1, "EDAD": 10}}' | jq .            # 422

aws s3 ls "s3://$DATA_BUCKET/scores/202408/"
aws s3 cp "s3://$DATA_BUCKET/scores/202408/scores_202408.csv" - | head -5

# Batch manual (si no se quiere esperar al schedule): comando del output RunTaskCommand
aws cloudformation describe-stacks --stack-name utec-bank-attrition-batch \
  --query "Stacks[0].Outputs[?OutputKey=='RunTaskCommand'].OutputValue" --output text

# Simulación de drift que dispara la alarma
DATA_SOURCE=s3 SCORING_OUTPUT=s3 attrition simulate-drift -p 202408 -s combined --publish-cloudwatch
```

## 3. Plan B: todo local con docker-compose (sin internet a AWS)

```bash
make compose-up                                      # S3 local (SeaweedFS) + MLflow :5000 + API :8080
MLFLOW_TRACKING_URI=http://localhost:5000 attrition train --tune   # ~4 min; o usar el registro ya creado
AWS_ENDPOINT_URL_S3=http://localhost:8333 AWS_ACCESS_KEY_ID=local AWS_SECRET_ACCESS_KEY=local-secret \
  DATA_BUCKET=attrition-local attrition upload-raw --period 202408
make compose-batch PERIOD=202408                     # contenedor batch -> s3://attrition-local/scores/202408/
API_URL=http://localhost:8080 ./examples/invoke.sh
```

Si Docker tampoco está disponible: `attrition serve` + `mlflow ui` sobre `sqlite:///mlflow.db`
(la corrida local ya tiene los modelos v1-v4 y el alias champion).

## 4. Preguntas probables del jurado (y quién responde)

| Pregunta | Respuesta corta | Quién |
|---|---|---|
| ¿Por qué no SageMaker endpoint? | Costo 24/7 vs pago por invocación; el volumen es bajo; trade-off cold start mitigado con provisioned concurrency. | 3 |
| ¿Cómo evitan el training-serving skew? | Misma función `build_features` en train/batch/API y preprocesamiento dentro del `Pipeline` registrado. | 1 |
| ¿Qué pasa si el nuevo modelo es peor? | Queda como `@challenger`; la compuerta y la comparación con el champion impiden la promoción; rollback = mover el alias. | 2 |
| ¿Cómo detectan concept drift si el target llega a 6 meses? | PSI como alerta temprana + backtesting en P+6 con AUC/KS/captura; criterio de reentrenamiento documentado. | 4 |
| ¿Dónde están las credenciales? | GitHub Secrets + OIDC (sin access keys), Secrets Manager para MLflow; nada en el repo. | 3 |
| ¿Cómo versionan los datos? | S3 por fecha de corte + SHA-256 y `data_version` en cada run. | 1 |

## 5. Riesgos y mitigación

| Riesgo | Mitigación |
|---|---|
| Cold start de la Lambda (>10 s) | Provisioned concurrency o "calentar" con `/health` antes de empezar. |
| La EIP/URL de MLflow cambió | Actualizar el secret `MLFLOW_TRACKING_URI` el día anterior. |
| El CI tarda más de 5 min | Mostrar un PR anterior ya verde mientras corre. |
| Sin conexión | Plan B local o video de respaldo. |

## 6. Checklist del video de respaldo (5-7 min, 1080p, con audio)

- [ ] PR abierto -> checks de CI corriendo -> `ci-ok` verde -> review aprobado -> merge.
- [ ] Ejecución de `cd.yml` (build, deploy, smoke test) y su job summary.
- [ ] Ejecución de `train.yml` y job `promote` con su summary.
- [ ] MLflow: experimento, runs anidados, métricas, artefactos, Registry con aliases.
- [ ] EventBridge Scheduler + tarea ECS + logs CloudWatch + archivos en S3 (`scores/`, `monitoring/`).
- [ ] `curl` a `/predict` (200) y request inválido (422).
- [ ] Simulación de drift + alarma en ALARM + email SNS.
- [ ] Subir el video (Drive/YouTube no listado) y enlazarlo en `docs/EVIDENCIAS.md`.
