# Canary con compuerta de calidad del modelo

Al promover un modelo a la API online (PR que cambia `"version"` en
[`config/model.json`](../../config/model.json)), CodeDeploy no pasa el 100 % del tráfico de golpe:
manda 10 % a la versión nueva durante 5 minutos y la vigila con alarmas. Las alarmas clásicas
(errores de la Lambda, 5XX de la API) solo detectan un modelo **roto**. Un modelo **malo** responde
`200 OK` y aun así puede, por ejemplo, marcar como "alto riesgo de fuga" a la mitad de los clientes.
La compuerta de calidad cubre ese caso.

## Flujo

```
  PR: config/model.json  {"version": "2", "max_high_risk_rate": 0.22, "min_predictions": 30}
        |
        v  merge -> cd.yml -> CloudFormation (ModelVersion=2, MaxHighRiskRate, MinPredictions)
  Lambda Version N+1 publicada (0 % del trafico)
        |
        v  hook BeforeAllowTraffic (CodeDeployHook_...-online-prewarm): invoca la Version N+1
        |  DIRECTO ({"warmup": true}, fuera del alias) hasta que 3 entornos cargan el modelo.
        |  No lo logra en 8 min -> Failed -> deployment fallido SIN trafico (rollback del stack)
        v  Succeeded
  +-----------------------------------------------------------------------------------------+
  | Lambda Version N+1 (modelo v2)  <-- 10 % --+                                            |
  |                                            +-- alias "live" <-- API Gateway <-- clientes|
  | Lambda Version N   (modelo v1)  <-- 90 % --+          ^          (make traffic en demo) |
  +-----------------------------------------------------------------------------------------+
        |  cada POST /predict imprime 1 linea EMF en stdout (sin boto3, sin latencia extra):
        |  {"_aws":{...Namespace:"UTEC/BankAttrition/Online", Dimensions:[["ModelVersion"]]},
        |   "ModelVersion":"2", "HighRisk":1, "Probability":0.81}
        v
  CloudWatch Logs --(extraccion EMF, ~1 min)--> metrica HighRisk{ModelVersion=2}
        |
        v  por minuto: rate = Average(HighRisk), n = SampleCount(HighRisk)
  Alarma online-model-high-risk:  IF(n >= 30, rate, 0) > 0.22  en 2 de 2 minutos
        |                                   |
        | OK / sin datos (notBreaching)     | ALARM
        v                                   v
  a los 5 min: 100 % -> v2          CodeDeploy STOP_ON_ALARM -> rollback:
  (despliegue exitoso)              alias "live" vuelve 100 % a la Version N (modelo v1)
```

Orden: **deploy -> hook de pre-calentamiento -> 10 % -> alarmas -> 100 %**. El hook existe desde el
[incidente del 08/12/2026](../incidentes/2026-12-08-rollback-cold-start.md): sin él, el *cold start*
de la versión nueva (descarga del modelo desde MLflow, hasta 29 s) caía sobre el 10 % de usuarios,
disparaba `online-lambda-errors` y CodeDeploy revertía una versión sana.

## Piezas

| Pieza | Dónde | Qué hace |
|---|---|---|
| Pre-calentamiento | [`src/attrition/serving/prewarm_hook.py`](../../src/attrition/serving/prewarm_hook.py) + `PrewarmHookFunction` en `online.yaml`; ruta `{"warmup": true}` en [`lambda_handler.py`](../../src/attrition/serving/lambda_handler.py) | Hook `BeforeAllowTraffic`: calienta `PrewarmConcurrency` entornos de la versión nueva antes del canary; no emite métricas `HighRisk` (no ensucia la compuerta) |
| Métrica por predicción | [`src/attrition/serving/metrics.py`](../../src/attrition/serving/metrics.py), llamada desde `/predict` | Registro EMF con `HighRisk` (1 si segmento `alto`, es decir prob >= `scoring.segments.alto` = 0.35) y `Probability`, dimensión `ModelVersion` = versión que respondió. Activa por defecto solo en Lambda (`PREDICTION_METRICS_ENABLED`) |
| Umbral | [`config/model.json`](../../config/model.json) | `max_high_risk_rate` y `min_predictions`, versionados junto a la versión del modelo |
| Alarma | [`infra/cloudformation/online.yaml`](../../infra/cloudformation/online.yaml), `ModelHighRiskAlarm` | Metric math sobre la versión desplegada; solo existe si `ModelVersion` no está vacío |
| Rollback | `DeploymentGroup.AlarmConfiguration` del mismo template | Junto a `online-lambda-errors` y `api-5xx`; `AutoRollbackConfiguration` con `DEPLOYMENT_STOP_ON_ALARM` |
| Tráfico de demo | `make traffic` ([`scripts/traffic.py`](../../scripts/traffic.py)) | N requests en M minutos con clientes reales del OOT; imprime el reparto por `version_modelo` y su tasa de "alto" |

## Por qué la alarma mira solo la versión nueva

La dimensión `ModelVersion` separa las métricas de cada modelo. La alarma se crea con
`ModelVersion = <la versión que se despliega>`, así que durante el canary solo ve el 10 % de
tráfico que atiende el modelo nuevo; el 90 % del modelo anterior no diluye la señal.

## Cómo se calculó el umbral

- Baseline: se cargó `models:/bank-attrition/1` del registry local (`mlflow.db`) y se puntuó el
  holdout del entrenamiento (split 80/20 estratificado, semilla 42, 11 200 clientes de 202408):
  **12.49 %** cae en el segmento "alto" (12.53 % en el OOT 202408, 14 000 clientes). Pasando
  300 clientes del OOT por la API local con `make traffic` se obtuvo 12.0 %, consistente.
- Umbral = baseline × 1.75 = 0.2186 -> **0.22** (tope 0.95). Margen para la variación normal entre
  meses, pero un modelo que casi duplica la proporción de "alto" se revierte.
- Si se promueve un modelo **calibrado** (protocolo train/valid/test, #28), recalcular el umbral
  con su tasa de "alto" (× 1.75): el último entrenamiento da 13.0 % en test y 13.1 % en el OOT
  -> ~0.23, por encima de 0.22. Producción (v1) no cambia, así que `config/model.json` se queda en 0.22.
- `min_predictions = 30`: con p = 0.125 y 30 predicciones/min, la probabilidad de superar 0.22 por
  azar en un minuto es ~7 %; exigir 2 minutos seguidos la baja a ~0.5 %. Un modelo con 40 % de
  "alto" se detecta con ~98 % de probabilidad por minuto.

## Demo

```bash
# 1) PR que cambia "version" en config/model.json -> merge -> CD inicia el canary
# 2) mientras corre (5 min):
make traffic                                   # 1500 requests en 5 min (~5 req/s, ~30/min al canary)
make traffic DRY_RUN=1                          # solo muestra el plan y un payload de ejemplo
# 3) consola: CodeDeploy > Deployments (estado, rollback) y CloudWatch > Alarms > online-model-high-risk
```

## Límites conocidos

- **Poco tráfico**: si la versión nueva recibe menos de `min_predictions` por minuto, la alarma no
  dispara (por diseño). Sin `make traffic` u otro tráfico real, la compuerta no tiene datos.
- **Retraso de la métrica**: EMF tarda ~1 minuto en convertirse en métrica y la alarma necesita
  2 minutos completos; con un canary de 5 min la decisión llega hacia el minuto 3-4. Para más
  margen: `CodeDeployDefault.LambdaCanary10Percent10Minutes`.
- La alarma solo vigila durante el traffic shifting; después del 100 % sigue notificando por SNS,
  pero ya no revierte.
- El umbral mide la **distribución** de las predicciones, no su exactitud (las etiquetas reales
  llegan meses después). Detecta modelos descalibrados o rotos, no una pérdida sutil de AUC.
- La primera vez que se despliega este template se crea la alarma (estado `INSUFFICIENT_DATA`,
  que CodeDeploy no considera ALARM).
