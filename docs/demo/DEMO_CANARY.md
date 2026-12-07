# Demo en vivo del canary del modelo (3 terminales)

Muestra en vivo cómo un modelo nuevo entra a producción con **canary 10 % / 10 min** de CodeDeploy
sobre el alias `live` de la Lambda y cómo la **compuerta de calidad** (alarma
`utec-bank-attrition-prod-online-model-high-risk`) decide sola:

| Escenario | Modelo nuevo | Qué pasa | Resultado |
|---|---|---|---|
| A | `buena`: mismos artefactos que v1, re-registrados como versión nueva | 10 % del tráfico lo responde la versión nueva, alarmas en OK | `Canary terminado: promoted` |
| B | `mala`: v1 con la probabilidad inflada `p' = 0.5 + 0.5·p` | Responde **200** (no hay 5XX ni errores Lambda), pero ~100 % de sus predicciones son "alto" | `model-high-risk: ALARM` -> `Canary terminado: rolled_back` |

Diseño del canary y de la alarma: [`docs/mlops/canary_modelo.md`](../mlops/canary_modelo.md). Esta
demo usa el mismo mecanismo pero lanza el canary **sin PR** (update directo del stack), para que
quepa en la sesión.

## 0. Preparación (T-30 min)

```bash
aws sso login --profile mlops-labs
export AWS_PROFILE=mlops-labs
make mlflow-start                       # la Lambda carga el modelo desde MLflow
make canary-watch CURRENT=1             # debe terminar con "v1 100%" y las 3 alarmas en OK
```

Registrar los dos modelos demo **una sola vez** (no mueven `@champion`/`@challenger`; quedan
etiquetados `demo=buena` / `demo=mala`):

```bash
make demo-model KIND=mala DRY_RUN=1     # opcional: valida sin registrar (carga como la API)
make demo-model KIND=buena              # imprime NEW_VERSION=2  (anotar)
make demo-model KIND=mala               # imprime NEW_VERSION=3  (anotar)
```

Salida esperada de `mala` (sobre el OOT local de 14 000 clientes):

```
Tasa 'alto' en OOT local (14000 clientes): v1=12.5% -> mala=100.0% (umbral de la alarma: 0.22)
Chequeo de carga como la API (proceso aislado): {'model': 'InflatedRiskModel(floor=0.5, base=Pipeline)', 'prob': 0.773823, 'segmento': 'alto'}
Registrada bank-attrition v3 (demo=mala). Aliases sin cambios.
```

Requisitos: el stack online en `UPDATE_COMPLETE` y **ningún CD corriendo** (un merge a `master`
durante la demo dispararía otro update del mismo stack).

## 1. Las 3 terminales

Abrir las tres con `export AWS_PROFILE=mlops-labs` en la raíz del repo.

| Terminal | Comando | Qué muestra |
|---|---|---|
| T1 tráfico | `make traffic-live` | Una línea por request: qué modelo respondió, segmento y latencia. 8 req/s (Ctrl-C para parar) y un resumen por minuto. |
| T2 monitor | `make canary-watch` | Cada 5 s: estado del deployment, reparto del alias `live` (traducido a versión del **modelo**), las 3 alarmas y el estado del stack. Termina solo. |
| T3 lanzador | `make canary-demo VERSION=N` | Lanza el canary (update-stack) y pre-calienta la versión nueva. |

Orden: **T1 primero** (calienta la API ~1 min antes; el primer request en frío tarda ~20 s),
luego **T2** (espera un deployment nuevo) y al final **T3**.

¿Por qué 8 req/s? La alarma solo cuenta minutos con **>= 30 predicciones** de la versión nueva
(`min_predictions`). Con 10 % de canary: 8 req/s -> ~48/min; a 5 req/s serían ~30/min, justo en
el límite (algunos minutos quedarían bajo 30 y la alarma no decidiría). El stage de API Gateway
permite 10 req/s.

### Escenario A: modelo bueno -> promoted (~12-13 min)

```bash
# T1
make traffic-live
# T2
make canary-watch
# T3
make canary-demo VERSION=2
```

Salida esperada:

```
# T1
0388 · 200 · modelo v1 · bajo  ·   131 ms · 667f7aa4-64b0-47f0-9083-e8901d96439b
0389 · 200 · modelo v2 · alto  ·   142 ms · 0e9e5fe6-73a9-446d-bf71-86a750db5324
--- min 4: v1=431 (90%, alto 13%) | v2=49 (10%, alto 12%) | errores 0

# T2
Deployment d-XXXXXXXXX (CodeDeployDefault.LambdaCanary10Percent10Minutes) creado 19:31:02
19:31:05 · Canary: InProgress · live: v1 90% / v2 10% · api-5xx: OK · lambda-errors: OK · model-high-risk: OK · stack: UPDATE_IN_PROGRESS
...
19:41:10 · Canary: Succeeded · live: v2 100% · ... · stack: UPDATE_IN_PROGRESS

Canary terminado: promoted
Modelo sirviendo en live: v2 100% (Lambda version 14)
Stack utec-bank-attrition-online: UPDATE_COMPLETE
```

Tiempos: ~1-2 min de CloudFormation (actualiza la función, publica la versión, actualiza alarma y
deployment group) + 10 min de canary + ~1 min para cerrar el stack.

Al terminar, producción **queda en v2** (mismos artefactos que v1, así que es inocuo). Se puede
seguir con el escenario B sobre v2 o volver antes con `make canary-restore`.

### Escenario B: modelo malo -> rolled_back (~7-10 min)

```bash
# T1 (si se paró)  make traffic-live
# T2               make canary-watch
# T3               make canary-demo VERSION=3
```

Salida esperada:

```
# T1: las respuestas de v3 son todas "alto" y 200
0512 · 200 · modelo v3 · alto  ·   138 ms · ...
--- min 3: v1=433 (90%, alto 12%) | v3=47 (10%, alto 100%) | errores 0

# T2
19:52:40 · Canary: InProgress · live: v2 90% / v3 10% · api-5xx: OK · lambda-errors: OK · model-high-risk: OK · stack: UPDATE_IN_PROGRESS
19:55:45 · Canary: InProgress · live: v2 90% / v3 10% · api-5xx: OK · lambda-errors: OK · model-high-risk: ALARM · stack: UPDATE_IN_PROGRESS
   ↳ model-high-risk: OK -> ALARM: Threshold Crossed: 2 out of the last 2 datapoints [1.0 ..., 1.0 ...] were greater than the threshold (0.22) ...
19:56:10 · Canary: Stopped · live: v2 100% · ... · stack: UPDATE_ROLLBACK_IN_PROGRESS

Canary terminado: rolled_back · Deployment stopped because one or more alarms were activated ...
Modelo sirviendo en live: v2 100% (Lambda version 14)
19:56:15 · stack: UPDATE_ROLLBACK_IN_PROGRESS
Stack utec-bank-attrition-online: UPDATE_ROLLBACK_COMPLETE
```

(Si se hizo `make canary-restore` antes, el modelo base es v1 en vez de v2.)

Tiempos: ~1-2 min de CloudFormation; la métrica EMF llega a CloudWatch con ~1 min de retraso; la
alarma necesita **2 minutos completos** seguidos con tasa > 0.22 (el primer minuto del canary suele
ser parcial y cuenta como 0) -> ALARM hacia el **minuto 3-5 del canary**; CodeDeploy devuelve el
100 % al modelo anterior en segundos y CloudFormation termina el rollback del stack en ~2-4 min.

## 2. Qué decir (guion corto)

1. "T1 es tráfico real de clientes del OOT: cada línea dice qué versión del modelo respondió. Hoy
   todo lo responde v1."
2. "En T3 despliego una versión nueva del registry. No cambia la imagen ni el código, solo el
   parámetro `ModelVersion`: CloudFormation publica una versión nueva de la Lambda y CodeDeploy le
   manda el 10 % del tráfico durante 10 minutos." (Ver en T1 las primeras líneas `modelo v2`.)
3. "CodeDeploy vigila 3 alarmas: 5XX de la API, errores de la Lambda y la **calidad del modelo**:
   la tasa de predicciones de alto riesgo de ESA versión, que la API publica como métrica EMF
   (dimensión `ModelVersion`)."
4. A: "Las tres en OK durante 10 minutos -> promoted, 100 % a v2, sin intervención."
5. B: "Este modelo responde 200 y rápido: un health check o un monitoreo de 5XX lo dejarían pasar.
   Pero marca a todos como alto riesgo (100 % vs 12.5 % del baseline, umbral 22 %). Dos minutos
   seguidos sobre el umbral -> ALARM -> CodeDeploy corta el canary y hace rollback; CloudFormation
   revierte el stack solo. Solo el 10 % del tráfico vio el modelo malo durante ~4 minutos."
6. "En producción esto mismo se dispara con un PR que cambia `config/model.json` (ver
   `docs/mlops/canary_modelo.md`); hoy lo lancé directo para no esperar el CI."

## 3. Qué hace cada herramienta (y garantías)

- `make demo-model KIND=buena|mala` (`scripts/register_demo_model.py`): crea una versión nueva de
  `bank-attrition`. `buena` = `create_model_version` con el mismo `source`/`run_id` que v1. `mala` =
  `InflatedRiskModel(v1)` guardado con `mlflow.sklearn` + cloudpickle **por valor** (la clase viaja
  en el pickle; la imagen de la Lambda no necesita código nuevo), en un run del experimento
  `bank-attrition-demo-canary`. Antes de registrar lo recarga con `mlflow.sklearn.load_model` en un
  proceso aislado y predice `examples/request.json`, igual que la API. Tags: `demo`,
  `demo_source_version`, `validation_status=demo` (+ `demo_distortion` en la mala). No toca
  aliases. Las credenciales de MLflow salen del stack MLflow + Secrets Manager solo al entorno del
  proceso; no se imprimen.
- `make canary-demo VERSION=N` (`scripts/canary_demo.py`): `update-stack` con
  `UsePreviousTemplate` y `UsePreviousValue` en todos los parámetros (imagen, MLflow, umbrales...)
  salvo `ModelVersion=N` y `DeploymentPreference=CodeDeployDefault.LambdaCanary10Percent10Minutes`.
  Usa el rol de ejecución que ya tiene asociado el stack. Si el stack ya sirve `N` no hace nada.
  Luego invoca una vez la versión nueva de la Lambda **directo** (no por el alias `live`, así no
  cuenta en las alarmas del alias) con un `POST /predict`, para que el canary no arranque en frío.
- `make canary-watch` (`scripts/canary_watch.py`): solo lectura (CodeDeploy, Lambda, CloudWatch,
  CloudFormation). La versión del modelo de cada versión de la Lambda se lee de su variable
  `MODEL_VERSION` (o de la `Description`: `... model bank-attrition/N ...`).
- `make traffic-live` (`scripts/traffic.py --live`): stdlib; `TRAFFIC_RATE=8`, `N=<tope>`. El modo
  resumen (`make traffic`) sigue igual.
- `make canary-restore`: `canary-demo` con la versión de `config/model.json` y
  `CodeDeployDefault.LambdaAllAtOnce` (sin canary, ~2-3 min).

Por qué el rollback es automático (verificado en `infra/cloudformation/online.yaml`): el alias
`live` tiene `UpdatePolicy: CodeDeployLambdaAliasUpdate` y el deployment group tiene
`AutoRollbackConfiguration` (`DEPLOYMENT_FAILURE`, `DEPLOYMENT_STOP_ON_ALARM`) con las 3 alarmas.
Cuando una alarma se activa, CodeDeploy detiene el deployment y vuelve el alias a la versión
anterior; el update del recurso `LiveAlias` falla y CloudFormation hace rollback de todo el stack
(`ModelVersion` y `DeploymentPreference` vuelven a sus valores previos, la alarma de calidad vuelve a
mirar la versión anterior). Las versiones publicadas de la Lambda se conservan
(`DeletionPolicy: Retain`), pero el alias ya no las usa.

## 4. Limpieza

```bash
make canary-restore        # vuelve a config/model.json (v1) con AllAtOnce; si ya está en v1 no hace nada
make canary-watch CURRENT=1   # confirmar "v1 100%" y alarmas OK
```

- Tras el escenario B (rollback) el stack ya vuelve solo al modelo anterior.
- Tras el escenario A (promoted) producción queda en la versión demo hasta `make canary-restore` o
  hasta el próximo CD desde `master` (también usa `config/model.json`).
- `canary-restore` deja `DeploymentPreference=AllAtOnce` en el stack; el próximo CD vuelve a pasar
  el canary de 5 min.
- Las versiones demo (2 y 3) quedan en el registry con tag `demo` y sin alias: inofensivas. Si se
  quieren borrar: UI de MLflow > Models > bank-attrition > versión > Delete.
- Parar T1 (Ctrl-C) para no seguir generando invocaciones.

## 5. Riesgos y plan B

| Riesgo | Mitigación |
|---|---|
| Cold start ~20 s de la versión nueva (timeout 29 s): si pasara de 29 s daría 5XX/errores y un rollback "por infraestructura" del modelo bueno | `canary-demo` pre-calienta la versión nueva; T1 arranca con un request secuencial. Si ocurre, explicarlo (también es el canary funcionando) y repetir. |
| Menos de 30 predicciones/min de la versión nueva (la alarma no decide y el modelo malo se promovería) | Mantener T1 a 8 req/s todo el canary; ver en T1 el resumen por minuto (`vN=~48`). |
| Un CD de `master` en paralelo | No mergear durante la demo; `canary-demo` se niega si el stack está `*_IN_PROGRESS`. |
| MLflow detenido | `make mlflow-start` en la preparación; sin MLflow la versión nueva no carga el modelo (503 -> rollback). |
| Sin tiempo para 2 escenarios | Hacer solo el B (más ilustrativo, ~8 min) y mostrar el A con la evidencia del CD (canary 5 min Succeeded). |
