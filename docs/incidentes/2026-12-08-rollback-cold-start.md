# Postmortem: rollback automático del canary por *cold start* (08/12/2026)

| | |
|---|---|
| **Fecha** | 08/12/2026, 01:21-01:23 (hora de Lima, UTC-5) |
| **Severidad** | Baja: degradación parcial de ~2 min, sin caída del servicio |
| **Servicio** | API online (`utec-bank-attrition-prod-online`, alias `live`) |
| **Detección** | Automática: alarma `utec-bank-attrition-prod-online-lambda-errors` |
| **Mitigación** | Automática: CodeDeploy detuvo el canary e hizo rollback (sin intervención manual) |
| **Corrección** | Hook `BeforeAllowTraffic` de pre-calentamiento (PR `fix/canary-prewarm-hook`) |
| **Formato** | *Blameless*: se analiza el sistema, no a las personas |

## Resumen

El CD del PR #39 (el batch pasa a usar la versión fija del modelo de `config/model.json`) volvió a
desplegar el stack online con la imagen nueva `19d7bf7`. Como cambió `ImageTag`, CloudFormation
publicó la **versión 19** de la Lambda (mismo modelo `bank-attrition/2`) y CodeDeploy inició el
canary `LambdaCanary10Percent10Minutes` (deployment **d-9RGTWNZ8N**). La versión 19 no tenía
ningún entorno caliente: las primeras solicitudes del 10 % de tráfico pagaron el *cold start*
completo (arranque de la imagen + descarga del modelo desde MLflow) y 5 de ellas superaron el
*timeout* de 29 s. La alarma de errores del alias `live` pasó a ALARM, CodeDeploy detuvo el
canary y devolvió el 100 % del tráfico a la versión 18 en ~2 s. El código de la versión 19 era
correcto: una vez caliente respondió 200 en ~35 ms.

## Línea de tiempo (Lima)

| Hora | Evento | Fuente |
|---|---|---|
| 01:21:29 | CloudFormation crea el deployment **d-9RGTWNZ8N**: 10 % de `live` -> versión 19 | CodeDeploy |
| 01:21 | Versión 19: `INIT_REPORT Init Duration: 9999.56 ms Phase: init Status: timeout` y luego `Duration: 29000.00 ms Status: timeout` | CloudWatch Logs |
| 01:21 | **5 errores** en `live` (todos de la versión 19), 5 respuestas 5xx en la API | `AWS/Lambda Errors`, `AWS/ApiGateway 5xx` |
| 01:22-01:23 | La versión 19, ya caliente, responde 200 (33 de sus 38 invocaciones OK) | `ExecutedVersion=19` |
| 01:22:51 | Alarma `online-lambda-errors` OK -> **ALARM** (umbral >= 1 error en 1 de 2 min) | Historial de la alarma |
| 01:23:09 | CodeDeploy detiene d-9RGTWNZ8N (`ALARM_ACTIVE`, `DEPLOYMENT_STOP_ON_ALARM`) | CodeDeploy |
| 01:23:10-01:23:11 | Rollback automático **d-WFOV4PZ8N** Succeeded: 100 % a la versión 18 | CodeDeploy |
| después | `LiveAlias` UPDATE_FAILED -> stack `UPDATE_ROLLBACK_COMPLETE`; el job "Deploy CloudFormation (production)" falla y el smoke test se omite | CloudFormation, GitHub Actions |
| 01:24:51 | Alarma vuelve a OK | Historial de la alarma |

El stack **batch** del mismo CD se desplegó bien (task definition rev. 19 con `MODEL_VERSION=2`).

## Impacto

- **5 solicitudes con error** (5xx por *timeout*) de ~490 que recibió la API entre 01:21 y 01:22
  (~1 %), concentradas en el primer minuto del canary. Solo el 10 % del tráfico iba a la versión
  nueva.
- **Sin caída:** la versión 18 (modelo v2) siguió sirviendo el 90 % y, tras el rollback, el 100 %.
  El modelo servido no cambió en ningún momento.
- El despliegue de la imagen nueva al online quedó pendiente (la versión 18 sigue en `live`)
  hasta el próximo CD.

## Causa raíz

1. **El canary mandaba tráfico real a una versión fría.** Cada versión nueva de Lambda arranca sin
   entornos; el primero que recibe una solicitud hace el *init* (importar el stack científico de
   una imagen de contenedor recién descargada) y carga el modelo desde MLflow (EC2). Medido antes:
   ~19-22 s; en la promoción v1 -> v2 de las 00:30 las primeras respuestas tardaron 11-12 s.
2. **Esta vez superó el límite.** El *init* agotó sus 10 s (`Status: timeout`), Lambda lo repitió
   dentro de la invocación y, sumado a la descarga del modelo, la invocación llegó a los 29 s
   (máximo posible: el *timeout* de integración de API Gateway HTTP API es ~30 s). Al hacer
   *timeout*, Lambda reinicia el entorno y se pierde lo avanzado, así que las solicitudes
   concurrentes de ese minuto también fallaron.
3. **La herramienta de la demo sí pre-calentaba, el CD no.** `scripts/canary_demo.py` invoca la
   versión nueva antes de mover tráfico (`--prewarm`); el CD dependía de que el *cold start*
   entrara en 29 s.

## Detección y respuesta (lo que funcionó)

- La alarma `online-lambda-errors` (alias `live`, >= 1 error/min) está en el `AlarmConfiguration`
  del deployment group: CodeDeploy la vigiló durante el canary y **detuvo el despliegue y
  revirtió solo**, ~1 min 40 s después de empezar. CloudFormation revirtió el stack y el CD quedó
  en rojo: el sistema falló de forma segura y visible.
- El canary limitó el impacto al 10 % del tráfico. Con `AllAtOnce`, el 100 % de las solicitudes
  de ese minuto habría pagado el *cold start*.

## Corrección

**Hook `BeforeAllowTraffic` de CodeDeploy** (`infra/cloudformation/online.yaml`,
`src/attrition/serving/prewarm_hook.py`). Flujo nuevo de cada despliegue del alias `live`:

```
versión nueva publicada -> hook de pre-calentamiento -> 10 % (canary) -> alarmas -> 100 %
                              | no calienta en 8 min
                              v
                           Failed: el deployment falla SIN haber mandado tráfico
```

1. CodeDeploy invoca `CodeDeployHook_utec-bank-attrition-prod-online-prewarm` antes de mover
   tráfico (también con `AllAtOnce`).
2. El hook lee la versión destino del AppSpec del deployment (`get_deployment` +
   `get_application_revision` -> `TargetVersion`) e invoca **esa versión directo**
   (`Qualifier=19`), no el alias: los errores o *timeouts* del calentamiento no cuentan en la
   alarma de `live` ni en las métricas de calidad del modelo.
3. El payload `{"warmup": true}` lo atiende `lambda_handler.handler` sin pasar por API Gateway:
   carga el modelo en un hilo y espera como máximo lo que le queda de tiempo menos 3 s. Si el
   modelo aún no cargó responde `model_loaded: false` **sin llegar al timeout** (el entorno no se
   reinicia y la siguiente invocación sigue esperando la misma carga).
4. Tres invocaciones en paralelo (`PrewarmConcurrency`) reintentan hasta que tres entornos
   responden `model_loaded: true`; entonces el hook reporta `Succeeded` y empieza el canary. Si no
   lo logran en `PrewarmTimeoutSeconds` (480 s) reporta `Failed`: CodeDeploy falla el deployment
   sin tráfico y CloudFormation revierte el stack.
5. En un deployment de *rollback* el hook responde `Succeeded` al instante: el rollback reusa el
   AppSpec del deployment fallido y nunca debe quedar bloqueado.

**Por qué no cargar el modelo en el *init*.** La carga ya es perezosa (no ocurre al importar). El
*init* de Lambda tiene un tope de 10 s y si lo supera se repite dentro de la invocación, así que
moverle la descarga del modelo lo habría empeorado. El *timeout* del *init* de este incidente
viene de importar el stack científico en una imagen recién descargada; el hook absorbe ese costo
y el de la carga fuera del tráfico de usuarios.

## Cómo verificarlo tras el merge

1. El CD despliega el stack online (crea la función del hook y su rol).
2. En CodeDeploy, el deployment nuevo muestra el evento **BeforeAllowTraffic: Succeeded** antes
   de *AllowTraffic*.
3. Logs del hook (`/aws/lambda/CodeDeployHook_utec-bank-attrition-prod-online-prewarm`):
   `prewarm inicio` con la versión destino, intentos con `model_loaded` y `prewarm fin` con
   `status: Succeeded`.
4. Durante el canary, `Errors` del alias `live` = 0 y la alarma `online-lambda-errors` en OK.

## Lecciones

- **Un canary sin pre-calentamiento mide el *cold start*, no la versión nueva.** La alarma hizo
  lo correcto con la información que tenía, pero revirtió una versión sana.
- Lo que la demo hacía "a mano" (`--prewarm`) tenía que estar en el camino automático (CD).
- Un *timeout* de Lambda pierde el trabajo hecho; un calentamiento debe cortar antes del límite
  y reintentar, no esperar a que Lambda lo mate.
- Las salvaguardas (canary 10 %, alarmas en el deployment group, rollback automático del stack)
  funcionaron en real: 0 intervención manual, ~1 % de solicitudes afectadas.

## Riesgos y pendientes

- Un entorno **nuevo por escalado** durante el canary o en régimen normal aún paga el *cold
  start*. Eliminarlo del todo requiere *provisioned concurrency* (parámetro
  `ProvisionedConcurrency`, con costo fijo).
- El hook agrega hasta ~1-8 min a cada despliegue del alias (normalmente ~30-60 s).
