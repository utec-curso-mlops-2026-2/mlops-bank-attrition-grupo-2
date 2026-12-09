---
title: "Predicción de fuga de clientes de UTEC Bank - Solución MLOps de punta a punta"
subtitle: "Trabajo Integrador - Curso MLOps - UTEC Posgrado"
author: |
  Grupo 2: Max Houston Ramirez Martel (Data Scientist y DevOps Engineer)\
  y Alexander Rodríguez Carreño
date: "Diciembre 2026"
lang: es
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
---

<!--
Generar el PDF (máx. 10 páginas sin anexos):  ./docs/informe/build_pdf.sh
Sin LaTeX (p.ej. Windows):  pip install pypandoc_binary typst && python docs/informe/build_pdf_typst.py
Las capturas aún no tomadas se renderizan como recuadros "Captura pendiente" (filtro
docs/informe/pendientes.lua). Al guardarlas en docs/evidencias/img/ con el nombre indicado y
volver a ejecutar el script, aparecen en el PDF. Lista completa: docs/evidencias/README.md.
-->

# 1. Resumen ejecutivo

**Para:** Gerente del Segmento Personas · **De:** Grupo 2 (MLOps) · **Asunto:** modelo de fuga en producción

**El problema.** La fuga (attrition) del segmento personas creció en el último año y afecta su
rentabilidad. En la base histórica, **15.5 % de los clientes fugó en los 6 meses siguientes**.
Contactar a todos es caro; contactar al azar desperdicia la mayor parte del presupuesto.

**La solución, ya operando en AWS.** Un modelo asigna a cada cliente una **probabilidad de fuga
a 6 meses** y se consume de dos formas:

- **Campaña mensual (batch):** el día 1 de cada mes a las 06:00 (hora de Lima) se genera
  automáticamente en S3 la lista de clientes ordenada por riesgo, con decil, segmento
  (alto/medio/bajo), **oferta de retención sugerida** y versión del modelo. La última corrida
  puntuó a los **14 000 clientes en 42 segundos**.
- **Atención en canales (online):** el sistema del asesor consulta un servicio web y obtiene en
  ~0.5 s la probabilidad, el segmento y la oferta sugerida del cliente.

**Resultados** (clientes que el modelo no vio durante el entrenamiento):

| Si contactamos al... | ...capturamos este % de las fugas | vs. contacto al azar |
|---|---|---|
| 10 % de clientes de mayor riesgo | **40.6 %** | 4.1 veces más eficiente |
| 20 % de clientes de mayor riesgo | **59.9 %** | 3.0 veces más eficiente |

En el mes de aplicación (14 000 clientes) esto equivale a llegar a **~1 300 de las ~2 165 fugas
esperadas contactando solo a 2 800 clientes**. Con supuestos conservadores (25 % de efectividad
de la oferta, S/ 500 de margen anual por cliente, S/ 10 por contacto) la campaña retendría
**~324 clientes/mes (vs. ~108 al azar)**, con un beneficio neto estimado de **S/ 134 000
mensuales** (§4.4; supuestos a validar con Finanzas).

**Confiabilidad.** Cada versión del modelo queda registrada y auditada y solo pasa a producción
si supera umbrales mínimos de calidad. Cada mes se compara la población actual con la de
entrenamiento y se envía una alerta por correo si cambia de forma relevante: el mes actual está
**estable**. Las alertas ya se probaron en real (un correo por latencia alta llegó durante el
despliegue).

**Costo.** ~USD 1.2 por día con todo encendido; entre usos se apaga el servidor de experimentos.
La alerta de presupuesto (USD 20) mide la cuenta AWS **compartida por todo el curso**, no solo
este proyecto: marca USD 66 por recursos de otros equipos, mientras que el gasto propio es de
pocos dólares. Que la alerta haya saltado confirma que el aviso funciona.

**Siguientes pasos.** (1) Piloto de campaña con grupo de control para medir la efectividad real
de las ofertas; (2) incorporar las fugas reales a los 6 meses para medir el desempeño en
producción; (3) evolucionar la oferta sugerida hacia un modelo de *next-best-offer*.

\newpage

# 2. Problema de negocio y criterio de éxito

**Objetivo analítico:** clasificación binaria `ATTRITION` (1 = el cliente fuga en los 6 meses
posteriores al mes de referencia) a partir de 6 meses de historia del cliente (productos,
saldos, uso de canales) y de sus requerimientos/reclamos. **Consumo:** (a) batch mensual
priorizado para campañas; (b) consulta online en el contact center.

**Criterios de éxito** (definidos antes de modelar, codificados en `config/config.yaml`):

| Tipo | Criterio | Umbral | Modelo en producción (v2) |
|---|---|---|---|
| Discriminación | AUC en test | >= 0.70 | **0.839** |
| Separación | KS en test | >= 0.30 | **0.514** |
| Sobreajuste | AUC train - AUC test | <= 0.05 | 0.038 |
| Negocio | % de fugas capturadas en top 20 % | >= 50 % | **59.9 %** |
| Operación | Batch programado escribe en S3; API devuelve versión del modelo; drift reportado | - | Cumplido y evidenciado (§6-§7, anexo) |

Los tres primeros forman la **compuerta de validación** del Model Registry, que todo modelo debe
superar antes de llegar a producción.

# 3. Datos, features y Feature Store

**Fuentes** (Kaggle *Bank Attrition Detection*): `train_clientes_sample.csv` (56 000 clientes,
con target), `train_requerimientos_sample.csv`, `oot_clientes_sample.csv` (14 000 clientes del
mes de aplicación, sin target), `oot_requerimientos_sample.csv` y el diccionario.

**Versionamiento (R3).** Los datos **no** están en Git (`.gitignore`); viven en
`s3://<bucket>/raw/<yyyymm>/` (bucket con *versioning* y cifrado; `attrition upload-raw`). Cada
run de MLflow registra la URI y el **SHA-256** de cada archivo y un `data_version`
(`202408-e2bd96e2ac84`), de modo que cualquier modelo se puede reconstruir con los mismos datos.

**Hallazgo de calidad.** La muestra de train trae `CODMES = 201208`, pero el diccionario indica
que el mes de referencia es 202408 (requerimientos en 202403-202408). Se corrige con un alias
declarativo en config (`codmes_aliases: {201208: 202408}`) en lugar de parchar el código.

**Feature engineering** (`src/attrition/features.py`, funciones puras; **la misma**
`build_features` en entrenamiento, batch y API): 144 variables.

| Grupo | Ejemplos | N |
|---|---|---|
| Estáticas | EDAD, ANTIGUEDAD, FLG_NOMINA, rangos de ingreso/saldo/productos (+ versión ordinal) | 11 |
| Series de 6 meses (saldos, seguro, accesos a 3 canales, entidades, saldo en otras entidades) | media, desv., min, max, pendiente, último/media, delta, reciente vs. antiguo, meses activos + valores crudos | 114 |
| Requerimientos en [mes0-5, mes0] | total, por tipo y producto; productos/submotivos distintos; recencia | 19 |

Como pide la guía, los requerimientos se cuentan por cliente en el mes de corte (`CODMES`) y los
cinco anteriores, se agregan **antes** de unir con clientes y quien no registra eventos queda en
0; los posteriores al mes de corte se descartan. IDs y fechas no son predictores. **Se excluye
DICTAMEN siguiendo la guía: es el resultado del requerimiento y puede no estar disponible al
momento de puntuar (riesgo de fuga).** Costo medido: AUC test 0.8394 -> 0.8391 (-0.0003); el
modelo apenas lo usaba (0.5 % de la ganancia, mejor variable en el puesto 72). La
imputación (mediana) y el *one-hot encoding* se ajustan **solo con train** dentro de un
`Pipeline` de scikit-learn que viaja con el modelo registrado.

**Feature Store (opcional).** `attrition publish-features` crea un Feature Group de **SageMaker
Feature Store** (online + offline) con el esquema derivado de `build_features` e ingesta las
features del periodo; existe la plantilla `sagemaker-feature-store.yaml`. Por costo y tiempo
**no se desplegó** en la cuenta del curso: train, batch y API comparten las features a través de
la misma función versionada en el paquete (no por un store).

# 4. Modelado

## 4.1 Proceso (R2)

Pipeline modular y parametrizado (`attrition train`): cruce clientes + requerimientos -> features
-> split estratificado train / valid / test 60/20/20 (semilla 42) -> preprocesamiento ajustado en
train -> 4 algoritmos (+ LightGBM optimizado con Optuna, 15 trials, CV 3-fold solo en train, runs
anidados) -> selección (valid) -> calibración (valid) -> evaluación final (test) -> scoring del
OOT. Rutas, semillas, hiperparámetros, umbrales y espacio de búsqueda viven en
`config/config.yaml`. **Criterio de selección:** máximo AUC en validación entre los modelos con
`AUC_train - AUC_valid <= 0.05`. **El test (20 %) es intocable:** no interviene en la selección
ni en la calibración; se evalúa una sola vez con el modelo final, para reportar y para la
compuerta del registry. **Calibración:** los segmentos alto/medio usan umbrales absolutos de
probabilidad (0.35 / 0.15), así que el modelo elegido se calibra con Platt (sigmoide) sobre
valid y se verifica en test (Brier, ECE y tasa real por segmento; la compuerta exige
ECE <= 0.05). **Métricas de negocio:** precisión, recall, F1 y matriz de confusión se miden al
contactar el top 20 % de mayor riesgo (la acción comercial real), en lugar del umbral 0.5, que
no tenía sentido con una tasa de fuga de ~15 %.

## 4.2 Resultados (último entrenamiento, protocolo train/valid/test; test de 11 200 clientes)

Split 33 600 / 11 200 / 11 200. Selección por AUC en valid; el test se evalúa una sola vez.

| Modelo | AUC train | AUC valid | Gap (train-valid) | KS valid | Captura top 20 % (valid) |
|------------------------------------|----------|----------|--------------------------|----------|--------------|
| Regresión logística | 0.801 | 0.797 | 0.004 | 0.465 | 54.5 % |
| Random Forest | 0.851 | 0.822 | 0.029 | 0.504 | 57.4 % |
| LightGBM | 0.869 | 0.836 | 0.033 | 0.519 | 60.1 % |
| HistGradientBoosting | 0.877 | 0.834 | 0.043 | 0.516 | 59.3 % |
| **LightGBM + Optuna (seleccionado)** | 0.877 | **0.838** | 0.039 | 0.519 | 60.3 % |

**Modelo final en test** (LightGBM + Optuna calibrado, sin DICTAMEN): AUC **0.839**, Gini 0.678,
KS 0.514, lift top 10 % 4.06 (captura 40.6 %), captura top 20 % **59.9 %**; al contactar el top
20 %: precisión 0.463, recall 0.599, F1 0.523 (corte de score 0.259). Con DICTAMEN el mismo
protocolo daba AUC 0.8394, KS 0.512, precisión/recall 0.459/0.594 y ECE 0.0077: la exclusión no
tiene costo material. Calibración: ECE 0.0106 -> **0.0088**, Brier 0.0967 -> 0.0966. Tasa real de
fuga por segmento en test: alto (13.2 % de clientes) **55.9 %**, medio (20.1 %) 22.1 %, bajo
(66.8 %) 5.5 %: los
umbrales absolutos ordenan bien el riesgo. Se usa Platt y no regresión isotónica porque esta
última es escalonada: dejaba solo 65 scores distintos y 483 clientes empatados en el corte, con un
"top 20 %" que en realidad era el 22 % (con Platt, el corte es exacto).
**El modelo final se entrena con el 60 %** y no se reajusta con train+valid: el calibrador debe
ajustarse con datos que el modelo no vio; el costo medido es ~0.002 AUC (0.839 vs 0.842 de la
corrida 80/20 anterior).

**Modelo en producción:** desde el 08/12/2026 la **API online sirve `bank-attrition` v2**
(`lightgbm_optuna` sin DICTAMEN, AUC test 0.8391), entrenada en AWS con `train.yml` y promovida
por canary (§6, caso real); reemplazó a la **v1 = HistGradientBoosting** con DICTAMEN (AUC test
0.8398, KS 0.516, lift top 10 % 4.0). Desde el PR #39 el **batch** también usa la versión de
`config/model.json` (tarea ECS rev. 19, `MODEL_VERSION=2`): batch y API sirven la misma v2 (las
columnas DICTAMEN solo se entregan a modelos previos que las esperan). Las cifras de
arriba son del entrenamiento local, idénticas a las de AWS. La
corrección del sesgo de selección surgió en revisión de pares: la v1 se eligió por AUC en test;
#25 pasó a elegir por CV sobre train y #28 (alexrc1025) a un split de validación dedicado que
además sirve para calibrar.

**Optuna (bonus B1).** Optimiza AUC por CV 3-fold solo sobre train (15 trials, runs anidados):
0.8316 -> 0.8333 (+0.0017); en valid, 0.8361 -> 0.8378 (+0.0017). La mejora es menor que la
diferencia entre algoritmos: el *feature engineering* aportó más que el *tuning*, algo habitual
en datos tabulares. Las variables más importantes (ganancia de LightGBM) son rango de saldo
pasivo, rango de ingreso, antigüedad y la tendencia del uso de canales (último mes vs. promedio).

## 4.3 Scoring del mes de aplicación (OOT 202408, corrida programada en AWS del 02/12/2026)

14 000 clientes puntuados con `models:/bank-attrition@champion` (v1): score medio 0.157
(coherente con la tasa histórica de 15.5 %); segmentos **alto (p >= 0.35) 1 754 (12.5 %)**,
medio (0.15-0.35) 2 993 (21.4 %), bajo 9 253 (66.1 %). El decil 1 va de 0.41 a 0.90 de
probabilidad. A los segmentos alto y medio se les sugiere una oferta por reglas configurables
(p. ej. "beneficio por traslado de nómina" si no tiene nómina): 4 680 clientes reciben una
oferta. En esa corrida "atención preferente" se activaba con reclamos no procedentes; ahora se
activa con 2 o más reclamos en la ventana, sin usar DICTAMEN.

## 4.4 Impacto esperado en el negocio

| Estrategia (14 000 clientes, ~2 165 fugas esperadas) | Contactos | Fugas alcanzadas | Retenidos (25 %) | Margen retenido | Costo contacto | Neto/mes |
|---|---|---|---|---|---|---|
| Al azar (20 %) | 2 800 | ~433 | ~108 | S/ 54 000 | S/ 28 000 | S/ 26 000 |
| **Modelo, top 20 %** | 2 800 | **~1 297** | **~324** | S/ 162 000 | S/ 28 000 | **S/ 134 000** |
| Modelo, top 10 % | 1 400 | ~879 | ~220 | S/ 110 000 | S/ 14 000 | S/ 96 000 |

**Supuestos (no son datos del caso; validar con Finanzas):** se retiene el 25 % de quienes iban
a fugar y reciben la oferta; margen anual por cliente retenido S/ 500; contacto + incentivo
S/ 10. La captura y el lift sí son resultados medidos en test. Recomendación: piloto con grupo
de control aleatorio para medir el *uplift* real.

# 5. Arquitectura MLOps y justificación de servicios

![Arquitectura de la solución (fuente Mermaid y diagramas de secuencia en `docs/architecture/`)](../architecture/architecture.png){width=95%}

| Capa | Servicio | Justificación |
|---|---|---|
| Código y automatización | GitHub + GitHub Actions, OIDC a AWS (rol `GitHubActionsOIDCRole`) | CI/CD declarativo sin access keys: el rol solo confía en el *subject* inmutable del repo (IDs de org/repo) y el environment `production` está restringido a `master`. |
| Datos | S3 `raw/<yyyymm>/`, `scores/`, `monitoring/` | Barato, versionado y cifrado; estructura por fecha de corte. |
| Experimentos y modelos | MLflow server en **EC2 t3.medium** + artefactos en S3, basic-auth | Servidor remoto compartido (R4) con Registry y aliases. t3.small se quedó sin memoria (OOM); se apaga entre usos. |
| Batch | **ECS Fargate + EventBridge Scheduler** | Contenedor que corre ~1 min al mes: se paga solo ese tiempo. Ejecuta el mismo CLI que en local (scoring + drift + métricas). SageMaker Batch Transform se descartó: no ejecuta el paso de drift ni arma la tabla de negocio y exige empaquetar un SageMaker Model, sin beneficio para 14 000 filas. |
| Online | **API Gateway HTTP API + Lambda (imagen de contenedor)**, alias `live` con **CodeDeploy canary 10 % / 10 min** con hook de pre-calentamiento | Demanda baja e intermitente: pago por invocación frente a un SageMaker endpoint 24/7. *Trade-off* medido: ~0.5 s en caliente y **~19 s en cold start** (carga del modelo desde el Registry), que el hook absorbe antes del canary. |
| Observabilidad | CloudWatch Logs/Metrics/Alarms + SNS (email) + AWS Budgets (USD 20, a nivel de cuenta compartida) | Logs JSON consultables; alarmas de drift, fallas del batch, errores 5xx y latencia p95. |
| IaC | CloudFormation: **4 stacks** `utec-bank-attrition-base`, `-mlflow`, `-batch`, `-online` | Reproducible, validado con `cfn-lint` en CI; `make teardown` ordenado para ahorrar. |

**Seguridad:** mínimo privilegio por prefijo S3; credenciales solo en GitHub Secrets y Secrets
Manager (nunca en el repo); ECR inmutable con escaneo; contenedores no-root; throttling en la API
(`docs/infra/SECURITY.md`). La cuenta AWS es **compartida por el curso**: todos los recursos
propios llevan el prefijo `utec-bank-attrition` y el tag `Project`.

# 6. Versionamiento, CI/CD y despliegue

**Código (R1) - trunk-based en lugar de gitflow.** Los lineamientos piden gitflow; el proyecto
usa **trunk-based development**: un único trunk `master` siempre desplegable, ramas de vida
corta (`feat/*`, `fix/*`, `bot/<personalidad>/*`) integradas por PR con *squash merge* y títulos
Conventional Commits validados (`pr-title.yml`; scopes `data`, `ml`, `mlops`, `devops`, `deps`).
**Justificación:** el proyecto practica entrega continua (cada merge pasa CI y despliega con
`cd.yml`), por lo que `develop`, `release/*` y `hotfix/*` solo añadían sincronizaciones y
conflictos sin aportar control. La revisión se mantiene (todo entra por PR, ver #8, #14, #15,
#16) y la trazabilidad de versiones la dan los tags **SemVer** que release-please genera a partir
de los commits (de `v1.0.0` a `v1.3.0`; p. ej. el PR de release #9). La migración se hizo en el PR #8.

**Datos:** S3 por fecha de corte + SHA-256 en cada run. **Modelos (R5):** MLflow Model (flavor
sklearn: `Pipeline` de preprocesamiento + modelo) con `signature`, `input_example` y
`requirements.txt`; Registry con versiones y aliases `@champion`/`@challenger`; compuerta AUC
>= 0.70, KS >= 0.30, gap <= 0.05 y mejora estricta sobre el champion. Batch y API cargan
**siempre** del Registry la versión fijada en `config/model.json` (hoy v2), nunca un archivo local. Cada run lleva tags de
`git_commit`, `data_version` y autor.

| Workflow | Disparador | Pasos |
|---|---|---|
| `ci.yml` | PR y push a `master` | ruff, pytest + cobertura (186 tests), cfn-lint, actionlint, shellcheck, build de imágenes; job agregador `ci-ok`. |
| `cd.yml` | push a `master` | Build y push a ECR (tag = SHA) de batch y online -> deploy CloudFormation (environment `production`) -> smoke test `/health`, `/model-info`, `/predict`. Run real del release 1.0.1: **verde** (build ~3 min, deploy 8 min, smoke 47 s). |
| `train.yml` | `workflow_dispatch` y cron mensual opcional (`RETRAIN_ENABLED`) | OIDC -> S3; `attrition train`; job `promote` separado con outputs entre jobs (versión, champion antes/después). |
| `release-please.yml` | push a `master` | PR `chore: release x.y.z` (CHANGELOG + versión), tag y GitHub Release. |
| `pr-title.yml` / `pr-label.yml` | PR | Valida el título Conventional Commit y etiqueta según scope. |

**Errores reales encontrados al desplegar y corregidos por PR:** #14 el *subject* OIDC de GitHub
pasó a un formato inmutable con IDs de org/repo y la *trust policy* lo rechazaba; #15 en la
consulta de CloudWatch Metrics Insights de la alarma de drift `Period` es palabra reservada (el
stack batch hacía rollback); #16 el smoke test fallaba por `read` sin salto de línea final con
`set -e`. Tras los tres, el CD quedó en verde de punta a punta.

**Despliegue online:** cada imagen o versión de modelo nueva crea una versión de Lambda y
CodeDeploy, tras el hook de pre-calentamiento, mueve el alias `live` con canary 10 % (10 min en
producción, variable `ONLINE_DEPLOYMENT_PREFERENCE`), con *rollback* automático si salta `api-5xx`, `lambda-errors` o la **alarma de calidad**
`model-high-risk`: % de predicciones "alto" de la versión nueva > `max_high_risk_rate` (0.23) con >= 30
predicciones/min, **2 de 2 minutos**. **Nuevo modelo:** la API online y el batch leen la misma
versión fija de `config/model.json`; promoverla es un PR que cambia ese archivo (online con canary,
el batch la usa desde su próxima ejecución; rollback = revertir el PR).

**Evidencia en AWS (02/12/2026, v1).** Online: `POST /predict` del cliente 31419 devolvió `probabilidad_fuga`
0.547646, segmento `alto`, `regla_oferta` `atencion_preferente`, `version_modelo` "1",
`model_alias` "champion"; **la misma probabilidad que le asignó el batch** (sin
*training-serving skew*). Batch: además de una corrida manual (07:51), la **ejecución automática**
del 02/12/2026 08:01 (Lima) fue iniciada por `chronos-schedule` (EventBridge Scheduler), tarea
`9f792f98...`, exit code 0, 14 000 clientes en 42 s. Escribió `scores/202408/` (bucket
versionado, columnas `id_cliente`, `probabilidad_fuga`, `decil`, `segmento_riesgo`,
`fecha_score`, `version_modelo`, `model_alias`, oferta) y `monitoring/202408/`, y registró los
runs `batch-score-202408` y `drift-202408` en MLflow. Para esa prueba se adelantó el schedule con
`PERIOD=202408` y luego se restauró la configuración original (`cron(0 6 1 * ? *)`,
America/Lima; CloudFormation lo reporta IN_SYNC).

## Caso real: promoción v1 -> v2 con canary (08/12/2026)

**No tuvimos que inventar un caso.** La guía del curso pide excluir `DICTAMEN` (resolución del
reclamo del cliente: puede no conocerse al momento de puntuar, riesgo de *leakage*). El PR #36 lo
quitó (150 -> 144 variables; esas variables pesaban solo 0.49 % de la ganancia de LightGBM, la
mejor en el puesto 72 de 180): AUC test local 0.8394 -> 0.8391. Ese cambio recorrió el flujo
completo **sin pasos manuales en AWS**: PR -> `train.yml` -> Registry `@challenger` -> PR a
`config/model.json` -> canary de CodeDeploy -> promovido.

1. **Reentrenamiento en AWS:** `train.yml` (run 47991870942, `workflow_dispatch`, periodo 202408,
   `run_optuna=true`, `promote=false` -> "Promote: skipped") registró `bank-attrition` **v2
   `@challenger`**. Las métricas coinciden exactamente con la reproducción local (reproducible).

| Versión | Modelo | AUC test | KS | ECE | Prec./recall top 20 % |
|----------------|--------------------------------|----------|--------|--------|----------------|
| v1 (con DICTAMEN) | HistGradientBoosting | 0.8398 | 0.516 | - | - |
| **v2 (sin DICTAMEN)** | LightGBM + Optuna (Platt) | **0.8391** | 0.5135 | 0.0088 | 0.463 / 0.599 |

   v2: AUC valid 0.8378, gap train-valid 0.038 (compuerta <= 0.05).

2. **PR #37:** `config/model.json` `version` "1" -> "2" y `max_high_risk_rate` 0.22 -> 0.23
   (13.1 % de "alto" de v2 en el OOT x 1.75). La variable `ONLINE_DEPLOYMENT_PREFERENCE` pasó a
   `LambdaCanary10Percent10Minutes` para que la alarma de calidad (>= 30 predicciones/min, 2 de 2
   min) alcance a evaluar.
3. **CD (run 47994328066):** build, deploy y smoke en verde. Deployment **d-XRDOSCY8N**: creado
   00:30:53, **Succeeded 00:40:56** (Lima); Lambda versión 17 (v1) -> **18 (v2)**; `/health` ->
   `models:/bank-attrition/2`. Con tráfico real (`make traffic-live`, ~8 req/s) el reparto fue el
   esperado (min 13: v1 = 422, 89 %, alto 11 % | v2 = 53, 11 %, alto 9 % | 0 errores). **Las tres
   alarmas (`api-5xx`, `lambda-errors`, `model-high-risk`) se mantuvieron en OK** todo el canary.

![Métrica `HighRisk` de v2 por minuto durante y después del canary (CloudWatch). Capturas de la terminal y del CD en el anexo A6](../evidencias/img/c10_canary_v2_highrisk.png){width=82%}

**Lo que enseñó.** A las 00:33 la v2 superó el umbral **un solo minuto** (23.8 % de "alto" con
solo 42 predicciones: ruido de muestreo; el minuto siguiente bajó a 8.6 %). La regla de **2
minutos consecutivos** evitó un *rollback* falso de un modelo bueno. Las primeras respuestas de
v2 tardaron 11-12 s (*cold start* de la versión nueva de Lambda) y el cliente de tráfico registró
algunos *timeouts* ese minuto ("errores 6" del lado del cliente), sin 5xx en la API.

## Caso real 2: rollback automático por *cold start* (08/12/2026)

El CD del PR #39 (cambio solo del batch) publicó la Lambda **versión 19** (imagen nueva, mismo
modelo v2) y CodeDeploy abrió el canary **d-9RGTWNZ8N**. La versión nueva no tenía ningún entorno
caliente: el *init* superó los 10 s y la primera invocación, que descarga el modelo desde MLflow,
llegó al *timeout* de 29 s. **Nadie intervino:**

| Hora (Lima) | Evento |
|---|---|
| 01:21:29 | Deployment creado: 10 % del alias `live` -> versión 19 |
| 01:21 | 5 errores (5xx) de la v19 durante su *cold start* (38 invocaciones, 33 OK) |
| 01:22:51 | Alarma `online-lambda-errors` -> ALARM |
| 01:23:09-11 | CodeDeploy detiene el canary; *rollback* d-WFOV4PZ8N: 100 % a la versión 18 |

**Impacto:** 5 de ~490 solicitudes (~1 %) en ~2 min; sin caída (la versión 18 siguió sirviendo
v2). El stack quedó en `UPDATE_ROLLBACK_COMPLETE` y el CD falló, como debía. **Causa:** el
*cold start* de la versión nueva lo pagaban usuarios reales. **Corrección (PR #40):** hook
`BeforeAllowTraffic` de CodeDeploy que invoca la versión nueva **directo** (fuera del alias: no
cuenta en las alarmas) hasta que 3 entornos tienen el modelo cargado; recién ahí se mueve
tráfico, y si no lo logra en 8 min el deployment falla sin tráfico. **Verificación
(d-XFC37409N, 02:00-02:11):** el hook pre-calentó la versión nueva durante **73 s** antes de
mover tráfico y el canary 10 % / 10 min terminó **Succeeded** con **0 errores** en el alias
`live` (anexo A8). El historial de CodeDeploy (anexo A8) muestra la secuencia: promoción v1 -> v2,
canary detenido, *rollback* automático y despliegue corregido. *Postmortem*:
`docs/incidentes/2026-12-08-rollback-cold-start.md`.

# 7. Monitoreo

**Data drift (R9).** Como paso del batch se calcula el PSI de cada variable (144 en la v2) y del score
contra el perfil de entrenamiento guardado con el modelo, con semáforo < 0.10 estable, 0.10-0.25
alerta, > 0.25 crítico. El reporte (JSON, CSV, HTML) se guarda en `monitoring/<yyyymm>/` y en
MLflow; `max_psi`, `score_psi` y `n_variables_criticas` se publican en CloudWatch, con alarma
(> 0.25) -> SNS -> email.

**Resultado real 202408 (AWS, v1, 02/12/2026):** **150/150 variables estables**, max PSI 0.0014
(`NRO_ACCES_TOTAL_mean`), PSI del score 0.0006. Es lo esperado: referencia y periodo puntuado
provienen de la misma muestra. **Alertas probadas en real:** durante el despliegue, los *cold
starts* de la Lambda (~19-29 s) dispararon la alarma de latencia p95 (umbral 3 s) y el correo de
SNS llegó, lo que valida la cadena métrica -> alarma -> SNS -> email (bonus B3).

**Simulación (bonus B3).** Para probar el semáforo se simularon escenarios sobre el OOT
(`attrition simulate-drift`, reproducible por semilla; corrida local con el LightGBM-Optuna):

| Escenario (intensidad 0.5) | Estado | max PSI | PSI score |
|---|---|---|---|
| Caída de ingresos | alerta | 0.154 | 0.021 |
| Caída del uso digital | crítico | 0.252 | 0.003 |
| Ola de reclamos | crítico | 1.028 | 0.038 |
| Clientes nuevos y jóvenes | crítico | 0.659 | 0.026 |
| *Concept shift* (nuevo driver de fuga) | crítico por performance | 0.000 | - |

En el *concept shift* el PSI es 0 pero el AUC cae de 0.877 a 0.592: **el PSI no basta**.

## Monitoreo de los lotes nuevos con la v2 fija

Los 6 cortes de los lotes 1-2 de la guía se puntuaron y evaluaron con sus etiquetas en AWS
(`monitor-lotes` en ECS, `MODEL_VERSION=2`, 08/12/2026, exit 0): **referencia** sep-nov 2024,
**control** dic, **cambio** en las entradas ene-feb 2025; el lote 3 (mar-abr) no se entregó.

| Corte | Rol | % provincia (Δ pp) | PSI vs sep-nov (máx) | Tasa obs. vs prob. media | AUC | % alto |
|--------|----------|----------------|-----------------|------------------------|----------|----------|
| sep-nov | referencia | 38.7-40.2 % | estable (<= 0.008) | 12.5-15.8 % vs 13.4-15.2 % | 0.706-0.743 | 10.5-12.0 % |
| dic | control | 39.7 % (+0.1) | estable (0.021) | 15.1 % vs 14.7 % | 0.737 | 11.7 % |
| ene | cambio | 69.0 % (+29.4) | **crítico (0.355)** | 16.4 % vs 15.6 % | 0.750 | 12.4 % |
| feb | cambio | 64.9 % (+25.4) | **crítico (0.264)** | 15.1 % vs 14.7 % | 0.737 | 11.5 % |

**Conclusiones.** (1) **Se detecta al puntuar, sin etiquetas:** en ene-feb saltan PSI crítico
(`FLAG_LIMA_PROVINCIA` 0.36 / 0.26, canal 2 0.21 / 0.26), KS del canal 2 (p = 1.3e-42 / 4.9e-53)
y Δ % provincia; diciembre no dispara nada. (2) **Las etiquetas confirman que el modelo no se
degradó:** calibración dentro de 1 pp, AUC >= control, tasa por rango de antigüedad a <= 4 pp de
diciembre y PSI del score ~0.01. (3) **No se reentrena:** drift de entradas sin degradación. El % "alto" quedó en
10.5-12.4 % todos los meses: la alarma de calidad (umbral 23 %) **no** habría visto el cambio de
población; por eso se vigilan también las entradas. **Salvedad:** la captura top 20 % es < 0.5
en todos los meses, incluido el control (la regla automática marca "reentrenar" por ello): el
modelo predice fuga a 6 meses y la guía etiqueta el mes siguiente, así que se compara contra
diciembre y no contra el test. **Desviaciones:** el drift productivo usa como referencia el
entrenamiento 202408 y no sep-nov (se reportan ambas); la de `DICTAMEN` quedó **resuelta** en la
v2. Detalle en el anexo A7 y `docs/results/monitoreo_lotes.md`.

**Plan de model/concept drift** (`docs/monitoring/PLAN_MONITOREO.md`): a los 6 meses de cada
batch se cruzan los scores guardados (versionados en S3) con las fugas reales y se calculan AUC,
KS, captura top 10/20 % y calibración, mensualmente. **Reentrenar** si el AUC cae > 0.05 o
queda < 0.70, el KS cae > 0.08, la captura top 20 % < 50 %, o el PSI del score > 0.25 (o >= 3
variables top críticas) dos meses seguidos; además, reentrenamiento trimestral. El nuevo modelo
compite como `@challenger` y solo se promueve si supera la compuerta y al champion (bonus B2:
cron de `train.yml` + job `promote`).

# 8. Limitaciones, lecciones aprendidas y trabajo futuro

**Limitaciones.** (1) Validación temporal limitada a los 6 cortes simulados de la guía (§7); el
lote 3 no se entregó. (2)
El target a 6 meses retrasa la medición en producción. (3) El impacto económico usa supuestos
no validados. (4) Cold start de ~19 s: desde el PR #40 el hook de CodeDeploy pre-calienta cada
versión nueva antes del canary, pero un entorno nuevo por escalado aún lo paga (*provisioned
concurrency* lo elimina, con costo). (5) MLflow en
una sola EC2, sin alta disponibilidad. (6) La API recibe la historia del cliente en el JSON; en
producción la leería de un Feature Store online (no desplegado). (7) **Riesgo conocido del
schedule:** el 1 de enero el batch calculará `PERIOD=202612` y buscará `raw/202612/`, que no
existe; hay que subir los datos del mes o fijar `PERIOD` en el *input* del schedule. (8)
**Proceso:** el plan GitHub Free no permite *branch protection* ni revisores requeridos en
repos privados, así que la regla "solo por PR con CI verde" se cumple por disciplina y no está
forzada por la plataforma; y como el responsable técnico revisa y mergea todos los PRs, no hay
*approve* formal de un segundo revisor. (9) La v1 se registró ejecutando el CLI contra el tracking server remoto; la v2 ya se entrenó
con `train.yml` en Actions (08/12/2026). (10) MLflow 3.x
bloquea la UI desde un origen no reconocido (403 *Blocked cross-origin request*; runs en blanco
vía IP pública): se corrigió con `MLFLOW_SERVER_CORS_ALLOWED_ORIGINS`/`MLFLOW_SERVER_ALLOWED_HOSTS`
en un *drop-in* de systemd; falta llevarlo al UserData de CloudFormation. (11) Sin `git` en el
contenedor, MLflow emite advertencias inofensivas de GitPython (mejora: `GIT_PYTHON_REFRESH=quiet`).

**Lecciones aprendidas.** Validar los datos contra el diccionario antes de modelar (alias de
`CODMES`); una única función de features para train/batch/online evita el *training-serving
skew* (verificado: misma probabilidad para el cliente 31419); los aliases del Registry desacoplan
el ciclo del modelo del del código; el primer despliegue real saca errores que la validación
local no ve (OIDC, palabra reservada, `set -e`): mejor desplegar temprano; dimensionar el tracking
server (OOM en t3.small); el PSI debe complementarse con métricas de performance; las alertas se
prueban disparándolas; un canary sin
pre-calentamiento mide el *cold start*, no la versión: el *rollback* del 08/12 lo demostró. En cuenta compartida, el Budget
debe filtrarse por el tag de costos `Project` (hoy mide toda la cuenta del curso). AWS Budgets exige
verificar el correo de destinatarios nuevos (desde 30/09/2026; verificado el 03/12/2026).

**Trabajo futuro.** (1) *Next-best-offer*: pasar de reglas a un modelo de *uplift* que elija la
oferta con mayor probabilidad de retener a cada cliente. (2) Reentrenamiento disparado por la
alarma de drift (SNS -> `repository_dispatch` a `train.yml`). (3) Backtesting automático cuando
lleguen las etiquetas. (4) Explicabilidad por cliente (SHAP) para el asesor. (5) Feature Store
online y validación temporal con más periodos. (6) Migrar el tracking a SageMaker managed MLflow
(usado en clase): se eligió MLflow en EC2 por costo (~USD 1.2/día, se puede apagar) y control; el
cambio solo requiere modificar `MLFLOW_TRACKING_URI`, no el código.

## Equipo, agente de IA y declaración de uso de IA

| Integrante | Rol | Responsabilidad |
|---|---|---|
| Max Houston Ramirez Martel | Data Scientist y DevOps Engineer | Responsable técnico: desarrolla, revisa y mergea todos los PRs |
| Alexander Rodríguez Carreño | Contribuidor (ML) | PR #28: split train/valid/test, calibración y métricas top 20 % |

El equipo original fue de 4 integrantes; 2 no participaron (comunicado a los docentes).
**attrition-bot[bot]** es una GitHub App con tres personalidades (Data Engineering, ML
Engineering, MLOps) que abre PRs desde ramas `bot/<personalidad>/...` (p. ej. el PR de release
#9); es un **agente de IA, no un integrante**: no aprueba ni mergea.

**Uso de IA.** Se usó **Claude Code (Anthropic)** como asistente para generar y revisar código
Python, tests, plantillas CloudFormation y workflows, diagnosticar los fallos del despliegue,
recolectar evidencias con comandos de solo lectura y redactar la documentación y este informe.
Las decisiones de diseño, los resultados numéricos (obtenidos al ejecutar el pipeline) y el
código fueron revisados y validados por el autor, que puede explicarlos y defenderlos.

**Costos.** ~USD 1.2/día; EC2 detenida entre sesiones; `make teardown` tras la demo (Budget: §1).

\newpage

# Anexo: evidencias

Evidencias textuales completas (comandos, ARNs, logs, salidas) en `docs/evidencias/`
(`batch_202408.md`, `online.md` y `artifacts/`). Las capturas se guardan en
`docs/evidencias/img/`.

**A1. Scores en S3 (`scores/202408/scores_202408.csv`, corrida programada del 02/12/2026 con la v1, primeras filas).**

| id_cliente | probabilidad_fuga | decil | segmento_riesgo | fecha_score | version_modelo | model_alias |
|---|---|---|---|---|---|---|
| 87349 | 0.902832 | 1 | alto | 2026-12-02 | 1 | champion |
| 25798 | 0.902476 | 1 | alto | 2026-12-02 | 1 | champion |
| 81411 | 0.886211 | 1 | alto | 2026-12-02 | 1 | champion |

**A2. Log de CloudWatch de la tarea programada (extracto).**

```
[batch-entrypoint] running: attrition score-batch --period 202408
"modelo cargado desde registry" model_name=bank-attrition model_alias=champion model_version=1
"archivo leido" uri=s3://.../raw/202408/oot_clientes_sample.csv rows=14000 cols=52
"drift calculado" max_psi=0.00137 score_psi=0.00058 estado_global=estable
"scoring batch completado" period=202408 n_scored=14000
```

**A3. Ejecución automática (ECS + CloudTrail).** `startedBy = chronos-schedule/utec-bank-attrition`,
task `9f792f98683243f99139c4ef5ba15f22`, `utec-bank-attrition-prod-batch-scoring:3`, inicio
13:01:50Z, fin 13:02:32Z, `exitCode 0`. ECS deja de listar las tareas detenidas tras un tiempo, así
que la prueba de quién la lanzó es el evento de CloudTrail
(`docs/evidencias/artifacts/cloudtrail_runtask_scheduler.json`):

```
eventTime 2026-12-02T13:01:14Z  eventName RunTask  (ecs.amazonaws.com)
role      utec-bank-attrition-batch-SchedulerRole-...
startedBy chronos-schedule/utec-bank-attrition
```

**A4. Invocación online.**

```
POST https://zc3dk9q0s6.execute-api.us-east-1.amazonaws.com/predict  (examples/request.json)
{"id_cliente": 31419, "probabilidad_fuga": 0.547646, "segmento_riesgo": "alto",
 "regla_oferta": "atencion_preferente", "version_modelo": "1", "model_alias": "champion", ...}
```

**A5. Capturas del 02-03/12/2026, con la v1 en producción** (cuenta, IP pública y correo de la cuenta tapados).

![MLflow (AWS): runs `train-202408`, `batch-score-202408` y `drift-202408` del experimento bank-attrition](../evidencias/img/c04_mlflow_runs.png){width=78%}

![MLflow Model Registry: `bank-attrition` v1 con aliases `@champion`/`@challenger` y tags `test_auc` 0.8398, `test_ks` 0.5156, `data_version`, `git_commit`, `validation_status` passed](../evidencias/img/c05_mlflow_registry_champion.png){width=75%}

![GitHub: PRs #8, #9 (attrition-bot[bot]), #14, #15 y #16 mergeados, con títulos Conventional Commits y checks en verde](../evidencias/img/c01_github_prs_release.png){width=70%}

![GitHub Actions (`cd.yml`): matriz de build -> Deploy CloudFormation -> Smoke test online, todo en verde](../evidencias/img/c06_actions_cd_verde.png){width=60%}

![PR #16: causa raíz y corrección del smoke test, con "7 checks passed"](../evidencias/img/c06_actions_ci_pr.png){height=9cm}

![EventBridge Scheduler: schedule mensual Enabled, `cron(0 6 1 * ? *)`, America/Lima y próximas 10 ejecuciones](../evidencias/img/c07_scheduler_cron.png){width=70%}

![CloudWatch Logs, stream `scoring/batch/9f792f98...`: el batch carga `bank-attrition@champion` para 202408 y lee del Registry y S3 (las advertencias de GitPython son inofensivas)](../evidencias/img/c07_cloudwatch_logs_batch.png){width=75%}

![S3 `scores/202408/` con "Show versions": 2 versiones del CSV y del Parquet (corrida manual 07:51 y programada 08:02)](../evidencias/img/c07_s3_scores_monitoring.png){width=80%}

![Terminal: `POST /predict` -> HTTP 200 en 0.44 s (probabilidad 0.547646, alto, versión "1", champion) y request inválido -> HTTP 422 "Entrada invalida"](../evidencias/img/c08_curl_predict.png){width=70%}

![Reporte de drift 202408: estado global estable, PSI del score 0.0006, max PSI 0.0014, 150 estables / 0 alerta / 0 crítico (extracto)](../evidencias/img/c09_drift_report.png){width=65%}

![CloudWatch: las 8 alarmas `utec-bank-attrition-prod-*` en estado OK](../evidencias/img/c09_alarmas_sns.png){width=70%}

**A6. Canary real v1 -> v2 (08/12/2026, deployment d-XRDOSCY8N; ID de cuenta tapado).**

![`make canary-watch` + `make traffic-live`: se crea el deployment (00:30:53), reparto v1 90 % / v2 10 % y primeras respuestas de v2 (11-12 s de *cold start*)](../evidencias/img/c10_canary_v2_inicio.png){width=78%}

![Canary en curso con las 3 alarmas en OK; resumen de tráfico del minuto 13: v1 = 422 (89 %), v2 = 53 (11 %), 0 errores](../evidencias/img/c10_canary_v2_trafico.png){width=78%}

![GitHub Actions `cd.yml` del PR #37: build en verde y "Deploy CloudFormation" esperando a CodeDeploy (10m41s) mientras el canary avanza](../evidencias/img/c10_canary_v2_cd.png){width=85%}

![Fin del canary: "Succeeded · live: v2 100 %", "Canary terminado: promoted", Lambda versión 18 y todo el tráfico servido por v2](../evidencias/img/c10_canary_v2_promoted.png){width=78%}

**A7. Monitoreo de lotes con la v2 (AWS).** JSON completo en
`docs/evidencias/artifacts/monitoreo_lotes_aws_v2.json` (tarea ECS `6535506c...`, 01:49-01:50
Lima, `models:/bank-attrition/2`, run `4d333c07...`).

| Corte | KS canal 2 (p) | PSI score | PSI vs train 202408 (máx) | KS modelo | Captura top 20 % | Alertas al puntuar |
|------|------------|------|-------------|------|------|------------------------|
| 202409 | 0.009 (1.0) | 0.004 | estable (0.022) | 0.335 | 0.402 | ninguna |
| 202410 | 0.015 (0.99) | 0.005 | estable (0.030) | 0.330 | 0.440 | ninguna |
| 202411 | 0.014 (1.0) | 0.003 | estable (0.023) | 0.384 | 0.447 | ninguna |
| 202412 | 0.013 (1.0) | 0.010 | estable (0.017) | 0.380 | 0.464 | ninguna |
| 202501 | 0.231 (1.3e-42) | 0.010 | crítico (0.408) | 0.362 | 0.447 | PSI (1 crítica, 9 alerta), KS, +29.4 pp |
| 202502 | 0.258 (4.9e-53) | 0.014 | crítico (0.319) | 0.384 | 0.425 | PSI (2 críticas, 10 alerta), KS, +25.4 pp |

Tasa de fuga por rango de antigüedad vs diciembre: ene 0: 23.1 % (-0.3 pp), 1-2: 7.3 % (+0.9),
3-5: 12.0 % (+3.1), 6-10: 5.3 % (+0.6); feb 0: 23.1 % (-0.3), 1-2: 9.8 % (+3.5), 3-5: 6.5 %
(-2.4), 6-10: 8.7 % (+3.9). Ningún rango con >= 30 clientes supera el umbral de 10 pp.

**A8. Corrección del *cold start* verificada (08/12/2026).**

![Hook `BeforeAllowTraffic` del deployment d-XFC37409N: pre-calentamiento de 73 s (02:00:20 -> 02:01:33) antes de mover tráfico; `AllowTraffic` (canary 10 % / 10 min) y `AfterAllowTraffic` Succeeded; 0 errores de Lambda en el alias `live` (salida de la AWS CLI renderizada como imagen)](../evidencias/img/c11_hook_prewarm.png){width=80%}

![CodeDeploy, *Deployment history*: d-XRDOSCY8N (promoción v1 -> v2, Succeeded), d-9RGTWNZ8N (Stopped por la alarma), d-WFOV4PZ8N (*rollback* iniciado por CodeDeploy) y d-XFC37409N (despliegue con el hook; en curso al capturar, luego Succeeded 02:11), sobre los despliegues desde el 02/12](../evidencias/img/c11_codedeploy_historial.png){width=95%}

![AWS Budgets: `utec-bank-attrition-prod-monthly` (USD 20) en "Exceeded (2)" con USD 66 usados. Mide toda la cuenta compartida del curso (recursos de otros equipos), no solo este proyecto, cuyo gasto es de pocos dólares; que la alerta salte prueba que el aviso funciona](../evidencias/img/c00_budget.png){width=80%}
