---
title: "Predicción de fuga de clientes de UTEC Bank - Solución MLOps de punta a punta"
subtitle: "Trabajo Integrador - Curso MLOps - UTEC Posgrado"
author: "Grupo 2: Max Houston Ramírez Martel (Data Scientist y DevOps Engineer)"
date: "Noviembre 2026"
lang: es
---

<!--
Exportar a PDF (máx. 10 páginas sin anexos), por ejemplo:
  cd docs/informe && pandoc informe_tecnico.md -o informe_tecnico.pdf \
    --pdf-engine=xelatex -V geometry:margin=2cm -V fontsize=10pt
Ejecutar desde docs/informe/ (las imágenes usan rutas relativas ../architecture/*.png).
-->

# 1. Resumen ejecutivo

**Para:** Gerente del Segmento Personas · **De:** Grupo 2 (MLOps) · **Asunto:** modelo de fuga en producción

**El problema.** La tasa de fuga (attrition) del segmento personas creció en el último año y
afecta su rentabilidad. En la base histórica, **15.5 % de los clientes fugó en los 6 meses
siguientes**. Contactar a todos para retenerlos es caro; contactar al azar desperdicia la mayor
parte del presupuesto.

**La solución.** Construimos un modelo que asigna a cada cliente una **probabilidad de fuga en
los próximos 6 meses** y lo pusimos en producción de dos formas:

- **Campaña mensual (batch):** el día 1 de cada mes, de forma automática, el área de retención
  recibe en S3 la lista de clientes ordenada por riesgo, con decil, segmento de riesgo
  (alto/medio/bajo), una **oferta de retención sugerida** y la versión del modelo.
- **Atención en canales (online):** cuando un cliente llama o pide cerrar un producto, el sistema
  del asesor consulta un servicio web y obtiene en tiempo real la probabilidad, el segmento y la
  oferta sugerida.

**Resultados.** Sobre clientes que el modelo no vio durante el entrenamiento:

| Si contactamos al... | ...capturamos este % de las fugas | vs. contacto al azar |
|---|---|---|
| 10 % de clientes de mayor riesgo | **40.5 %** | 4.0 veces más eficiente |
| 20 % de clientes de mayor riesgo | **60.4 %** | 3.0 veces más eficiente |

En el mes de aplicación (14 000 clientes) esto equivale a llegar a **~1 300 de las ~2 160
fugas esperadas contactando solo a 2 800 clientes**. Con supuestos conservadores (25 % de
efectividad de la oferta, S/ 500 de margen anual por cliente y S/ 10 por contacto) la campaña
retendría **~330 clientes/mes (vs. ~110 al azar)**, con un beneficio neto estimado de
**S/ 135 000 mensuales** (ver §4.4; cifras a validar con Finanzas).

**Confiabilidad.** Cada versión del modelo queda registrada y auditada; solo pasa a producción
si supera umbrales mínimos de calidad y mejora a la versión vigente. Un monitoreo mensual
compara la población actual con la de entrenamiento y envía alertas por correo si cambia de
forma relevante. El mes actual está **estable** (sin cambios en la población).

**Costo.** ~USD 3/mes en modo demo y ~USD 23/mes operando 24/7 (alerta de presupuesto
configurada).

**Siguientes pasos.** (1) Piloto de campaña con grupo de control para medir la efectividad real
de las ofertas; (2) incorporar las fugas reales a los 6 meses para medir el desempeño en
producción; (3) evolucionar la oferta sugerida hacia un modelo de *next-best-offer*.

# 2. Problema de negocio y criterio de éxito

**Objetivo analítico:** clasificación binaria `ATTRITION` (1 = el cliente fuga en los 6 meses
posteriores al mes de referencia) a partir de 6 meses de historia del cliente
(productos, saldos, uso de canales) y de sus requerimientos/reclamos.

**Consumo:** (a) batch mensual priorizado para campañas de retención; (b) consulta online en el
contact center.

**Criterios de éxito** (definidos antes de modelar y codificados en `config/config.yaml`):

| Tipo | Criterio | Umbral | Resultado |
|---|---|---|---|
| Discriminación | AUC en test | >= 0.70 | **0.842** |
| Separación | KS en test | >= 0.30 | **0.516** |
| Sobreajuste | AUC train - AUC test | <= 0.05 | 0.044 |
| Negocio (priorización) | % de fugas capturadas en top 20 % | >= 50 % | **60.4 %** |
| Operación | Batch programado escribe en S3; API responde con versión del modelo; drift reportado | - | Implementado (ver §5-§7) |

Los tres primeros conforman la **compuerta de validación** que todo modelo debe superar antes de
ser promovido a `@champion` en el Model Registry.

# 3. Datos, features y Feature Store

**Fuentes** (Kaggle *Bank Attrition Detection*): `train_clientes_sample.csv` (56 000 clientes,
con target), `train_requerimientos_sample.csv`, `oot_clientes_sample.csv` (14 000 clientes del
mes de aplicación, sin target), `oot_requerimientos_sample.csv` y el diccionario de datos.

**Versionamiento (R3).** Los datos **no** se versionan en Git (`.gitignore`); se almacenan en
`s3://<bucket>/raw/<yyyymm>/` (bucket versionado y cifrado, `attrition upload-raw`). Cada run de
MLflow registra la URI y el **SHA-256** de cada archivo y un `data_version`
(`202408-e2bd96e2ac84`), de modo que cualquier modelo se puede reconstruir con los mismos datos.

**Hallazgo de calidad.** La muestra de train trae `CODMES = 201208`, pero el diccionario indica
que el mes de referencia (`_MENOS0`) es 202408 y los requerimientos están en 202403-202408. Se
corrige con un alias declarativo en config (`codmes_aliases: {201208: 202408}`) en lugar de
"parchar" el código.

**Feature engineering** (`src/attrition/features.py`, funciones puras, **la misma función**
`build_features` en entrenamiento, batch y API): 150 variables.

| Grupo | Ejemplos | N |
|---|---|---|
| Estáticas | EDAD, ANTIGUEDAD, FLG_NOMINA, FLG_BANCARIZADO, rangos de ingreso/saldo/productos (+ versión ordinal) | 11 |
| Series mensuales (6 meses) de saldo activo, seguro, accesos a 3 canales, entidades financieras, saldo en otras entidades + suma de accesos | media, desv., min, max, pendiente, último/media, delta, reciente vs antiguo, meses activos (8 series x 9) + 42 valores crudos | 114 |
| Requerimientos en la ventana [mes0-5, mes0] | n.º total, por tipo, dictamen y producto; reclamos "no procede"; meses desde el último; últimos 1/3 meses | 25 |

Requerimientos posteriores al mes de referencia se descartan (evita *data leakage*). La
imputación (mediana) y el *one-hot encoding* se ajustan **solo con train** dentro de un
`Pipeline` de scikit-learn que viaja con el modelo, así la inferencia aplica exactamente la
misma transformación.

**Feature Store (opcional, implementado).** `attrition publish-features --period P` crea (si no
existe) un Feature Group de **SageMaker Feature Store** (online + offline en
`s3://<bucket>/feature-store/`) con el esquema derivado de `build_features` (ID y `CODMES`
enteros, `event_time` ISO-8601, numéricas *Fractional*, categóricas *String*) e ingesta las
features del periodo. La API puede leer del *online store* y el entrenamiento del *offline
store* vía Athena (`feature_store.use_for_training`). `--dry-run` muestra el esquema sin AWS.

# 4. Modelado

## 4.1 Proceso (R2)

Pipeline modular y parametrizado (`attrition train`): cruce clientes + requerimientos ->
features -> split estratificado 80/20 (semilla 42) -> preprocesamiento ajustado en train ->
entrenamiento de 4 algoritmos (+ LightGBM optimizado con Optuna, 15 trials, CV 3-fold, runs
anidados en MLflow) -> selección -> scoring del OOT. Todos los parámetros (rutas, semillas,
hiperparámetros, umbrales, espacio de búsqueda) viven en `config/config.yaml`.

**Criterio de selección explícito:** máximo AUC de test entre los modelos con
`AUC_train - AUC_test <= 0.05`.

## 4.2 Resultados (test, 11 200 clientes; corrida real registrada en MLflow)

| Modelo | AUC train | AUC test | Gap | Gini | KS | Lift top 10 % | Captura top 10 % | Captura top 20 % |
|---|---|---|---|---|---|---|---|---|
| Regresión logística | 0.801 | 0.797 | 0.004 | 0.593 | 0.447 | 3.51 | 35.1 % | 54.7 % |
| Random Forest | 0.851 | 0.824 | 0.026 | 0.649 | 0.498 | 3.68 | 36.8 % | 57.2 % |
| LightGBM | 0.864 | 0.839 | 0.025 | 0.678 | 0.515 | 3.95 | 39.5 % | 59.6 % |
| HistGradientBoosting | 0.879 | 0.840 | 0.040 | 0.680 | 0.516 | 4.01 | 40.1 % | 60.2 % |
| **LightGBM + Optuna (seleccionado)** | 0.886 | **0.842** | 0.044 | **0.683** | **0.516** | **4.05** | **40.5 %** | **60.4 %** |

Optuna mejoró el AUC de validación cruzada de 0.8343 a 0.8369 (+0.0027) y el AUC de test en
+0.0026 respecto del LightGBM base (bonus B1). La mejora es modesta: el *feature engineering*
aportó más que el *tuning*, lo cual es habitual en datos tabulares.

**Modelo seleccionado:** `lightgbm_optuna` (`n_estimators=476`, `learning_rate=0.023`,
`num_leaves=27`, `min_child_samples=131`, `colsample_bytree=0.66`, `reg_lambda=2.58`),
registrado como `bank-attrition` v3 `@champion`. Las variables más importantes (n.º de splits
de LightGBM) son rango de ingreso, edad, tendencia del uso de canales (último mes vs. promedio,
reciente vs. antiguo, pendiente), rango de saldo pasivo y antigüedad.

**Reproducibilidad.** Un reentrenamiento posterior con los mismos datos y semilla produjo la
v4 con AUC idéntico (0.8417): el job de promoción **no la promovió** ("no supera champion"),
comportamiento esperado de la regla champion/challenger.

## 4.3 Scoring del mes de aplicación (OOT 202408)

14 000 clientes puntuados con `models:/bank-attrition@champion`: score medio 0.156 (coherente
con la tasa histórica de 15.5 %); segmentos: **alto (p >= 0.35) 1 785 (12.8 %)**, medio
(0.15-0.35) 2 926 (20.9 %), bajo 9 289 (66.4 %). Para los segmentos alto y medio se sugiere una
oferta según reglas configurables (p.ej. "atención preferente" si tuvo reclamos no
procedentes, "beneficio por traslado de nómina" si no tiene nómina).

## 4.4 Impacto esperado en el negocio

| Estrategia (14 000 clientes, ~2 165 fugas esperadas) | Contactos | Fugas alcanzadas | Retenidos (25 %) | Margen retenido | Costo contacto | Neto/mes |
|---|---|---|---|---|---|---|
| Al azar (20 %) | 2 800 | ~433 | ~108 | S/ 54 000 | S/ 28 000 | S/ 26 000 |
| **Modelo, top 20 %** | 2 800 | **~1 307** | **~327** | S/ 163 500 | S/ 28 000 | **S/ 135 500** |
| Modelo, top 10 % | 1 400 | ~876 | ~219 | S/ 109 500 | S/ 14 000 | S/ 95 500 |

**Supuestos (a validar con Negocio/Finanzas; no son datos del caso):** 25 % de los clientes
que iban a fugar y reciben la oferta se retienen; margen anual por cliente retenido S/ 500;
costo de contacto + incentivo S/ 10. La captura y el lift sí son resultados medidos en test.
Recomendación: piloto con grupo de control aleatorio para medir el *uplift* real.

# 5. Arquitectura MLOps y justificación de servicios

![Arquitectura](../architecture/architecture.png)

*(Fuente Mermaid y diagramas de secuencia de entrenamiento e inferencia en
`docs/architecture/`: `sequence_training.png`, `sequence_inference.png`.)*

| Capa | Servicio | Justificación |
|---|---|---|
| Código y automatización | GitHub + GitHub Actions (OIDC a AWS) | Trunk-based (`master`) con PRs revisados y squash merge; SemVer con release-please; CI/CD declarativo; sin access keys (rol IAM federado). |
| Datos | S3 `raw/<yyyymm>/`, `scores/`, `monitoring/` | Barato, versionado (bucket versioning) y cifrado; estructura por fecha de corte. |
| Experimentos y modelos | MLflow server en EC2 t3.small + artefactos en S3, basic-auth | Servidor remoto compartido por el equipo (R4) con Model Registry y aliases; ~USD 15/mes y se puede apagar entre demos. |
| Batch | **ECS Fargate + EventBridge Scheduler** | Un contenedor que corre ~2 min al mes: se paga solo ese tiempo (~USD 0.02/mes). Ejecuta el mismo CLI que en local (scoring + drift + métricas). **SageMaker Batch Transform** se descartó: requiere empaquetar el modelo como SageMaker Model con contenedor de inferencia, no ejecuta el paso de drift ni produce la tabla de negocio, y suma complejidad sin beneficio para 14 000 filas. |
| Online | **Lambda (imagen de contenedor) + API Gateway HTTP API**, alias `live` con despliegue canary (CodeDeploy) | Demanda baja e intermitente: costo ~0 (pago por invocación) frente a un **SageMaker real-time endpoint** con instancia 24/7. La imagen (LightGBM + MLflow, ~1 GB) entra en el límite de 10 GB. *Trade-off*: cold start de 5-15 s (carga del modelo desde el Registry), mitigable con `ProvisionedConcurrency` durante la demo; timeout 29 s. |
| Feature Store | SageMaker Feature Store (opcional) | Mismas features en train e inferencia; online store para baja latencia. |
| Observabilidad | CloudWatch Logs/Metrics/Alarms + SNS + AWS Budgets | Logs JSON consultables; alarmas de drift, fallas y errores; control de costos. |
| IaC | CloudFormation (5 stacks: base, mlflow, batch, online, feature-store) | Reproducible, validado con `cfn-lint` en CI; *teardown* ordenado para ahorrar. |

**Seguridad:** mínimo privilegio por prefijo S3; secretos en Secrets Manager / GitHub Secrets;
ECR inmutable con escaneo; contenedores no-root; HTTP API con throttling (ver
`docs/infra/SECURITY.md`).

# 6. Versionamiento, CI/CD y despliegue

**Código (R1).** Repositorio creado desde la plantilla del curso con **trunk-based development**:
un único trunk `master` siempre desplegable, ramas de vida corta integradas por PR con *squash
merge*, Conventional Commits validados en el título del PR (scopes `data`, `ml`, `mlops`,
`devops`), `CODEOWNERS` y protección de `master` (checks `ci-ok` y título requeridos). Ver
`CONTRIBUTING.md`.

**Por qué trunk-based y no gitflow.** Los lineamientos (R1) piden gitflow; se optó por
trunk-based porque el proyecto practica entrega continua: cada merge a `master` pasa CI y
despliega con `cd.yml`, por lo que ramas largas (`develop`, `release/*`, `hotfix/*`) solo añadían
sincronizaciones y conflictos sin aportar control. La revisión se mantiene (todo entra por PR) y
la trazabilidad de versiones se obtiene con tags **SemVer** generados por release-please a partir
de los Conventional Commits (`feat` -> MINOR, `fix` -> PATCH), partiendo de `v1.0.0`.

**Datos:** S3 por fecha de corte + SHA-256 en cada run. **Modelos (R5):** MLflow Model
(flavor sklearn: `Pipeline` preprocesamiento + modelo) con `signature`, `input_example`,
`conda.yaml`/`requirements.txt`; Model Registry con versiones y aliases `@challenger` /
`@champion`; compuerta AUC >= 0.70, KS >= 0.30, gap <= 0.05 y mejora estricta sobre el champion.
Batch y API cargan **siempre** `models:/bank-attrition@champion`, nunca un archivo local. Cada run
lleva tags de `git_commit`, `data_version`, autor y versión del pipeline.

**Workflows (R6):**

| Workflow | Disparador | Pasos |
|---|---|---|
| `ci.yml` | PR a `master` y push a `master` | ruff, pytest + cobertura (96 tests, 97 %), cfn-lint, actionlint, shellcheck, build de imágenes; job agregador `ci-ok` (si falla, el PR no se puede integrar). |
| `train.yml` | `workflow_dispatch` (periodo, Optuna, promover) y cron mensual opcional | OIDC -> lee S3; `attrition train --period P --no-auto-promote`; artefacto con métricas; job `promote` separado (outputs entre jobs: versión del modelo, champion antes/después) y resumen en el job summary. |
| `cd.yml` | push a `master` | Build y push a ECR (tag = SHA, repos inmutables) -> deploy CloudFormation de batch y online en el environment `production` (aprobación manual) -> smoke test `/health`, `/model-info`, `/predict` con evidencia como artefacto. |
| `release-please.yml` | push a `master` | Mantiene el PR `chore: release x.y.z` (CHANGELOG + versión); al mergearlo crea el tag `vX.Y.Z` y el GitHub Release. |
| `pr-title.yml` / `pr-label.yml` | PR (abrir/editar) | Valida el título Conventional Commit; etiqueta según scope (`agent:data`, `agent:ml`, `agent:mlops`, `devops`). |

**Despliegue online:** cada imagen nueva crea una versión de Lambda; CodeDeploy desplaza el
alias `live` con canary 10 % durante 5 min y hace *rollback* automático si se disparan las
alarmas de errores o 5xx. **Despliegue de un nuevo modelo:** no requiere redeploy, basta mover el
alias `@champion` (la API recarga el modelo en el siguiente cold start).

# 7. Monitoreo

**Data drift (R9, implementado).** Como paso del batch se calcula el PSI de las 150 variables y
del score frente al perfil de entrenamiento guardado en el run del modelo, con semáforo
< 0.10 estable, 0.10-0.25 alerta, > 0.25 crítico. El reporte (JSON, CSV, HTML) se guarda en
`s3://<bucket>/monitoring/<yyyymm>/` y en MLflow, y `max_psi`, `n_variables_criticas` y
`score_psi` se publican en CloudWatch con una alarma (> 0.25) que notifica por SNS.

**Resultado real 202408:** `estable`, max PSI 0.0014 (`NRO_ACCES_TOTAL_mean`), PSI del score
0.0006: la población del mes es equivalente a la de entrenamiento.

**Simulación (bonus B3).** Para validar el sistema de alertas se simularon escenarios de negocio
sobre los datos crudos del OOT (`attrition simulate-drift`, reproducible por semilla):

| Escenario (intensidad 0.5) | Estado | max PSI | PSI score |
|---|---|---|---|
| Caída de ingresos | alerta | 0.154 | 0.021 |
| Caída del uso digital | crítico | 0.252 | 0.003 |
| Ola de reclamos | crítico | 1.028 | 0.038 |
| Pérdida de nómina | alerta | 0.182 | 0.007 |
| Clientes nuevos y jóvenes | crítico | 0.659 | 0.026 |
| Combinado | crítico | 1.028 | 0.113 |
| *Concept shift* (nuevo driver de fuga) | crítico por performance | 0.000 | - |

En el escenario de *concept shift* el PSI es 0, pero el AUC cae de 0.877 a 0.792 (intensidad
0.1) y a 0.592 (0.5), lo que dispara el criterio de reentrenamiento: **el PSI no basta**.

**Plan de model/concept drift** (detalle en `docs/monitoring/PLAN_MONITOREO.md`): a los 6 meses
de cada batch se cruzan los scores guardados con las fugas reales y se calculan AUC, KS,
captura top 10/20 % y calibración (mensual). **Reentrenar** si: AUC cae > 0.05 o < 0.70, KS cae
> 0.08, captura top 20 % < 50 %, o PSI del score > 0.25 (o >= 3 variables top críticas) dos meses
seguidos; además, reentrenamiento trimestral calendarizado. El nuevo modelo compite como
`@challenger` y solo se promueve si supera la compuerta y al champion (bonus B2: cron de
`train.yml` + job `promote`).

# 8. Limitaciones, lecciones aprendidas y trabajo futuro

**Limitaciones.** (1) Un solo periodo de entrenamiento y OOT de la misma población: no hay
validación temporal real ni drift observado. (2) El target de 6 meses retrasa la medición de
performance en producción. (3) El impacto económico usa supuestos no validados. (4) Cold start
de Lambda de varios segundos. (5) MLflow en una sola EC2 (sin alta disponibilidad;
aceptable para el curso, en producción usar RDS o SageMaker managed MLflow). (6) La API recibe
la historia completa del cliente en el JSON; en producción se leería del Feature Store online.

**Lecciones aprendidas.** Validar los datos contra el diccionario antes de modelar (alias de
CODMES); una única función de features para train/batch/online evita el *training-serving
skew*; los aliases del Registry desacoplan el ciclo del modelo del ciclo del código; separar
`train` y `promote` en jobs distintos hace la promoción auditable; el PSI necesita
complementarse con métricas de performance; las alertas se deben probar con simulaciones.

**Trabajo futuro.** (1) **Next-best-offer / billetera de ofertas**: pasar de reglas a un modelo
de *uplift* o recomendación que elija la oferta con mayor probabilidad de retener a cada cliente
según su "billetera" de productos y el costo de la oferta. (2) Reentrenamiento disparado
automáticamente por la alarma de drift (SNS -> `repository_dispatch` a `train.yml`).
(3) Backtesting automatizado de performance cuando lleguen las etiquetas. (4) Explicabilidad por
cliente (SHAP) en la respuesta de la API para el asesor. (5) Validación temporal con más
periodos y calibración de probabilidades. (6) Dashboard de drift en CloudWatch.

# 9. Anexo de evidencias

> Capturas a insertar (checklist completo y ubicación de cada evidencia en `docs/EVIDENCIAS.md`).

1. MLflow - experimento `bank-attrition`: run padre con runs hijos por modelo y trials Optuna.
2. MLflow - comparación de runs (AUC/KS/captura), curva ROC, importancia de variables, matriz de confusión.
3. MLflow - run con tags `git_commit`, `data_version`, `data_sha256_*`.
4. MLflow Model Registry - `bank-attrition` con versiones y aliases `@champion` / `@challenger`.
5. GitHub - PR con review aprobado y checks de CI en verde; PR bloqueado con CI en rojo.
6. GitHub Actions - ejecución exitosa de `ci.yml`, `train.yml` (summary con versión/promoción) y `cd.yml` (deploy + smoke test).
7. GitHub - ruleset de `master` (PR + `ci-ok` + título Conventional Commit); environment `production`; release `v1.x.y` de release-please.
8. S3 - `raw/202408/`, `scores/202408/scores_202408.csv` (primeras filas) y `monitoring/202408/`.
9. EventBridge Scheduler + ECS - ejecución automática y logs en CloudWatch.
10. API - `curl` a `/predict` con request/response; `/model-info`.
11. Reporte de drift HTML (real y simulado) y alarma CloudWatch en estado ALARM + email SNS.
12. AWS Budgets configurado.

# Equipo

| Integrante | Rol | Responsabilidad |
|---|---|---|
| Max Houston Ramírez Martel | Data Scientist y DevOps Engineer | Responsable técnico: revisa, aprueba y mergea todos los PRs |

El equipo original fue de 4 integrantes; 3 no participaron (ver comunicación con docentes).

**Agente de IA: attrition-bot[bot] (automatización, no integrante).** GitHub App que abre PRs
desde ramas `bot/<personalidad>/...` con títulos Conventional Commit; sus personalidades **no son
integrantes del equipo** y no aprueban ni mergean.

| Personalidad | Área | Rama / título | Etiqueta |
|---|---|---|---|
| `data` | Data Engineering | `bot/data/...` / `feat(data): ...` | `agent:data` |
| `ml` | ML Engineering | `bot/ml/...` / `feat(ml): ...` | `agent:ml` |
| `mlops` | MLOps | `bot/mlops/...` / `feat(mlops): ...` | `agent:mlops` |

# Declaración de uso de IA

Se usó **Claude Code (Anthropic)** como asistente para: generación y revisión de código Python
(paquete `attrition`, tests), plantillas CloudFormation, workflows de GitHub Actions, redacción y
revisión de la documentación y de este informe. Todas las decisiones de diseño, los resultados
numéricos (obtenidos al ejecutar el pipeline) y el código entregado fueron revisados, integrados y
validados por el autor, quien está en capacidad de explicarlos y defenderlos. Los PRs
automatizados los abre **attrition-bot[bot]** (GitHub App); la revisión, aprobación y el merge
son siempre humanos.
