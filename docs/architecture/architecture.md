# Arquitectura de la solución - UTEC Bank Attrition

> Los diagramas están en Mermaid (GitHub los renderiza) y exportados a PNG para el informe:
> [`architecture.png`](architecture.png), [`sequence_training.png`](sequence_training.png),
> [`sequence_inference.png`](sequence_inference.png). Regenerar tras editar:
> `npx -y @mermaid-js/mermaid-cli@11.4.2 -i docs/architecture/architecture.md -o /tmp/arch.png -b white -w 2000`
> (genera `arch-1.png`, `arch-2.png`, `arch-3.png`).

## 1. Vista general (componentes, flujos y disparadores)

```mermaid
flowchart LR
    subgraph GH["GitHub (utec-curso-mlops-2026-2)"]
        DEV["Responsable técnico / attrition-bot<br/>rama corta feat/* o bot/*"] -->|"PR a master"| PR["Pull Request<br/>(título Conventional Commit<br/>+ revisión humana)"]
        PR -->|"evento pull_request"| CI["ci.yml<br/>ruff + pytest + cfn-lint +<br/>actionlint + docker build"]
        CI -->|"check ci-ok requerido"| MERGE["squash merge a master"]
        MERGE -->|"push master"| REL["release-please.yml<br/>tag SemVer vX.Y.Z"]
        MERGE -->|"push master"| CD["cd.yml<br/>build/push + deploy CFN<br/>+ smoke test"]
        DISP["workflow_dispatch /<br/>cron día 2 (RETRAIN_ENABLED)"] --> TRAIN["train.yml<br/>train --period --no-auto-promote<br/>+ job promote"]
        SEC[("Secrets / Vars<br/>OIDC role, MLflow creds")]
    end

    subgraph AWS["AWS (us-east-1) - stacks CloudFormation"]
        subgraph S3["S3 data bucket (base.yaml)"]
            RAW[("raw/yyyymm/<br/>clientes + requerimientos")]
            SCORES[("scores/yyyymm/<br/>scores_yyyymm.csv/parquet")]
            MON[("monitoring/yyyymm/<br/>drift PSI json/csv/html<br/>+ simulations/")]
            ART[("mlflow-artifacts/<br/>modelos, plots, drift_reference")]
            FSOFF[("feature-store/<br/>offline store")]
        end
        subgraph ML["MLflow (mlflow.yaml) - EC2 + basic-auth"]
            TRK["Tracking server<br/>experimentos / runs anidados"]
            REG["Model Registry<br/>bank-attrition<br/>@challenger / @champion"]
        end
        ECR[("ECR<br/>batch / online<br/>tag = git SHA")]
        subgraph BATCH["Batch (batch.yaml)"]
            SCHED["EventBridge Scheduler<br/>cron(0 6 1 * ? *) America/Lima"] -->|"RunTask"| ECS["ECS Fargate task<br/>attrition score-batch<br/>--period mes anterior"]
        end
        subgraph ONLINE["Online (online.yaml)"]
            APIGW["API Gateway HTTP API<br/>GET /health, /model-info<br/>POST /predict"] --> ALIAS["Lambda alias live<br/>(CodeDeploy canary 10% / 5 min)"]
            ALIAS --> LMB["Lambda container<br/>FastAPI + Mangum"]
        end
        FS["SageMaker Feature Store<br/>(opcional)"]
        CW["CloudWatch<br/>logs + métricas max_psi /<br/>score_psi + alarmas"]
        SNS["SNS alerts (email)"]
        BUD["AWS Budgets"]
    end

    TRAIN -->|"OIDC: lee raw"| RAW
    TRAIN -->|"params, métricas, artefactos,<br/>tags git/data_version"| TRK
    TRAIN -->|"registra versión @challenger;<br/>promote -> @champion si pasa compuerta"| REG
    CD -->|"docker push"| ECR
    CD -->|"cloudformation deploy"| BATCH
    CD -->|"cloudformation deploy"| ONLINE
    ECR --> ECS
    ECR --> LMB
    ECS -->|"lee OOT del periodo"| RAW
    ECS -->|"models:/bank-attrition@champion"| REG
    ECS -->|"scores con id, prob, decil,<br/>segmento, fecha, versión"| SCORES
    ECS -->|"PSI variables + score"| MON
    ECS -->|"PutMetricData"| CW
    LMB -->|"models:/bank-attrition@champion"| REG
    REG --- ART
    TRK --- ART
    CW -->|"max_psi > 0.25 / errores / 5xx"| SNS
    BUD --> SNS
    FS --- FSOFF
    TRAIN -. "publish-features (opcional)" .-> FS
    CLIENT["Sistema del asesor /<br/>contact center"] -->|"JSON cliente"| APIGW
    RET["Área de retención"] -->|"lista priorizada"| SCORES
```

**Disparadores**

| Evento | Workflow / servicio | Resultado |
|---|---|---|
| PR hacia `master` (y push a `master`) | `ci.yml` | Lint, tests (pytest + cobertura), cfn-lint, actionlint, shellcheck, build de imágenes. Check `ci-ok` obligatorio para hacer merge. |
| Merge (push) a `master` | `cd.yml` | Build + push a ECR (tag = SHA), deploy de stacks `batch` y `online` (environment `production` con aprobación), smoke test del endpoint. |
| Merge (push) a `master` | `release-please.yml` | PR `chore: release x.y.z` (CHANGELOG + versión); al mergearlo, tag SemVer `vX.Y.Z` y GitHub Release. |
| PR abierto/editado | `pr-title.yml`, `pr-label.yml` | Valida título Conventional Commit; etiqueta `agent:data` / `agent:ml` / `agent:mlops` / `devops` según scope. |
| `workflow_dispatch` o cron mensual (día 2) | `train.yml` | Entrenamiento (4 modelos + Optuna opcional), registro `@challenger`, job `promote` (compuerta + champion/challenger). |
| Día 1 de cada mes 06:00 Lima | EventBridge Scheduler -> ECS Fargate | Scoring batch del mes anterior + reporte de drift + métricas CloudWatch. |
| Llamada del asesor | API Gateway -> Lambda | Probabilidad de fuga + segmento + oferta sugerida + versión del modelo. |
| `max_psi` > 0.25, tarea fallida, 5xx, errores Lambda | CloudWatch Alarm -> SNS | Email al equipo; criterio de evaluación de reentrenamiento. |

## 2. Secuencia: entrenamiento, registro y promoción

```mermaid
sequenceDiagram
    autonumber
    actor U as Responsable técnico / cron
    participant GA as GitHub Actions (train.yml)
    participant S3 as S3 raw/yyyymm
    participant TR as attrition train
    participant MF as MLflow Tracking
    participant RG as Model Registry
    U->>GA: workflow_dispatch(period, run_optuna, promote)
    GA->>GA: OIDC -> AWS role, secrets MLflow
    GA->>TR: attrition train --period P --no-auto-promote [--tune]
    TR->>S3: lee clientes + requerimientos (sha256 = data_version)
    TR->>TR: build_features -> split train/valid/test 60/20/20 -> Pipeline(imputación+encoding+modelo)
    loop LR, RF, LightGBM, HistGB (+ trials Optuna anidados, CV solo en train)
        TR->>MF: run hijo: params, métricas train/valid, ROC, importancia, matriz de confusión top 20 %
    end
    TR->>TR: selección: max valid_auc con train_auc - valid_auc <= 0.05 (el test no participa)
    TR->>TR: calibración Platt (sigmoide) del elegido sobre valid (umbrales absolutos de segmento)
    TR->>MF: run final-<modelo>: única evaluación en test (AUC, KS, top 20 %, Brier/ECE, tasa por segmento), MLflow Model calibrado (signature + input_example + requirements) y drift_reference.json
    TR->>MF: run padre: tabla comparativa, motivo de selección, stats del score OOT
    TR->>RG: nueva versión N + alias @challenger
    GA->>RG: job promote: attrition promote --version N
    RG-->>GA: compuerta (AUC>=0.70, KS>=0.30, gap<=0.05) y comparación vs @champion
    alt pasa y supera al champion
        RG->>RG: alias @champion -> N
    else no lo supera
        RG->>RG: se mantiene el champion (N queda como challenger)
    end
    Note over RG: en AWS batch y API cargan la version fija de config/model.json (MODEL_VERSION). El alias @champion solo aplica si MODEL_VERSION esta vacio
```

## 3. Secuencia: inferencia batch y online

```mermaid
sequenceDiagram
    autonumber
    participant EB as EventBridge Scheduler
    participant ECS as ECS Fargate (batch)
    participant RG as MLflow Registry
    participant S3 as S3
    participant CW as CloudWatch / SNS
    actor A as Asesor (contact center)
    participant API as API Gateway + Lambda
    EB->>ECS: RunTask (día 1, PERIOD = mes anterior)
    ECS->>RG: load models:/bank-attrition@champion + drift_reference del run
    ECS->>S3: lee raw/P/oot_*.csv
    ECS->>ECS: build_features (misma función que train) -> predict_proba
    ECS->>S3: scores/P/scores_P.csv|parquet (id, prob, decil, segmento, fecha, versión, oferta)
    ECS->>S3: monitoring/P/drift_summary|psi|report
    ECS->>CW: max_psi, n_variables_criticas, score_psi (ModelName, Period)
    CW-->>CW: alarma si max_psi > 0.25 -> SNS email
    A->>API: POST /predict {cliente, requerimientos}
    API->>API: validación pydantic (422 con errores claros)
    API->>RG: (cold start) carga @champion y lo cachea en memoria
    API-->>A: {probabilidad_fuga, segmento_riesgo, oferta, version_modelo, request_id}
```

## 4. Justificación resumida de servicios

| Necesidad | Elección | Alternativa descartada y por qué |
|---|---|---|
| Batch mensual (~14 k clientes, < 2 min) | ECS Fargate + EventBridge Scheduler | SageMaker Batch Transform: exige empaquetar el modelo como SageMaker Model con contenedor de inferencia y no ejecuta el paso de drift ni escribe la tabla de negocio; AWS Batch agrega compute environment y colas innecesarias para 1 tarea/mes. |
| Inferencia online de baja demanda | Lambda (imagen de contenedor) + API Gateway HTTP API | SageMaker real-time endpoint: instancia 24/7 (decenas de USD/mes como mínimo) frente a ~USD 0 en Lambda para el volumen del caso; Lambda admite imágenes de hasta 10 GB (LightGBM + MLflow ~1 GB). El cold start (5-15 s) se mitiga con `ProvisionedConcurrency` durante la demo. |
| Tracking + Registry compartido | MLflow en EC2 (t3.medium; t3.small se quedaba sin memoria) con artefactos en S3 y basic-auth | SageMaker managed MLflow: costo mínimo mayor; documentado como alternativa en `docs/infra/DEPLOY.md`. |
| Feature Store (opcional) | SageMaker Feature Store (online + offline) | El esquema lo genera `build_features` (misma función en train, batch y online). |
| CI/CD y credenciales | GitHub Actions + OIDC (sin access keys) + environment `production` | Access keys en secrets: riesgo de fuga y rotación manual. |
| Monitoreo y costos | CloudWatch (logs, métricas, alarmas) + SNS + AWS Budgets | - |
