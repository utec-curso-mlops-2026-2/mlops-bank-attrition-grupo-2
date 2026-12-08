# UTEC Bank Attrition - comandos de desarrollo, Docker y despliegue (CloudFormation).
# `make` o `make help` lista los targets.
SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

PYTHON        ?= python3
VENV          ?= .venv
PY            := $(VENV)/bin/python
PIP           := $(VENV)/bin/pip
ATTRITION     := $(VENV)/bin/attrition
CFN_LINT      ?= cfn-lint

PERIOD        ?= $(shell $(PYTHON) -c "import datetime as d; t=d.date.today().replace(day=1)-d.timedelta(days=1); print(t.strftime('%Y%m'))")
CONFIG        ?= config/config.yaml

# --- AWS / CloudFormation
AWS_REGION    ?= us-east-1
PROJECT_NAME  ?= utec-bank-attrition
ENV_NAME      ?= prod
BASE_STACK    ?= $(PROJECT_NAME)-base
MLFLOW_STACK  ?= $(PROJECT_NAME)-mlflow
BATCH_STACK   ?= $(PROJECT_NAME)-batch
ONLINE_STACK  ?= $(PROJECT_NAME)-online
FS_STACK      ?= $(PROJECT_NAME)-feature-store
CFN_DIR       := infra/cloudformation
PARAMS_DIR    := infra/parameters
IMAGE_TAG     ?= $(shell git rev-parse HEAD 2>/dev/null || echo local)
# Version del modelo que sirve la API online (fuente de verdad: config/model.json)
MODEL_VERSION ?= $(shell $(PYTHON) -c "import json; print(json.load(open('config/model.json'))['version'])" 2>/dev/null)
# Compuerta de calidad del canary (alarma ModelHighRiskAlarm), tambien desde config/model.json
MAX_HIGH_RISK_RATE ?= $(shell $(PYTHON) -c "import json; print(json.load(open('config/model.json')).get('max_high_risk_rate', 0.22))" 2>/dev/null)
MIN_PREDICTIONS    ?= $(shell $(PYTHON) -c "import json; print(json.load(open('config/model.json')).get('min_predictions', 30))" 2>/dev/null)
CFN_ROLE_ARN  ?=
TMP_DIR       := $(patsubst %/,%,$(or $(TMPDIR),/tmp))

AWS           := aws --region $(AWS_REGION)
CFN_TAGS      := Project=$(PROJECT_NAME) Env=$(ENV_NAME)
ROLE_FLAG     := $(if $(CFN_ROLE_ARN),--role-arn $(CFN_ROLE_ARN),)

# --- Docker
BATCH_IMAGE   ?= attrition-batch
ONLINE_IMAGE  ?= attrition-online
PLATFORM      ?= linux/amd64
COMPOSE       ?= docker compose

.PHONY: help setup lint format test train promote score drift simulate-drift publish-features serve upload-raw \
        docker-build docker-build-batch docker-build-online compose-up compose-down compose-logs \
        compose-batch cfn-lint shellcheck validate deploy-base deploy-mlflow deploy-batch \
        deploy-online deploy-feature-store deploy-all ecr-push outputs smoke-test traffic teardown \
        traffic-live demo-model canary-demo canary-watch canary-restore \
        prepare-lotes evaluate-labels monitor-lotes upload-lote \
        teardown-all mlflow-stop mlflow-start clean

help: ## Muestra esta ayuda
	@awk 'BEGIN {FS = ":.*?## "; printf "\nUso: make \033[36m<target>\033[0m [VAR=valor]\n\n"} \
	  /^##@/ {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)} \
	  /^[a-zA-Z0-9_-]+:.*?## / {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Variables utiles: PERIOD=$(PERIOD) AWS_REGION=$(AWS_REGION) IMAGE_TAG=<git sha> CFN_ROLE_ARN=<arn>"

##@ Desarrollo
setup: ## Crea .venv e instala el paquete + dependencias de desarrollo
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip wheel
	@if [[ -f requirements-dev.txt ]]; then $(PIP) install -r requirements-dev.txt; fi
	$(PIP) install -e ".[dev]"

lint: ## ruff check (codigo) + shellcheck (scripts)
	$(VENV)/bin/ruff check .
	@$(MAKE) --no-print-directory shellcheck

format: ## ruff format + autofix
	$(VENV)/bin/ruff check --fix .
	$(VENV)/bin/ruff format .

test: ## pytest con cobertura (coverage.xml)
	$(VENV)/bin/pytest --cov=attrition --cov-report=term --cov-report=xml

train: ## Entrena, registra en MLflow (TUNE=1 activa Optuna)
	$(ATTRITION) --config $(CONFIG) train $(if $(TUNE),--tune,--no-tune)

promote: ## Compuerta champion/challenger y promocion
	$(ATTRITION) --config $(CONFIG) promote

score: ## Batch scoring del periodo (PERIOD=YYYYMM, default mes anterior)
	$(ATTRITION) --config $(CONFIG) score-batch --period $(PERIOD)

drift: ## Reporte de drift PSI del periodo
	$(ATTRITION) --config $(CONFIG) drift --period $(PERIOD)

SCENARIO      ?= all
INTENSITY     ?= 0.5
simulate-drift: ## SIMULA drift (SCENARIO=all|income_shift|digital_decline|complaints_spike|payroll_loss|new_customers|combined|concept_shift INTENSITY=0.5)
	$(ATTRITION) --config $(CONFIG) simulate-drift --period $(PERIOD) --scenario $(SCENARIO) --intensity $(INTENSITY)

publish-features: ## Publica features en SageMaker Feature Store (opcional)
	$(ATTRITION) --config $(CONFIG) publish-features --period $(PERIOD)

serve: ## API FastAPI local en :8000
	$(ATTRITION) --config $(CONFIG) serve

upload-raw: ## Sube data/raw/<PERIOD> a s3://<DATA_BUCKET>/raw/<PERIOD>/
	./scripts/upload_raw.sh $(PERIOD) data/raw/$(PERIOD)

##@ Lotes de la guia de drift (docs/monitoring/LOTES.md)
LOTES_DIR     ?= ../data/archive
EVAL_DATE     ?=
CONTROL_PERIOD ?= 202412
prepare-lotes: ## Lote_*.xlsx de LOTES_DIR -> data/raw/<p>/oot_*.csv + data/labels/<p>/etiquetas.csv
	$(ATTRITION) --config $(CONFIG) prepare-lotes $(wildcard $(LOTES_DIR)/Lote_*.xlsx)

evaluate-labels: ## Scores + etiquetas del PERIOD (EVAL_DATE=YYYY-MM-DD, CONTROL_PERIOD=202412)
	$(ATTRITION) --config $(CONFIG) evaluate-labels --period $(PERIOD) \
	  $(if $(EVAL_DATE),--eval-date $(EVAL_DATE),) --control-period $(CONTROL_PERIOD)

monitor-lotes: ## score + drift + etiquetas de 202409..202502 -> docs/results/monitoreo_lotes.md
	$(ATTRITION) --config $(CONFIG) monitor-lotes --control-period $(CONTROL_PERIOD) \
	  $(if $(EVAL_DATE),--eval-date $(EVAL_DATE),)

upload-lote: ## Sube raw + etiquetas de PERIOD a S3 (requiere DATA_BUCKET y credenciales AWS)
	$(ATTRITION) --config $(CONFIG) upload-raw --period $(PERIOD) --labels

##@ Docker / local sin AWS
docker-build: docker-build-batch docker-build-online ## Construye ambas imagenes (sin push)

docker-build-batch: ## Imagen batch (ECS Fargate)
	docker build --platform $(PLATFORM) -f docker/batch.Dockerfile -t $(BATCH_IMAGE):$(IMAGE_TAG) .

docker-build-online: ## Imagen online (Lambda container)
	docker build --platform $(PLATFORM) -f docker/online.Dockerfile -t $(ONLINE_IMAGE):$(IMAGE_TAG) .

compose-up: ## Levanta S3 local + MLflow (:5000) + API (:8080)
	$(COMPOSE) up -d --build
	@echo "MLflow: http://localhost:5000  API: http://localhost:8080/health  S3: http://localhost:8333"

compose-down: ## Detiene el entorno local (V=1 borra volumenes)
	$(COMPOSE) down $(if $(V),-v,)

compose-logs: ## Logs del entorno local
	$(COMPOSE) logs -f --tail=100

compose-batch: ## Corre el batch scoring dentro de docker-compose (PERIOD=...)
	PERIOD=$(PERIOD) $(COMPOSE) --profile batch run --rm batch

##@ Validacion IaC
cfn-lint: ## Valida las plantillas CloudFormation
	$(CFN_LINT) $(CFN_DIR)/*.yaml

shellcheck: ## shellcheck de scripts/*.sh (si esta instalado)
	@if command -v shellcheck >/dev/null; then shellcheck -x scripts/*.sh && echo "shellcheck OK"; \
	 else echo "shellcheck no instalado, se omite"; fi

validate: cfn-lint shellcheck ## cfn-lint + shellcheck + JSON de parametros
	@for f in $(PARAMS_DIR)/*.json; do $(PYTHON) -m json.tool "$$f" >/dev/null && echo "ok $$f"; done

##@ Despliegue AWS (orden: base -> mlflow -> batch -> online)
deploy-base: ## Stack base: S3, ECR, SNS, Budget, OIDC GitHub (infra/parameters/base.json)
	$(PYTHON) scripts/cfn_params.py $(PARAMS_DIR)/base.json ProjectName=$(PROJECT_NAME) Env=$(ENV_NAME) > $(TMP_DIR)/cfn-base.json
	$(AWS) cloudformation deploy --stack-name $(BASE_STACK) --template-file $(CFN_DIR)/base.yaml \
	  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
	  --parameter-overrides file://$(TMP_DIR)/cfn-base.json --tags $(CFN_TAGS)
	@$(MAKE) --no-print-directory outputs STACK=$(BASE_STACK)

deploy-mlflow: ## Stack MLflow en EC2 (infra/parameters/mlflow.json)
	$(PYTHON) scripts/cfn_params.py $(PARAMS_DIR)/mlflow.json BaseStackName=$(BASE_STACK) > $(TMP_DIR)/cfn-mlflow.json
	$(AWS) cloudformation deploy --stack-name $(MLFLOW_STACK) --template-file $(CFN_DIR)/mlflow.yaml \
	  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset $(ROLE_FLAG) \
	  --parameter-overrides file://$(TMP_DIR)/cfn-mlflow.json --tags $(CFN_TAGS)
	@$(MAKE) --no-print-directory outputs STACK=$(MLFLOW_STACK)

deploy-batch: ## Stack batch ECS + Scheduler (IMAGE_TAG debe existir en ECR; modelo = config/model.json)
	@echo "Modelo batch: $(MODEL_VERSION) (config/model.json; misma version que la API online)"
	$(PYTHON) scripts/cfn_params.py $(PARAMS_DIR)/batch.json ImageTag=$(IMAGE_TAG) ModelVersion=$(MODEL_VERSION) \
	  BaseStackName=$(BASE_STACK) MlflowStackName=$(MLFLOW_STACK) > $(TMP_DIR)/cfn-batch.json
	$(AWS) cloudformation deploy --stack-name $(BATCH_STACK) --template-file $(CFN_DIR)/batch.yaml \
	  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset $(ROLE_FLAG) \
	  --parameter-overrides file://$(TMP_DIR)/cfn-batch.json --tags $(CFN_TAGS) GitSha=$(IMAGE_TAG)
	@$(MAKE) --no-print-directory outputs STACK=$(BATCH_STACK)

deploy-online: ## Stack online Lambda + HTTP API (IMAGE_TAG debe existir en ECR)
	@$(PYTHON) -c "import sys; r=float('$(MAX_HIGH_RISK_RATE)'); n=int('$(MIN_PREDICTIONS)'); \
	  sys.exit(0 if 0 < r <= 0.95 and n >= 1 else 'config/model.json: max_high_risk_rate (0-0.95] / min_predictions >= 1')"
	@echo "Modelo online: $(MODEL_VERSION) | compuerta: max_high_risk_rate=$(MAX_HIGH_RISK_RATE) min_predictions=$(MIN_PREDICTIONS)"
	$(PYTHON) scripts/cfn_params.py $(PARAMS_DIR)/online.json ImageTag=$(IMAGE_TAG) \
	  ModelVersion=$(MODEL_VERSION) MaxHighRiskRate=$(MAX_HIGH_RISK_RATE) MinPredictions=$(MIN_PREDICTIONS) \
	  BaseStackName=$(BASE_STACK) MlflowStackName=$(MLFLOW_STACK) > $(TMP_DIR)/cfn-online.json
	$(AWS) cloudformation deploy --stack-name $(ONLINE_STACK) --template-file $(CFN_DIR)/online.yaml \
	  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset $(ROLE_FLAG) \
	  --parameter-overrides file://$(TMP_DIR)/cfn-online.json --tags $(CFN_TAGS) GitSha=$(IMAGE_TAG)
	@$(MAKE) --no-print-directory outputs STACK=$(ONLINE_STACK)

deploy-feature-store: ## (Opcional) Stack SageMaker Feature Store
	$(PYTHON) scripts/cfn_params.py $(PARAMS_DIR)/sagemaker-feature-store.json BaseStackName=$(BASE_STACK) > $(TMP_DIR)/cfn-fs.json
	$(AWS) cloudformation deploy --stack-name $(FS_STACK) --template-file $(CFN_DIR)/sagemaker-feature-store.yaml \
	  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset $(ROLE_FLAG) \
	  --parameter-overrides file://$(TMP_DIR)/cfn-fs.json --tags $(CFN_TAGS)

deploy-all: deploy-base deploy-mlflow ecr-push deploy-batch deploy-online ## Todo en orden (manual, sin CD)

ecr-push: docker-build ## Build + push manual a ECR con IMAGE_TAG (normalmente lo hace cd.yml)
	@registry=$$($(AWS) sts get-caller-identity --query Account --output text).dkr.ecr.$(AWS_REGION).amazonaws.com; \
	$(AWS) ecr get-login-password | docker login --username AWS --password-stdin $$registry; \
	for img in batch online; do \
	  src=attrition-$$img:$(IMAGE_TAG); dst=$$registry/$(PROJECT_NAME)-$$img:$(IMAGE_TAG); \
	  docker tag $$src $$dst && docker push $$dst; \
	done

outputs: ## Muestra outputs de un stack (STACK=nombre)
	@$(AWS) cloudformation describe-stacks --stack-name $(STACK) \
	  --query "Stacks[0].Outputs[].[OutputKey,OutputValue]" --output table

smoke-test: ## Smoke test de la API desplegada (API_URL=... o se lee del stack online)
	@url="$${API_URL:-$$($(AWS) cloudformation describe-stacks --stack-name $(ONLINE_STACK) \
	  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" --output text)}"; \
	API_URL="$$url" ./scripts/smoke_test.sh examples/request.json

TRAFFIC_N       ?= 1500
TRAFFIC_MINUTES ?= 5
traffic: ## Trafico a /predict durante el canary (TRAFFIC_N=1500 TRAFFIC_MINUTES=5 DRY_RUN=1; API_URL o stack)
	@url="$${API_URL:-}"; \
	if [[ -z "$$url" && -z "$(DRY_RUN)" ]]; then url="$$($(AWS) cloudformation describe-stacks --stack-name $(ONLINE_STACK) \
	  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" --output text)"; fi; \
	$(PYTHON) scripts/traffic.py --api-url "$$url" --requests $(TRAFFIC_N) --minutes $(TRAFFIC_MINUTES) \
	  --period $(or $(TRAFFIC_PERIOD),202408) $(if $(DRY_RUN),--dry-run,)

##@ Demo en vivo del canary (docs/demo/DEMO_CANARY.md)
TRAFFIC_RATE  ?= 8
traffic-live: ## T1: una linea por request con el modelo que responde (TRAFFIC_RATE=8, N=<tope>; Ctrl-C)
	@url="$${API_URL:-$$($(AWS) cloudformation describe-stacks --stack-name $(ONLINE_STACK) \
	  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" --output text)}"; \
	$(PYTHON) scripts/traffic.py --live --api-url "$$url" --rate $(TRAFFIC_RATE) \
	  --period $(or $(TRAFFIC_PERIOD),202408) $(if $(N),--requests $(N),)

demo-model: ## Registra version demo en MLflow (KIND=buena|mala; no mueve aliases; DRY_RUN=1 valida)
	@if [[ "$(KIND)" != "buena" && "$(KIND)" != "mala" ]]; then echo "Uso: make demo-model KIND=buena|mala"; exit 2; fi
	AWS_REGION=$(AWS_REGION) MLFLOW_STACK=$(MLFLOW_STACK) $(PY) scripts/register_demo_model.py --kind $(KIND) $(if $(DRY_RUN),--dry-run,)

canary-demo: ## T3: canary 10 % / 10 min del modelo VERSION=N sin PR (update-stack del stack online)
	@if [[ -z "$(VERSION)" ]]; then echo "Uso: make canary-demo VERSION=N"; exit 2; fi
	AWS_REGION=$(AWS_REGION) $(PY) scripts/canary_demo.py --version $(VERSION) --stack $(ONLINE_STACK) \
	  --project $(PROJECT_NAME) --env $(ENV_NAME)

canary-watch: ## T2: estado del canary, reparto del alias live y alarmas cada 5 s (solo lectura)
	AWS_REGION=$(AWS_REGION) $(PY) scripts/canary_watch.py --stack $(ONLINE_STACK) \
	  --project $(PROJECT_NAME) --env $(ENV_NAME) $(if $(CURRENT),--current,)

canary-restore: ## Vuelve el stack online al modelo de config/model.json (AllAtOnce)
	AWS_REGION=$(AWS_REGION) $(PY) scripts/canary_demo.py --version $(MODEL_VERSION) --stack $(ONLINE_STACK) \
	  --project $(PROJECT_NAME) --env $(ENV_NAME) --preference CodeDeployDefault.LambdaAllAtOnce --no-prewarm

##@ Costos / limpieza
mlflow-stop: ## Detiene la EC2 de MLflow (ahorro entre demos; la EIP asociada sigue cobrando IPv4)
	$(AWS) ec2 stop-instances --instance-ids $$($(AWS) cloudformation describe-stacks --stack-name $(MLFLOW_STACK) \
	  --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text)

mlflow-start: ## Arranca la EC2 de MLflow
	$(AWS) ec2 start-instances --instance-ids $$($(AWS) cloudformation describe-stacks --stack-name $(MLFLOW_STACK) \
	  --query "Stacks[0].Outputs[?OutputKey=='InstanceId'].OutputValue" --output text)

teardown: ## Borra online, batch, feature-store y mlflow (pide confirmacion)
	AWS_REGION=$(AWS_REGION) PROJECT_NAME=$(PROJECT_NAME) ./scripts/teardown.sh

teardown-all: ## Igual que teardown + stack base (el bucket S3 se conserva)
	AWS_REGION=$(AWS_REGION) PROJECT_NAME=$(PROJECT_NAME) ./scripts/teardown.sh --include-base

clean: ## Limpia caches locales
	rm -rf .pytest_cache .ruff_cache htmlcov coverage.xml smoke-evidence
	find . -type d -name __pycache__ -not -path "./$(VENV)/*" -prune -exec rm -rf {} +
