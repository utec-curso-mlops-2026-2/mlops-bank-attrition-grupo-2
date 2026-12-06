# Changelog

Todos los cambios relevantes del proyecto se documentan en este archivo.
Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y versionado
[SemVer](https://semver.org/lang/es/).

## [1.2.0](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.1.0...v1.2.0) (2026-12-06)


### Agregado

* **mlops:** alarma de calidad del modelo en el canary ([#23](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/23)) ([c4f78d9](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/c4f78d9e1901ca485de1d5d81863565944be7136))


### Corregido

* **ml:** selecciona el modelo con CV y deja el test solo para reporte y compuerta ([#25](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/25)) ([a93f14a](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/a93f14a47a7ee7ea179519e6607503963667ef2d))

## [1.1.0](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.0.3...v1.1.0) (2026-12-06)


### Agregado

* **mlops:** fija la versión del modelo en el despliegue online ([#21](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/21)) ([97b520e](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/97b520eed4b72aaed90a8d01bf76483b46fdb4f7))

## [1.0.3](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.0.2...v1.0.3) (2026-12-04)


### Build y dependencias

* **deps:** consolida actualizaciones de Dependabot ([#19](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/19)) ([601d6b1](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/601d6b114be1e0c4572d8e56facd5915a4c84e44))

## [1.0.2](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.0.1...v1.0.2) (2026-12-04)


### Documentación

* completar informe técnico con evidencias reales ([#17](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/17)) ([d39c75b](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/d39c75b4763b63940d8c6324da0b4f50d0c5389d))

## [1.0.1](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.0.0...v1.0.1) (2026-12-02)


### Corregido

* **devops:** corrige lectura de status en smoke test ([#16](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/16)) ([65a87d3](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/65a87d3e924a4941eb9aa44d23e3a5d79d58ec6f))
* **devops:** soporta subject OIDC inmutable de GitHub ([#14](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/14)) ([04cae21](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/04cae2104b1c20e11ab2d0b00acd19e8f2b4b925))
* **mlops:** corrige expresion de la alarma de drift ([#15](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/15)) ([e18d5b7](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/e18d5b7ce2506a0cfd67021b43e4a7257b2490a2))


### CI/CD

* **devops:** migra de gitflow a trunk-based ([#8](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/8)) ([d2b989f](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/d2b989f678d4ebb905d3f13d3a435db0482bafb7))

## [Sin publicar]

### Agregado
- `attrition simulate-drift`: simulación reproducible de data drift (6 escenarios de negocio) y
  concept drift (`concept_shift`) con criterio de reentrenamiento (`monitoring.performance`) y
  publicación opcional en CloudWatch para probar la alarma (bonus B3).
- `attrition train --period YYYYMM` (o `TRAIN_PERIOD`) y `--auto-promote/--no-auto-promote`.
- `attrition publish-features --dry-run`: muestra el esquema del Feature Group sin AWS.
- Overrides por entorno `CLOUDWATCH_METRICS_ENABLED`, `CLOUDWATCH_NAMESPACE`,
  `FEATURE_STORE_ENABLED`, `FEATURE_GROUP_NAME`, `FEATURE_STORE_ROLE_ARN`.
- Target `make simulate-drift`.
- Documentación: README, arquitectura (Mermaid), informe técnico, plan de monitoreo, guion de
  demo, evidencias, autoevaluación, guía de contribución y de configuración de GitHub.

### Cambiado
- `train.yml` usa los flags del CLI en lugar de generar una configuración derivada.
- `scripts/batch_entrypoint.sh` ya no reescribe el config para habilitar CloudWatch.
- Feature Store: el Feature Group lo crea el paquete con el esquema de `build_features`
  (`event_time`, ID `Integral`, numéricas `Fractional`); el stack `sagemaker-feature-store.yaml`
  provee rol IAM y base Glue.

### Corregido
- Imagen online (Lambda): se instala `libgomp` requerido por LightGBM.
- `.gitignore`: se excluyen `infra/parameters/*.json` reales (solo se versionan `*.example.json`).

## [1.0.0] - 2026-11-26

### Agregado
- Paquete `attrition` (CLI Typer): `upload-raw`, `train` (4 modelos + Optuna con runs anidados),
  `promote` (compuerta + champion/challenger), `score-batch`, `drift` (PSI), `publish-features`,
  `serve` (FastAPI).
- Feature engineering compartido por entrenamiento, batch y API (150 variables).
- MLflow: tracking con tags de commit y versión de datos, modelos con signature/input example/
  entorno, Model Registry con aliases.
- Infraestructura CloudFormation: base (S3, ECR, SNS, Budgets, OIDC), MLflow en EC2, batch
  (ECS Fargate + EventBridge Scheduler + alarmas), online (API Gateway + Lambda con canary),
  SageMaker Feature Store (opcional).
- GitHub Actions: `ci.yml`, `train.yml`, `cd.yml`; Docker (batch, online, MLflow local) y
  docker-compose.
- Tests unitarios y de integración local (pytest).

[Sin publicar]: https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.0.0...master
[1.0.0]: https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/releases/tag/v1.0.0
