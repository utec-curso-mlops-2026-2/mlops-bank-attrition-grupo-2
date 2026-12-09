# Changelog

Todos los cambios relevantes del proyecto se documentan en este archivo.
Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y versionado
[SemVer](https://semver.org/lang/es/).

## [1.3.1](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.3.0...v1.3.1) (2026-12-09)


### Documentación

* agrega a Alexander Rodríguez Carreño como integrante del Grupo 2 ([#44](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/44)) ([f7be209](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/f7be2092b099a0c49fdfbec09e42284e8ff11e78))
* versión final del informe con evidencia del hook de pre-calentamiento ([#42](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/42)) ([e1331ee](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/e1331ee1627dcdd3d637dfc65d760a335961624a))

## [1.3.0](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/compare/v1.2.0...v1.3.0) (2026-12-08)


### Agregado

* **ml:** excluye DICTAMEN de las variables del modelo ([#36](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/36)) ([07c522f](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/07c522f4cc79a197d1d8b73c96f167dbfd5c6f45))
* **mlops:** el batch usa la versión del modelo de config/model.json ([#39](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/39)) ([19d7bf7](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/19d7bf7274f1cf88c639c645b511f375a91874df))
* **mlops:** herramientas para la demo en vivo del canary del modelo ([#26](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/26)) ([dd5938a](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/dd5938ab71373bfc50280c662febe4bd0bfe6c1a))
* **mlops:** prepara los lotes nuevos y evalúa con etiquetas ([#35](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/35)) ([04e3859](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/04e38596750ad0137a465a002c8fbfb9d00fd184))
* **ml:** promueve el modelo v2 (sin DICTAMEN) a la API online ([#37](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/37)) ([6eb67ef](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/6eb67ef3902c87a4a32ececa15b8bb3e29b39247))
* **ml:** split train/valid/test, calibración y métricas top 20 % ([#28](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/28)) ([b0d4e56](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/b0d4e56ebf2fac3ef86334528867b149722dfcc7))


### Corregido

* **mlops:** pre-calienta la nueva versión antes del canary (hook de CodeDeploy) ([#40](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/40)) ([6269928](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/6269928dc0d1b27e7d75a9284bfd58cc12daf669))


### Build y dependencias

* **deps:** consolida actualizaciones de Dependabot (07/12) ([#34](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/34)) ([a6b3423](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/a6b3423b116a6e0e06aaafe652ad530707efe217))


### Documentación

* evidencia del canary real v1 → v2 ([#38](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/38)) ([99f9690](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/99f96905cf5307e14147a1272430ec4c45e7e286))
* resultados del monitoreo de lotes con la v2 en AWS ([#41](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/issues/41)) ([e060e47](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2/commit/e060e4711d77e132b68e5d07ad709b3651a9f7ff))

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
