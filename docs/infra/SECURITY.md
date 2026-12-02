# Seguridad - UTEC Bank Attrition

Resumen de los controles de seguridad de la infraestructura y del CI/CD, y de lo que queda como
riesgo aceptado para un proyecto académico.

## 1. Identidad: GitHub OIDC (sin access keys)

- `base.yaml` crea el proveedor `token.actions.githubusercontent.com` y el rol `GitHubActionsOIDCRole`
  (output `GitHubActionsRoleArn` -> secret `AWS_ROLE_ARN`).
- La *trust policy* exige `aud = sts.amazonaws.com` y restringe `sub` a:
  - `repo:<org>/<repo>:ref:refs/heads/master`
  - `repo:<org>/<repo>:environment:production`
  - `repo:<org>@<orgId>/<repo>@<repoId>:ref:refs/heads/master`
  - `repo:<org>@<orgId>/<repo>@<repoId>:environment:production`
  Las dos últimas son el *subject inmutable* que GitHub emite cuando el repo tiene
  `use_immutable_subject: true` (incluye los IDs numéricos, parámetros `GitHubOrgId` y
  `GitHubRepoId`; no cambia si el repo se renombra o transfiere). Sin ellas el rol rechaza el token
  con `Not authorized to perform sts:AssumeRoleWithWebIdentity`.
  Nota: el permission set SSO del curso no permite `iam:UpdateAssumeRolePolicy`; para cambiar la
  trust policy se reemplaza el rol (nuevo logical ID) y se actualiza el secret `AWS_ROLE_ARN`.
  Forks, otras ramas y otros repos no pueden asumir el rol.
- La GitHub App `attrition-bot[bot]` solo tiene permisos *Contents* y *Pull requests* sobre el
  repo; no accede a secrets, environments ni AWS, y sus PRs requieren aprobación humana.
- Las credenciales son temporales (máx. 1 h) y se piden solo en los jobs que las necesitan
  (`permissions: id-token: write` a nivel de job; el resto del workflow tiene `contents: read`).
- No existen usuarios IAM ni access keys de larga duración para CI/CD.

## 2. Mínimo privilegio

| Rol | Puede | No puede |
|---|---|---|
| `GitHubActionsOIDCRole` | push/pull a los 2 repos ECR; crear/actualizar change sets en stacks `utec-bank-attrition-*`; `iam:PassRole` **solo** del rol de ejecución de CloudFormation; leer/escribir `raw/`, `scores/`, `monitoring/`; `ecs:RunTask` en clusters del proyecto | crear recursos directamente, borrar stacks, leer `mlflow-artifacts/`, tocar IAM |
| `CfnExecutionRole` | lo que CloudFormation necesita para los stacks de la app; IAM limitado a roles/instance profiles bajo el path `/utec-bank-attrition/` | crear roles fuera del path del proyecto (evita escalamiento a admin) |
| Task role batch | `GetObject` en `raw/` (y lectura de `mlflow-artifacts/`), `Get/PutObject` en `scores/` y `monitoring/`, `PutMetricData` solo en el namespace del proyecto | borrar objetos, leer otros prefijos |
| Execution role batch | pull ECR, logs, leer **un** secreto (MLflow) | todo lo demás |
| Rol Lambda | escribir en su log group, leer `mlflow-artifacts/` | escribir en S3, otros servicios |
| Rol EC2 MLflow | `mlflow-artifacts/` y `mlflow-backups/`, leer su secreto, SSM core | resto del bucket |
| Rol Scheduler | `ecs:RunTask` de la task definition del batch en ese cluster + `PassRole` de sus 2 roles | otras tareas |

El borrado de stacks (`teardown`) lo hace una persona con credenciales de administrador, no el CI.

## 3. Secretos

| Secreto | Dónde vive | Cómo se consume |
|---|---|---|
| Password de MLflow (basic-auth) | AWS Secrets Manager (generado por `mlflow.yaml`, 32 caracteres) | EC2: lo lee con su instance role al arrancar. Batch: `secrets` de ECS (inyectado al iniciar el contenedor). Lambda: dynamic reference `{{resolve:secretsmanager:...}}` resuelto por CloudFormation. GitHub: secrets `MLFLOW_TRACKING_*` |
| ARNs de roles | GitHub secrets `AWS_ROLE_ARN`, `CFN_EXECUTION_ROLE_ARN` | `configure-aws-credentials`, `--role-arn` |
| Token ECR | efímero (`amazon-ecr-login`, `mask-password: true`) | push de imágenes |

Reglas:
- Nunca commitear `.env`, `infra/parameters/*.json` con datos reales, ni credenciales (revisado en el checklist del PR).
- Los workflows no hacen `echo` de secretos; se pasan por `env:` y GitHub los enmascara en los logs.
- Limitación conocida: con la dynamic reference, el valor queda visible en la configuración de la
  Lambda para quien tenga `lambda:GetFunctionConfiguration`. Mejora posible: leer el secreto en runtime
  con la extensión *AWS Parameters and Secrets Lambda Extension* y dar `secretsmanager:GetSecretValue` al rol.

### Rotación

1. **Password de MLflow**: generar un valor nuevo en Secrets Manager
   (`aws secretsmanager put-secret-value --secret-id <arn> --secret-string '{"username":"mlflow-admin","password":"<nuevo>"}'`),
   cambiarlo en MLflow (`POST /api/2.0/mlflow/users/update-password` con el password anterior),
   actualizar los secrets de GitHub, y redeployar `online` (re-resuelve la dynamic reference).
   El batch lo toma automáticamente en la siguiente ejecución.
   Alternativa: borrar y recrear el stack `mlflow` (genera un secreto nuevo).
2. **Roles OIDC**: no tienen credenciales que rotar. Para revocar acceso de inmediato: quitar la
   rama/environment de la trust policy o borrar el rol.
3. **Dependabot** abre PRs semanales para dependencias pip, GitHub Actions y las imágenes base de Docker.

## 4. Red y datos

- S3: Block Public Access completo, `BucketOwnerEnforced`, cifrado SSE-S3, versionado, política que
  deniega tráfico sin TLS, lifecycle para `scores/` y `monitoring/`.
- ECR: tags inmutables, scan on push, lifecycle (10 imágenes).
- EC2 MLflow: IMDSv2 obligatorio, EBS cifrado, sin SSH (Session Manager), SG con un único puerto
  abierto al `AllowedCidr`; egress solo 80/443.
  - Riesgo aceptado: el default `0.0.0.0/0` existe porque los runners de GitHub y la Lambda (fuera de
    VPC) salen por IPs públicas variables; el control efectivo es basic-auth. En producción real:
    TLS (ALB/ACM o nginx con certificado), Lambda y Fargate en VPC con subnets privadas y SG-a-SG,
    o SageMaker managed MLflow con IAM.
  - El tráfico a MLflow es HTTP sin TLS: las credenciales básicas viajan en claro. Mitigación para
    la demo: `AllowedCidr` restringido cuando se pueda y rotación del password después de la presentación.
- API: throttling en el stage (`ThrottlingRateLimit`/`BurstLimit`), `ReservedConcurrency` opcional
  como límite de costo, access logs, y `PredictAuthorization=AWS_IAM` para exigir SigV4 en `/predict`
  (HTTP API no soporta API keys; si se necesitan, usar REST API con usage plans).
- Contenedores: usuario no root en la imagen batch y MLflow local; la Lambda corre con el usuario sin
  privilegios del runtime y sistema de archivos de solo lectura salvo `/tmp`.

## 5. Supply chain

- Imágenes base con versión fija (`python:3.12.16-slim-bookworm`,
  `public.ecr.aws/lambda/python:3.12.2026.11.04.21-x86_64`), dependencias fijadas en `requirements.txt`.
- Actions de terceros por versión mayor (`@v5`, `@v6`); para mayor rigor, fijarlas por SHA de commit.
- CI corre `cfn-lint`, `actionlint`, `shellcheck`, `ruff` y build de ambas imágenes en cada PR.
- `CODEOWNERS` + branch protection: ningún cambio llega a `master` sin revisión y sin `ci-ok` en verde.

## 6. Auditoría y alertas

- CloudTrail (habilitado por defecto en la cuenta) registra cada `AssumeRoleWithWebIdentity` con la
  rama/environment del workflow (`roleSessionName = gha-<job>-<run_id>`).
- SNS envía por email: drift crítico, fallas del batch, 5XX/latencia/errores de la API, status check
  de MLflow y alertas de presupuesto.
