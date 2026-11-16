# Guía de contribución

## 1. Modelo de ramas (gitflow)

| Rama | Propósito | Se crea desde | Se integra en | Protegida |
|---|---|---|---|---|
| `master` | Código en producción. Cada merge dispara `cd.yml` (deploy a AWS). | - | - | Sí |
| `develop` | Integración continua del trabajo del equipo. | `master` | `master` (vía `release/*` o PR directo) | Sí |
| `feature/<descripcion>` | Una funcionalidad o cambio acotado (p.ej. `feature/drift-psi`). | `develop` | `develop` | No |
| `release/<x.y.z>` (opcional) | Congelar una versión, ajustar `CHANGELOG.md` y versión en `pyproject.toml`. | `develop` | `master` y `develop` | No |
| `hotfix/<descripcion>` (opcional) | Corrección urgente en producción. | `master` | `master` y `develop` | No |

Reglas:
- **Nunca** se hace push directo a `master` ni a `develop`: todo entra por Pull Request.
- Nombres en minúsculas y con guiones: `feature/api-validacion-errores`.
- Ramas cortas (1-3 días). Rebase o merge de `develop` frecuente para evitar conflictos grandes.

```bash
git switch develop && git pull
git switch -c feature/simulacion-drift
# ... commits atómicos ...
git push -u origin feature/simulacion-drift
gh pr create --base develop --fill            # o desde la web
```

## 2. Commits: Conventional Commits

Formato: `<tipo>(<ámbito opcional>): <descripción en imperativo>`

| Tipo | Uso | Ejemplo |
|---|---|---|
| `feat` | Nueva funcionalidad | `feat(monitoring): agregar PSI del score al reporte de drift` |
| `fix` | Corrección de bug | `fix(features): descartar requerimientos posteriores al mes de referencia` |
| `docs` | Documentación | `docs(readme): agregar ejemplo de request/response` |
| `test` | Tests | `test(api): validar 422 con EDAD fuera de rango` |
| `refactor` | Cambio interno sin cambiar comportamiento | `refactor(cli): extraer overrides de train` |
| `ci` | Workflows de GitHub Actions | `ci(train): usar --period y --no-auto-promote` |
| `build` | Docker, dependencias | `build(docker): instalar libgomp en la imagen Lambda` |
| `chore` | Mantenimiento | `chore: actualizar .gitignore` |
| `perf` | Rendimiento | `perf(batch): vectorizar asignación de deciles` |

- Commits **pequeños y atómicos** (un cambio lógico por commit), que pasen `make lint test`.
- `BREAKING CHANGE:` en el cuerpo si se rompe el contrato del CLI, del config o de la API.
- No incluir datos, modelos, `.env`, credenciales ni archivos generados (`outputs/`, `mlruns/`).

## 3. Pull Requests

1. Base: `develop` (o `master` solo desde `develop`/`release/*`/`hotfix/*`).
2. Completar la plantilla (`.github/pull_request_template.md`): qué cambia, por qué, cómo se probó, evidencias.
3. Antes de abrir: `make lint test` en verde.
4. **Al menos 1 aprobación de otro integrante** (CODEOWNERS asigna revisores) y check `ci-ok` en verde.
5. Resolver todas las conversaciones. Preferir *Squash and merge* hacia `develop` (historia limpia con
   título Conventional Commit) y *Create a merge commit* de `develop` -> `master` (trazabilidad de releases).
6. Borrar la rama al mergear.

Checklist del revisor: el código está en `src/` (no en notebooks), hay tests para la lógica nueva,
los parámetros están en `config/config.yaml`, no hay secretos, la documentación se actualizó.

## 4. Protección de ramas (configurar una vez; ver `docs/SETUP_GITHUB.md`)

Settings > Branches > Add rule (o Rulesets) para `master` y `develop`:
- Require a pull request before merging (1 approval; *Require review from Code Owners* en `master`; *Dismiss stale approvals*).
- Require status checks to pass: **`ci-ok`**; *Require branches to be up to date*.
- Require conversation resolution.
- Block force pushes y deletions. No permitir *bypass* (incluir administradores).

## 5. Cada integrante con commits y PRs propios

La nota es grupal pero el historial se revisa individualmente. Cada integrante debe:
- Configurar su identidad: `git config user.name "Nombre Apellido"` y `git config user.email <correo de su cuenta GitHub>`.
- Trabajar en sus propias ramas `feature/*`, abrir **sus** PRs y revisar PRs de otros.
- Tener commits en al menos dos áreas distintas (p.ej. código + documentación).

Reparto sugerido de ramas/PRs por rol en `docs/SETUP_GITHUB.md` §5.

## 6. Entorno de desarrollo

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -e ".[dev]"
make lint test          # ruff + shellcheck, pytest con cobertura
make format             # ruff format + autofix
```

Estilo: ruff (línea 100), type hints, docstrings breves en español, logs JSON vía
`attrition.logging_utils`. Nada de rutas, semillas o umbrales *hardcodeados*: todo en el config.
