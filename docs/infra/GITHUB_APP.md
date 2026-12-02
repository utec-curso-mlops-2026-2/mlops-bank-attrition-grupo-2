# GitHub App `attrition-bot[bot]`

Agente de IA del proyecto que abre Pull Requests de forma automatizada. **No es integrante del
equipo**: no aprueba ni mergea; todo PR del bot lo revisa, aprueba y mergea (squash) el
responsable técnico humano.

Una sola GitHub App con tres "personalidades" (convención de ramas, scopes y etiquetas):

| Personalidad | Área | Rama | Título del PR (ejemplo) | Etiqueta automática |
|---|---|---|---|---|
| `data` | Data Engineering | `bot/data/<desc>` | `feat(data): valida esquema de raw/202409` | `agent:data` |
| `ml` | ML Engineering | `bot/ml/<desc>` | `perf(ml): reduce features con importancia nula` | `agent:ml` |
| `mlops` | MLOps | `bot/mlops/<desc>` | `fix(mlops): ajusta umbral de alarma PSI` | `agent:mlops` |

Por qué una GitHub App y no `GITHUB_TOKEN`: los eventos creados con el `GITHUB_TOKEN` de Actions
**no disparan otros workflows** (un PR abierto así no ejecuta CI). Un token de instalación de una
GitHub App sí los dispara, tiene permisos mínimos, expira en 1 hora y la autoría queda como
`attrition-bot[bot]`.

## 1. Crear la App (navegador, una sola vez)

1. GitHub > foto de perfil > **Settings** > **Developer settings** > **GitHub Apps** > **New GitHub App**
   (o, si la organización lo permite: Organization settings > Developer settings > GitHub Apps).
2. Datos:
   - **GitHub App name:** `attrition-bot` (el usuario resultante será `attrition-bot[bot]`; si el
     nombre está tomado usar p.ej. `attrition-bot-grupo2` y ajustar esta guía).
   - **Homepage URL:** `https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-grupo-2`
   - **Webhook:** desmarcar **Active** (no se necesita webhook).
3. **Repository permissions** (todo lo demás en *No access*):
   - **Contents:** Read and write (push de ramas `bot/*`).
   - **Pull requests:** Read and write (abrir/actualizar PRs).
   - *Metadata:* Read-only (obligatorio, se marca solo).
4. **Where can this GitHub App be installed?** *Only on this account*.
5. **Create GitHub App**. Anotar el **App ID** que aparece en la página de la App.
6. En la misma página: **Private keys** > **Generate a private key**. Se descarga un `.pem`
   (guardarlo fuera del repo; nunca versionarlo).

## 2. Instalar la App en el repositorio

1. Página de la App > **Install App** > elegir la cuenta/organización
   `utec-curso-mlops-2026-2`.
2. **Only select repositories** > `mlops-bank-attrition-grupo-2` > **Install**.
   (Si la organización exige aprobación, un owner debe aprobar la instalación.)

## 3. Guardar los secrets en el repositorio

Repo > **Settings** > **Secrets and variables** > **Actions** > **New repository secret**:

| Secret | Valor |
|---|---|
| `APP_ID` | App ID del paso 1.5 |
| `APP_PRIVATE_KEY` | contenido completo del `.pem` (incluye `-----BEGIN ... KEY-----`) |

Con CLI: `gh secret set APP_ID --body <id>` y `gh secret set APP_PRIVATE_KEY < attrition-bot.pem`.

Con estos secrets, `release-please.yml` usa automáticamente el token de la App, de modo que el PR
de release (`chore: release x.y.z`) también ejecuta CI.

## 4. Abrir PRs como el bot

### 4.1 Desde GitHub Actions (recomendado)

```yaml
permissions:
  contents: read

jobs:
  bot-pr:
    runs-on: ubuntu-latest
    steps:
      - id: app-token
        uses: actions/create-github-app-token@v1.11.0
        with:
          app-id: ${{ secrets.APP_ID }}
          private-key: ${{ secrets.APP_PRIVATE_KEY }}

      - uses: actions/checkout@v5
        with:
          token: ${{ steps.app-token.outputs.token }}

      - name: Cambios del agente + PR
        env:
          BOT_TOKEN: ${{ steps.app-token.outputs.token }}
        run: |
          git config user.name  "attrition-bot[bot]"
          git config user.email "<BOT_USER_ID>+attrition-bot[bot]@users.noreply.github.com"
          git switch -c bot/ml/umbral-segmentos
          # ... cambios generados por el agente ...
          git commit -am "feat(ml): ajusta umbrales de segmento de riesgo"
          ./scripts/bot_pr.sh ml bot/ml/umbral-segmentos "feat(ml): ajusta umbrales de segmento de riesgo"
```

`<BOT_USER_ID>` se obtiene con `gh api /users/attrition-bot%5Bbot%5D --jq .id`.

### 4.2 Desde una terminal local

Generar un token de instalación (válido 1 h) con la clave privada, por ejemplo con
[`gh-token`](https://github.com/Link-/gh-token) o un script JWT, y luego:

```bash
export BOT_TOKEN=<token de instalacion>
./scripts/bot_pr.sh data bot/data/valida-esquema "feat(data): valida esquema de raw/202409"
```

`scripts/bot_pr.sh` valida que la personalidad sea `data|ml|mlops`, que la rama empiece con
`bot/<personalidad>/` y que el título sea un Conventional Commit con ese scope; hace push de la rama
y abre el PR hacia `master` con un checklist de revisión humana.

## 5. Qué pasa después

1. `PR Title` valida el título (Conventional Commits) y `PR Label` agrega `agent:<personalidad>`.
2. `CI` corre sobre el PR (porque lo abrió la App, no `GITHUB_TOKEN`).
3. El responsable técnico revisa, aprueba y hace **Squash and merge**. El bot nunca mergea.
4. `release-please` acumula el commit en el PR de release; al mergearlo se publica el tag SemVer.

## 6. Seguridad

- Permisos mínimos (contents + pull requests). Sin acceso a secrets, environments ni AWS.
- La rama `master` exige PR + 1 aprobación + `CI / ci-ok`: la App no puede saltarse la revisión
  (no agregarla a la lista de bypass del ruleset).
- Rotar la clave: Generate a private key nueva, actualizar `APP_PRIVATE_KEY`, borrar la anterior.
- Revocar: desinstalar la App del repositorio (Settings > GitHub Apps > Configure > Uninstall).
