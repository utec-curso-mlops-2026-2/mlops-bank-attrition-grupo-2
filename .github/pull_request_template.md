## Qué cambia
<!-- Resumen corto del cambio (código, datos, modelo, infraestructura). -->

## Por qué
<!-- Motivación / issue relacionado (Closes #...). -->

## Evidencia: métricas antes/después
<!-- Obligatorio si el cambio afecta features, preprocesamiento, modelo o umbrales. -->
| Métrica | Champion actual | Este PR | Δ |
|---|---|---|---|
| AUC (test) | | | |
| KS | | | |
| Gap train-test | | | |
| Lift top 10% | | | |
| PSI máx. (OOT) | | | |

- Run de MLflow / artefacto de CI: <!-- link -->
- Capturas / logs relevantes: <!-- opcional -->

## Checklist
- [ ] `make lint` y `make test` pasan localmente (ruff + pytest).
- [ ] CI en verde (`CI / ci-ok`).
- [ ] Título Conventional Commit `<tipo>(<scope>): <descripción>` (con squash es el commit en `master`).
- [ ] Si lo abrió `attrition-bot[bot]`: revisado y aprobado por el responsable técnico.
- [ ] Tests nuevos/actualizados para la lógica modificada.
- [ ] Config en `config/config.yaml` (sin valores hardcodeados).
- [ ] Sin secretos, credenciales ni datos sensibles en el diff.
- [ ] Si cambia infraestructura: `make cfn-lint` OK y `docs/infra/DEPLOY.md` actualizado.
- [ ] Si cambia el contrato de la API: `examples/request.json` y documentación actualizados.
