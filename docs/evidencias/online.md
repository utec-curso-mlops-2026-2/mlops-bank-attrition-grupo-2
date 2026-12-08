# Evidencias de inferencia online (R8) - 2026-12-02

Stack `utec-bank-attrition-online`: API Gateway HTTP API + Lambda (imagen de contenedor) con
alias `live`, desplegado por `cd.yml` con CodeDeploy `Canary10Percent5Minutes`.

- Endpoint: `https://zc3dk9q0s6.execute-api.us-east-1.amazonaws.com`
- Modelo: `models:/bank-attrition@champion` (versión 1, HistGradientBoosting). **Nota:** desde el
  08/12/2026 la API sirve `models:/bank-attrition/2` (promoción por canary, ver
  [`README.md`](README.md#canary-real-v1---v2-08122026)); esta página documenta la invocación del 02/12.
- Smoke test del CD (run 46884448996, release 1.0.1): `/health`, `/model-info` y `/predict` en
  verde (47 s).

## Invocación

```bash
API_URL=https://zc3dk9q0s6.execute-api.us-east-1.amazonaws.com
curl -s -X POST "$API_URL/predict" -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-0001' --data-binary @examples/request.json | jq .
```

Respuesta real (cliente 31419):

```json
{
  "id_cliente": 31419,
  "probabilidad_fuga": 0.547646,
  "segmento_riesgo": "alto",
  "regla_oferta": "atencion_preferente",
  "version_modelo": "1",
  "model_alias": "champion"
}
```

(La respuesta incluye además `oferta_retencion_sugerida` y `request_id`; ver `examples/response.json`.)

**Consistencia batch/online:** en `scores/202408/scores_202408.csv` (corrida programada) el
cliente 31419 tiene `probabilidad_fuga = 0.547646`, decil 1, segmento alto, versión 1: el mismo
valor que devuelve la API, porque ambos usan `build_features` y el mismo modelo del Registry.

## Latencia y alertas

| Situación | Latencia observada |
|---|---|
| Lambda caliente | ~0.5 s |
| Cold start (carga del modelo desde el Registry) | ~19 s |
| Durante el deploy/canary (12:35Z y 12:40Z) | 28.8 s y 14.6 s |

Los cold starts del despliegue superaron el umbral de 3 000 ms de la alarma
`utec-bank-attrition-prod-api-latency-p95`, que pasó a ALARM y **envió el correo por SNS**: la
cadena métrica -> alarma -> SNS -> email funciona en real. Mitigación para la demo: invocar
`/health` 2-3 veces antes o activar `ProvisionedConcurrency`.
