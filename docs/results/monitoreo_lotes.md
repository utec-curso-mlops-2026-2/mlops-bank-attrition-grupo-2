# Monitoreo de lotes (guia de drift)

**Corrida en AWS (ECS) con la v2.** Tarea ECS `6535506c56764138a318391f0ac4cc54` (task definition `utec-bank-attrition-prod-batch-scoring:19`, `MODEL_VERSION=2`, comando `monitor-lotes --eval-date 2025-04-01`), 2026-12-08 01:49–01:50 (Lima), exit 0. JSON fuente: `s3://<data bucket>/monitoring/lotes/monitoreo_lotes.json`, copiado en [`docs/evidencias/artifacts/monitoreo_lotes_aws_v2.json`](../evidencias/artifacts/monitoreo_lotes_aws_v2.json).

- Modelo: `bank-attrition` v2 (`models:/bank-attrition/2`, run `4d333c0787764cb39ff32177ce3f4a5c`), FIJO para todos los cortes.
- Referencia de la guia: 202409, 202410, 202411 (% provincia 39.5 %, canal 2 media 1.91). Control: 202412.
- Referencia del batch productivo: perfil de entrenamiento 202408 (drift_reference.json).
- Etiquetas: FECHA_DISPONIBLE <= 2025-04-01.
- Generado: 2026-12-08T06:50:12.651212+00:00

## 1. Al puntuar (sin etiquetas)

| Periodo | Rol | % provincia | Δ pp vs ref | Canal 2 media | PSI canal 2 | KS canal 2 (p) | Estado PSI vs sep-nov (max) | Top PSI vs sep-nov | Estado PSI vs train 202408 (max) | Prob. media | % alto |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| 202409 | referencia | 38.7 % | -0.8 | 1.93 | 0.001 | 0.009 (1.0e+00) | estable (0.006) | - | estable (0.022) | 0.147 | 12.0 % |
| 202410 | referencia | 39.7 % | +0.1 | 2.04 | 0.001 | 0.015 (9.9e-01) | estable (0.007) | - | estable (0.030) | 0.134 | 10.5 % |
| 202411 | referencia | 40.2 % | +0.7 | 1.77 | 0.001 | 0.014 (1.0e+00) | estable (0.008) | - | estable (0.023) | 0.152 | 11.8 % |
| 202412 | control | 39.7 % | +0.1 | 1.78 | 0.001 | 0.013 (1.0e+00) | estable (0.021) | - | estable (0.017) | 0.147 | 11.7 % |
| 202501 | cambio en entradas | 69.0 % | +29.4 | 3.64 | 0.210 | 0.231 (1.3e-42) | critico (0.355) | FLAG_LIMA_PROVINCIA (0.36), NRO_ACCES_CANAL2_MENOS0 (0.21), NRO_ACCES_CANAL2_MENOS1 (0.16) | critico (0.408) | 0.156 | 12.4 % |
| 202502 | cambio en entradas | 64.9 % | +25.4 | 4.15 | 0.260 | 0.258 (4.9e-53) | critico (0.264) | FLAG_LIMA_PROVINCIA (0.26), NRO_ACCES_CANAL2_MENOS0 (0.26), NRO_ACCES_CANAL2_n_active (0.24) | critico (0.319) | 0.147 | 11.5 % |

## 2. Cuando llegan las etiquetas

| Periodo | FECHA_DISPONIBLE | Estado | Tasa observada | Prob. media | AUC | KS | Captura top 20 % |
|---|---|---|---:|---:|---:|---:|---:|
| 202409 | 2024-11-01 | evaluado | 0.149 | 0.147 | 0.706 | 0.335 | 0.402 |
| 202410 | 2024-12-01 | evaluado | 0.125 | 0.134 | 0.724 | 0.330 | 0.440 |
| 202411 | 2025-01-01 | evaluado | 0.158 | 0.152 | 0.743 | 0.384 | 0.447 |
| 202412 | 2025-02-01 | evaluado | 0.151 | 0.147 | 0.737 | 0.380 | 0.464 |
| 202501 | 2025-03-01 | evaluado | 0.164 | 0.156 | 0.750 | 0.362 | 0.447 |
| 202502 | 2025-04-01 | evaluado | 0.151 | 0.147 | 0.737 | 0.384 | 0.425 |

### Tasa de fuga por rango de antiguedad (vs control)

- **202409** — 0: 23.0 % (-0.4 pp), 1-2: 14.3 % (+7.9 pp), 3-5: 5.7 % (-3.3 pp), 6-10: 5.1 % (+0.3 pp), sin dato: 21.2 % (+17.4 pp)
- **202410** — 0: 18.2 % (-5.2 pp), 1-2: 9.6 % (+3.3 pp), 3-5: 7.4 % (-1.6 pp), 6-10: 6.3 % (+1.5 pp), sin dato: 16.1 % (+12.3 pp)
- **202411** — 0: 23.2 % (-0.2 pp), 1-2: 13.1 % (+6.8 pp), 3-5: 7.5 % (-1.5 pp), 6-10: 7.0 % (+2.3 pp), sin dato: 21.2 % (+17.4 pp)
- **202412** — 0: 23.4 %, 1-2: 6.4 %, 3-5: 8.9 %, 6-10: 4.7 %, sin dato: 3.8 %
- **202501** — 0: 23.1 % (-0.3 pp), 1-2: 7.3 % (+0.9 pp), 3-5: 12.0 % (+3.1 pp), 6-10: 5.3 % (+0.6 pp), sin dato: 28.6 % (+24.7 pp)
- **202502** — 0: 23.1 % (-0.3 pp), 1-2: 9.8 % (+3.5 pp), 3-5: 6.5 % (-2.4 pp), 6-10: 8.7 % (+3.9 pp), 11+: 100.0 %, sin dato: 4.5 % (+0.7 pp)

## 3. Alertas: detectables al puntuar vs que requieren etiquetas

| Periodo | Al puntuar (PSI / KS / % provincia) | Requieren etiquetas |
|---|---|---|
| 202409 | ninguna | captura top20 0.402 < 0.5 |
| 202410 | ninguna | captura top20 0.440 < 0.5 |
| 202411 | ninguna | captura top20 0.447 < 0.5 |
| 202412 | ninguna | captura top20 0.464 < 0.5 |
| 202501 | PSI vs sep-nov: critico (1 criticas, 9 en alerta)<br>KS canal 2 p=1.3e-42 < 0.01<br>% provincia +29.4 pp | captura top20 0.447 < 0.5 |
| 202502 | PSI vs sep-nov: critico (2 criticas, 10 en alerta)<br>KS canal 2 p=4.9e-53 < 0.01<br>% provincia +25.4 pp | captura top20 0.425 < 0.5 |

Notas: los periodos de referencia se comparan contra un perfil que los incluye (PSI ~0 por construccion). El drift vs train 202408 es el que corre el batch productivo y publica en CloudWatch; el de septiembre-noviembre es el que pide la guia.

## 4. Lectura (decisión con evidencia)

- **Detectado al puntuar, sin etiquetas.** Enero y febrero disparan las tres alarmas de entrada: PSI crítico vs septiembre–noviembre (`FLAG_LIMA_PROVINCIA` 0.36 / 0.26, canal 2 0.21 / 0.26), KS del canal 2 con p = 1.3e-42 / 4.9e-53 y % provincia +29.4 / +25.4 pp. Diciembre (control) queda estable (PSI máx 0.021).
- **Las etiquetas confirman que el modelo no se degradó.** Tasa observada vs probabilidad media: dic 15.1 % vs 14.7 %, ene 16.4 % vs 15.6 %, feb 15.1 % vs 14.7 %; AUC 0.737 / 0.750 / 0.737 (ene–feb ≥ control). Las tasas por rango de antigüedad se mueven pocos pp vs diciembre (la banda "sin dato" tiene n < 30).
- **No se reentrena.** Hay drift de entradas sin degradación del modelo; el PSI del score se mantiene ~0.01 (estable) aun con las entradas en crítico.
- **% alto estable (10.5–12.4 % todos los meses):** una alarma de calidad basada solo en la proporción de riesgo alto (umbral 0.23) no habría saltado con el cambio de población; por eso se vigilan las entradas.
- **Captura top 20 % < 0.5 en todos los meses, incluido el control.** La regla automática marca `reentrenar` por esa métrica, pero también ocurre en diciembre: se atribuye al desfase de horizonte (el modelo se entrenó con fuga en los 6 meses siguientes; las etiquetas de la guía son del mes siguiente). Por eso la comparación válida es contra diciembre, no contra el test.
