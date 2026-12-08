"""Simulacion reproducible de data drift y concept drift (bonus B3).

El OOT real tiene la misma distribucion que train (PSI ~ 0), asi que para demostrar el
semaforo, las alertas de CloudWatch y el criterio de reentrenamiento se perturban los datos
CRUDOS (antes del feature engineering) con escenarios de negocio plausibles:

Data drift (sobre OOT, sin etiquetas -> PSI de variables y del score):
  - income_shift:      parte de los clientes baja de rango de ingreso (recesion).
  - digital_decline:   cae el uso de canales digitales en los ultimos 3 meses.
  - complaints_spike:  ola de reclamos "NO PROCEDE" en el mes de referencia.
  - payroll_loss:      clientes pierden la nomina (competidor capta planillas).
  - new_customers:     ingreso masivo de clientes nuevos y jovenes (campana de captacion).
  - combined:          income_shift + digital_decline + complaints_spike.

Concept drift (sobre train, con etiquetas -> caida de AUC/KS/captura con X sin cambios):
  - concept_shift:     aparece un nuevo driver de fuga no observado por el modelo: una fraccion
                       de clientes de BAJO score (deciles 6-10) fuga (p.ej. oferta agresiva de
                       un competidor). P(X) no cambia, P(y|X) si: el PSI no lo detecta y solo
                       el monitoreo de performance con etiquetas reales lo evidencia.

Todo es determinista dada la semilla (`--seed`).
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from attrition import io
from attrition.config import Settings
from attrition.features import get_target, model_features, series_columns
from attrition.logging_utils import get_logger
from attrition.metrics import evaluate
from attrition.monitoring import drift_report, publish_cloudwatch, render_html

log = get_logger(__name__)

DATA_SCENARIOS = (
    "income_shift",
    "digital_decline",
    "complaints_spike",
    "payroll_loss",
    "new_customers",
    "combined",
)
CONCEPT_SCENARIOS = ("concept_shift",)
SCENARIOS = (*DATA_SCENARIOS, *CONCEPT_SCENARIOS)


def _pick(n: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Mascara booleana con ~`fraction` de filas seleccionadas."""
    return rng.random(n) < float(np.clip(fraction, 0.0, 1.0))


def _downgrade_rank(value: Any, steps: int) -> Any:
    """`Rang_ingreso_05` -> `Rang_ingreso_03` (steps=2). Nulos/no ordinales sin cambios."""
    if not isinstance(value, str) or "_" not in value:
        return value
    head, _, tail = value.rpartition("_")
    if not tail.isdigit():
        return value
    return f"{head}_{max(1, int(tail) - steps):0{len(tail)}d}"


def perturb_raw(
    clientes: pd.DataFrame,
    requerimientos: pd.DataFrame,
    scenario: str,
    intensity: float,
    cfg: Settings,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aplica un escenario de DATA drift a las tablas crudas. No modifica las entradas."""
    if scenario not in DATA_SCENARIOS:
        raise ValueError(f"escenario de data drift desconocido: {scenario}")
    if scenario == "combined":
        cli, req = clientes, requerimientos
        for i, sub in enumerate(("income_shift", "digital_decline", "complaints_spike")):
            cli, req = perturb_raw(cli, req, sub, intensity, cfg, seed + i)
        return cli, req

    rng = np.random.default_rng(seed)
    cli = clientes.copy()
    req = requerimientos.copy()
    n = len(cli)
    w = cfg.features.window_months
    id_col, period_col = cfg.data.id_col, cfg.data.period_col

    if scenario == "income_shift":
        mask = _pick(n, intensity, rng)
        cli.loc[mask, "RANG_INGRESO"] = cli.loc[mask, "RANG_INGRESO"].map(
            lambda v: _downgrade_rank(v, 2)
        )
        sdo = "RANG_SDO_PASIVO_MENOS0"
        if sdo in cli:
            cli.loc[mask, sdo] = cli.loc[mask, sdo].map(lambda v: _downgrade_rank(v, 1))
    elif scenario == "digital_decline":
        mask = _pick(n, max(intensity, 0.0) * 1.5, rng)
        factor = float(np.clip(1.0 - intensity, 0.0, 1.0))
        for prefix in ("NRO_ACCES_CANAL1", "NRO_ACCES_CANAL2", "NRO_ACCES_CANAL3"):
            for col in series_columns(prefix, w)[:3]:  # MENOS0..MENOS2
                if col in cli:
                    cli.loc[mask, col] = np.floor(cli.loc[mask, col].astype(float) * factor)
    elif scenario == "complaints_spike":
        mask = _pick(n, intensity, rng)
        ids = cli.loc[mask, id_col].to_numpy()
        ref = cli.loc[mask, period_col].astype("int64").to_numpy()
        n_new = rng.integers(1, 4, size=len(ids))
        new = pd.DataFrame(
            {
                "ID_CORRELATIVO": np.repeat(ids, n_new),
                "TIPO_REQUERIMIENTO2": "Reclamo",
                "DICTAMEN": "NO PROCEDE",
                "CODMES": np.repeat(ref, n_new),
                "PRODUCTO_SERVICIO_2": rng.choice(
                    ["Producto 20", "Producto 07", "Producto 18"], size=int(n_new.sum())
                ),
                "SUBMOTIVO_2": "Submotivo simulado",
            }
        )
        req = pd.concat([req, new[req.columns]], ignore_index=True) if len(req) else new
    elif scenario == "payroll_loss":
        mask = _pick(n, intensity, rng) & (cli["FLG_NOMINA"] == 1).to_numpy()
        cli.loc[mask, "FLG_NOMINA"] = 0
    elif scenario == "new_customers":
        mask = _pick(n, intensity, rng)
        cli.loc[mask, "ANTIGUEDAD"] = rng.integers(0, 2, size=int(mask.sum())).astype(float)
        cli.loc[mask, "EDAD"] = rng.integers(18, 28, size=int(mask.sum())).astype(float)
    return cli, req


def perturb_labels_concept(
    y: pd.Series, scores: np.ndarray, intensity: float, seed: int = 42
) -> pd.Series:
    """CONCEPT drift: una fraccion `intensity` de los clientes de bajo score (mitad inferior)
    pasa a fugar. P(X) intacta; cambia P(y|X)."""
    rng = np.random.default_rng(seed)
    y_new = y.copy()
    low = np.asarray(scores) <= np.quantile(scores, 0.5)
    flip = low & _pick(len(y), intensity * 0.5, rng)
    y_new.iloc[np.flatnonzero(flip)] = 1
    return y_new


def performance_decision(
    baseline: dict[str, float], current: dict[str, float], cfg: Settings
) -> dict[str, Any]:
    """Aplica los criterios de `monitoring.performance` (plan de model/concept drift)."""
    pcfg = cfg.monitoring.performance
    auc_drop = baseline["auc"] - current["auc"]
    ks_drop = baseline["ks"] - current["ks"]
    reasons = []
    if auc_drop > pcfg.max_auc_drop:
        reasons.append(f"caida AUC {auc_drop:.4f} > {pcfg.max_auc_drop}")
    if ks_drop > pcfg.max_ks_drop:
        reasons.append(f"caida KS {ks_drop:.4f} > {pcfg.max_ks_drop}")
    cap = current.get("capture_top20")
    if cap is not None and cap < pcfg.min_capture_top20:
        reasons.append(f"captura top20 {cap:.4f} < {pcfg.min_capture_top20}")
    if current["auc"] < cfg.registry.gate.auc_min:
        reasons.append(f"AUC {current['auc']:.4f} < gate.auc_min {cfg.registry.gate.auc_min}")
    return {
        "auc_drop": round(auc_drop, 6),
        "ks_drop": round(ks_drop, 6),
        "reentrenar": bool(reasons),
        "motivos": reasons,
    }


def _metrics(y: np.ndarray, p: np.ndarray, cfg: Settings) -> dict[str, float]:
    ev = cfg.evaluation
    m = evaluate(y, p, ev.contact_pct, sorted({*ev.lift_percentiles, 10, 20}))
    return {k: round(float(m[k]), 6) for k in ("auc", "ks", "capture_top10", "capture_top20")}


def simulate_data_drift(
    cfg: Settings,
    period: str,
    scenario: str,
    intensity: float,
    seed: int,
    model: Any,
    model_meta: dict[str, Any],
    reference: dict[str, Any],
    raw: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    cli, req = perturb_raw(raw.clientes, raw.requerimientos, scenario, intensity, cfg, seed)
    X = model_features(cli, req, cfg.features, cfg.data, model)
    prob = model.predict_proba(X)[:, 1]
    base_prob = model.predict_proba(
        model_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data, model)
    )[:, 1]
    table, summary = drift_report(reference, X, prob, cfg.monitoring)
    summary["score_mean_base"] = round(float(np.mean(base_prob)), 6)
    summary["score_mean_sim"] = round(float(np.mean(prob)), 6)
    summary["pct_alto_base"] = round(float(np.mean(base_prob >= cfg.scoring.segments.alto)), 6)
    summary["pct_alto_sim"] = round(float(np.mean(prob >= cfg.scoring.segments.alto)), 6)
    return table, summary


def simulate_concept_drift(
    cfg: Settings, intensity: float, seed: int, model: Any
) -> tuple[pd.DataFrame, dict[str, Any]]:
    from attrition.data import load_raw

    raw = load_raw(cfg, "train", cfg.data.train_period)
    X = model_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data, model)
    y = get_target(raw.clientes, cfg.data).loc[X.index]
    prob = model.predict_proba(X)[:, 1]
    y_sim = perturb_labels_concept(y, prob, intensity, seed)
    base = _metrics(y.to_numpy(), prob, cfg)
    sim = _metrics(y_sim.to_numpy(), prob, cfg)
    decision = performance_decision(base, sim, cfg)
    rows = [{"metrica": k, "base": base[k], "simulado": sim[k]} for k in base]
    table = pd.DataFrame(rows)
    table["delta"] = table["simulado"] - table["base"]
    summary = {
        "tasa_fuga_base": round(float(y.mean()), 6),
        "tasa_fuga_sim": round(float(y_sim.mean()), 6),
        "metricas_base": base,
        "metricas_sim": sim,
        **decision,
        # PSI de X es 0 por construccion: el concept drift no se ve en las features.
        "max_psi": 0.0,
        "estado_global": "critico" if decision["reentrenar"] else "estable",
    }
    return table, summary


def run_simulation(
    cfg: Settings,
    period: str,
    scenario: str,
    intensity: float = 0.5,
    seed: int = 42,
    publish: bool = False,
    log_mlflow: bool = True,
    model: Any = None,
    model_meta: dict[str, Any] | None = None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ejecuta un escenario y escribe el reporte en
    `<monitoring_prefix>/simulations/<period>/<scenario>/` (local o S3)."""
    from attrition.batch import load_drift_reference, output_base
    from attrition.data import load_raw
    from attrition.registry import load_model_by_alias
    from attrition.tracking import base_tags, setup_mlflow

    if scenario not in SCENARIOS:
        raise ValueError(f"escenario desconocido: {scenario}. Opciones: {', '.join(SCENARIOS)}")
    t0 = time.perf_counter()
    setup_mlflow(cfg)
    if model is None:
        model, model_meta = load_model_by_alias(cfg)
    model_meta = model_meta or {}

    if scenario in CONCEPT_SCENARIOS:
        table, summary = simulate_concept_drift(cfg, intensity, seed, model)
    else:
        if reference is None:
            if not model_meta.get("run_id"):
                raise LookupError("run_id del modelo desconocido: no se ubica la referencia")
            reference = load_drift_reference(model_meta["run_id"])
        raw = load_raw(cfg, "oot", period)
        table, summary = simulate_data_drift(
            cfg, period, scenario, intensity, seed, model, model_meta, reference, raw
        )
    summary.update(
        {
            "simulacion": True,
            "scenario": scenario,
            "intensity": intensity,
            "seed": seed,
            "period": period,
            "model_version": model_meta.get("model_version"),
            "generated_at": datetime.now(UTC).isoformat(),
        }
    )
    base = io.join_uri(
        output_base(cfg, cfg.scoring.monitoring_prefix), "simulations", str(period), scenario
    )
    region = cfg.aws.region
    outputs = [
        io.write_json(summary, io.join_uri(base, f"simulation_summary_{scenario}.json"), region),
        io.write_dataframe(table, io.join_uri(base, f"simulation_{scenario}.csv"), region),
    ]
    if scenario not in CONCEPT_SCENARIOS:
        title = f"SIMULACION de drift '{scenario}' (intensidad {intensity}) - periodo {period}"
        html = render_html(table, summary, title)
        outputs.append(
            io.write_text(html, io.join_uri(base, f"drift_report_{scenario}.html"), region)
        )
    summary["outputs"] = outputs

    if log_mlflow:
        import mlflow

        with mlflow.start_run(run_name=f"drift-sim-{scenario}-{period}"):
            mlflow.set_tags(
                {
                    **base_tags(cfg, data_period=period),
                    "pipeline_step": "drift_simulation",
                    "simulation": "true",
                    "scenario": scenario,
                    "estado_global": summary["estado_global"],
                    "model_version": str(model_meta.get("model_version")),
                }
            )
            mlflow.log_params({"scenario": scenario, "intensity": intensity, "seed": seed})
            metrics = {
                k: float(v)
                for k, v in summary.items()
                if k in ("max_psi", "score_psi", "n_critico", "n_alerta", "auc_drop", "ks_drop")
                and v is not None
            }
            mlflow.log_metrics(metrics)
            for out in outputs:
                if not io.is_s3(out):
                    mlflow.log_artifact(out, artifact_path="simulation")
    summary["cloudwatch_published"] = False
    if publish and scenario not in CONCEPT_SCENARIOS:
        # Dimension Period distinta para no mezclar con el batch real (la alarma agrega todo).
        summary["cloudwatch_published"] = publish_cloudwatch(
            summary, cfg.monitoring, f"{period}-sim-{scenario}", cfg.registry.model_name, region
        )
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    log.info(
        "simulacion de drift",
        extra={k: summary.get(k) for k in ("scenario", "estado_global", "max_psi", "score_psi")},
    )
    return summary


def compact(summary: dict[str, Any]) -> dict[str, Any]:
    """Vista resumida para la tabla comparativa de `--scenario all`."""
    keys = (
        "scenario",
        "estado_global",
        "max_psi",
        "score_psi",
        "n_alerta",
        "n_critico",
        "score_mean_base",
        "score_mean_sim",
        "auc_drop",
        "reentrenar",
    )
    out = {k: summary.get(k) for k in keys if k in summary}
    top = summary.get("top_variables") or []
    if top:
        out["top_variable"] = f"{top[0]['variable']} ({top[0]['psi']:.3f})"
    return out
