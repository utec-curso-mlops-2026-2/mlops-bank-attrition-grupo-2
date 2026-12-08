"""Evaluacion del modelo cuando llegan las etiquetas reales (model / concept drift).

Une los scores batch de un periodo con `labels/<p>/etiquetas.csv` por ID + CODMES, usando solo
las etiquetas con FECHA_DISPONIBLE <= fecha de evaluacion (las que el banco ya conoceria ese
dia). Por corte calcula tasa observada vs probabilidad media predicha, AUC, KS, captura top 20 %
y la tasa de fuga por rango de antiguedad; opcionalmente compara contra un periodo de control
(p.ej. diciembre) con `simulation.performance_decision`.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from attrition import io
from attrition.config import Settings
from attrition.logging_utils import get_logger
from attrition.metrics import capture_and_lift, evaluate

log = get_logger(__name__)

MIN_BAND_N = 30  # rangos con menos clientes no disparan alerta (ruido muestral)
SIN_DATO = "sin dato"


def labels_uri(cfg: Settings, period: str) -> str:
    """`<local_root|s3://bucket>/<labels_prefix>/<period>/<labels_file>`."""
    if cfg.data.source == "s3":
        base = f"s3://{cfg.data.bucket}/{cfg.data.labels_prefix}"
    else:
        base = io.join_uri(cfg.data.local_root, cfg.data.labels_prefix)
    return io.join_uri(base, str(period), cfg.data.labels_file)


def scores_uri(cfg: Settings, period: str) -> str:
    from attrition.batch import output_base

    base = output_base(cfg, cfg.scoring.scores_prefix)
    return io.join_uri(base, str(period), f"scores_{period}.csv")


def filter_available(labels: pd.DataFrame, eval_date: date) -> pd.DataFrame:
    """Etiquetas con FECHA_DISPONIBLE <= eval_date."""
    fecha = pd.to_datetime(labels["FECHA_DISPONIBLE"]).dt.date
    return labels[fecha <= eval_date]


def tenure_band(values: pd.Series, edges: list[float]) -> pd.Series:
    """Rango de antiguedad: [0,1) -> '0', [1,3) -> '1-2', ..., ultimo -> '11+', nulos 'sin dato'.

    Las etiquetas asumen antiguedad entera (anios), como en los datos del banco.
    """
    v = pd.to_numeric(values, errors="coerce")
    e = sorted(edges)
    names = []
    lo = 0.0
    for hi in e:
        names.append(f"{lo:g}" if hi - lo <= 1 else f"{lo:g}-{hi - 1:g}")
        lo = hi
    names.append(f"{lo:g}+")
    idx = np.searchsorted(np.asarray(e, dtype="float64"), v.fillna(-1).to_numpy(), side="right")
    out = pd.Series(np.asarray(names, dtype=object)[idx], index=values.index, dtype=object)
    return out.where(v.notna(), SIN_DATO)


def band_order(edges: list[float]) -> list[str]:
    return [*tenure_band(pd.Series([0.0, *sorted(edges)]), edges).tolist(), SIN_DATO]


def join_scores_labels(
    scores: pd.DataFrame,
    labels: pd.DataFrame,
    cfg: Settings,
    period: str,
    clientes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Scores (id_cliente, probabilidad_fuga, segmento_riesgo) + etiqueta por ID y CODMES."""
    dcfg = cfg.data
    s = scores.rename(columns={"id_cliente": dcfg.id_col}).copy()
    s[dcfg.period_col] = int(period)
    lab = labels[[dcfg.id_col, dcfg.period_col, dcfg.target_col]].copy()
    lab[dcfg.period_col] = lab[dcfg.period_col].astype("int64")
    df = s.merge(lab, on=[dcfg.id_col, dcfg.period_col], how="inner", validate="one_to_one")
    tcol = cfg.monitoring.performance.tenure_col
    if clientes is not None and tcol in clientes.columns:
        ten = clientes[[dcfg.id_col, tcol]].drop_duplicates(dcfg.id_col)
        df = df.merge(ten, on=dcfg.id_col, how="left")
    return df


def band_table(df: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """n, tasa observada y probabilidad media por rango de antiguedad."""
    pcfg = cfg.monitoring.performance
    if pcfg.tenure_col not in df.columns:
        return pd.DataFrame(columns=["rango", "n", "tasa_real", "prob_media"])
    tmp = df.assign(rango=tenure_band(df[pcfg.tenure_col], pcfg.tenure_bands))
    g = tmp.groupby("rango").agg(
        n=(cfg.data.target_col, "size"),
        tasa_real=(cfg.data.target_col, "mean"),
        prob_media=("probabilidad_fuga", "mean"),
    )
    order = [b for b in band_order(pcfg.tenure_bands) if b in g.index]
    return g.loc[order].reset_index()


def evaluate_period(
    scores: pd.DataFrame,
    labels: pd.DataFrame,
    cfg: Settings,
    period: str,
    eval_date: date,
    clientes: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Metricas del corte con las etiquetas disponibles a `eval_date` (funcion pura)."""
    dcfg, pcfg = cfg.data, cfg.monitoring.performance
    labels_p = labels[labels[dcfg.period_col].astype("int64") == int(period)]
    available = filter_available(labels_p, eval_date)
    fechas = sorted(pd.to_datetime(labels_p["FECHA_DISPONIBLE"]).dt.date.astype(str).unique())
    result: dict[str, Any] = {
        "period": str(period),
        "eval_date": eval_date.isoformat(),
        "fecha_disponible": fechas,
        "n_scored": len(scores),
        "n_labels_total": len(labels_p),
        "n_labels_disponibles": len(available),
        "prob_media": float(scores["probabilidad_fuga"].mean()) if len(scores) else None,
        "pct_alto": float((scores["segmento_riesgo"] == "alto").mean())
        if "segmento_riesgo" in scores
        else None,
        "model_version": str(scores["version_modelo"].iloc[0])
        if "version_modelo" in scores and len(scores)
        else None,
    }
    if available.empty:
        result["estado"] = "sin_etiquetas"
        result["motivo"] = (
            f"ninguna etiqueta con FECHA_DISPONIBLE <= {eval_date.isoformat()} "
            f"(disponibles desde {', '.join(fechas) or 'n/a'})"
        )
        return result

    df = join_scores_labels(scores, available, cfg, period, clientes)
    y = df[dcfg.target_col].to_numpy("int64")
    p = df["probabilidad_fuga"].to_numpy("float64")
    result.update(
        {
            "estado": "evaluado",
            "n": len(df),
            "cobertura": len(df) / max(len(scores), 1),
            "tasa_observada": float(y.mean()),
            "prob_media_etiquetados": float(p.mean()),
            "gap_calibracion": float(y.mean() - p.mean()),
        }
    )
    if 0 < y.sum() < len(y):
        ev = cfg.evaluation
        m = evaluate(y, p, ev.contact_pct, sorted({*ev.lift_percentiles, 20}))
        result.update({k: float(m[k]) for k in ("auc", "gini", "ks", "brier", "ece")})
        cap, lift = capture_and_lift(y, p, 20)
        result.update({"capture_top20": cap, "lift_top20": lift})
    else:
        result["auc"] = None
        log.warning("una sola clase en las etiquetas: sin AUC/KS", extra={"period": period})
    if "segmento_riesgo" in df:
        seg = df.groupby("segmento_riesgo")[dcfg.target_col].agg(["size", "mean"])
        result["tasa_por_segmento"] = {
            k: {"n": int(r["size"]), "tasa_real": float(r["mean"])} for k, r in seg.iterrows()
        }
    bands = band_table(df, cfg)
    result["tasa_por_antiguedad"] = bands.to_dict(orient="records")

    alerts = []
    if abs(result["gap_calibracion"]) > pcfg.max_calibration_gap:
        alerts.append(
            f"calibracion: tasa observada {result['tasa_observada']:.3f} vs prob. media "
            f"{result['prob_media_etiquetados']:.3f} (gap > {pcfg.max_calibration_gap})"
        )
    if result.get("auc") is not None and result["auc"] < cfg.registry.gate.auc_min:
        alerts.append(f"AUC {result['auc']:.3f} < gate.auc_min {cfg.registry.gate.auc_min}")
    if result.get("capture_top20") is not None and result["capture_top20"] < pcfg.min_capture_top20:
        alerts.append(f"captura top20 {result['capture_top20']:.3f} < {pcfg.min_capture_top20}")
    result["alertas"] = alerts
    return result


def compare_to_control(
    current: dict[str, Any], control: dict[str, Any], cfg: Settings
) -> dict[str, Any]:
    """Compara un corte vs el periodo de control: AUC/KS (performance_decision) y tasa por rango
    de antiguedad. Agrega las alertas a `current['alertas']`."""
    from attrition.simulation import performance_decision

    out: dict[str, Any] = {"control_period": control.get("period")}
    if current.get("estado") != "evaluado" or control.get("estado") != "evaluado":
        out["estado"] = "no_comparable"
        return out
    pcfg = cfg.monitoring.performance
    alerts: list[str] = []
    if current.get("auc") is not None and control.get("auc") is not None:
        out["auc_control"] = control["auc"]
        out["auc_diff"] = current["auc"] - control["auc"]
        decision = performance_decision(
            {"auc": control["auc"], "ks": control["ks"]},
            {k: current[k] for k in ("auc", "ks", "capture_top20")},
            cfg,
        )
        out["decision"] = decision
        # captura top20 / AUC absolutos ya se evaluan en evaluate_period: solo las caidas
        alerts.extend(f"vs control: {m}" for m in decision["motivos"] if m.startswith("caida"))
    ctrl = {r["rango"]: r for r in control.get("tasa_por_antiguedad", [])}
    bands = []
    for r in current.get("tasa_por_antiguedad", []):
        c = ctrl.get(r["rango"])
        if c is None:
            continue
        diff = r["tasa_real"] - c["tasa_real"]
        bands.append({"rango": r["rango"], "diff": diff, "n": r["n"], "n_control": c["n"]})
        if (
            min(r["n"], c["n"]) >= MIN_BAND_N
            and r["rango"] != SIN_DATO
            and abs(diff) > pcfg.max_tenure_rate_diff
        ):
            alerts.append(
                f"antiguedad {r['rango']}: tasa {r['tasa_real']:.3f} vs control "
                f"{c['tasa_real']:.3f} ({100 * diff:+.1f} pp)"
            )
    out["tasa_por_antiguedad_diff"] = bands
    out["alertas"] = alerts
    current.setdefault("alertas", []).extend(alerts)
    return out


def _f(value: Any, fmt: str = ".3f") -> str:
    return "n/a" if value is None else format(value, fmt)


def render_markdown(result: dict[str, Any]) -> str:
    """Resumen markdown de la evaluacion de un periodo."""
    lines = [
        f"# Evaluacion con etiquetas - periodo {result['period']}",
        "",
        f"Fecha de evaluacion: {result['eval_date']} | etiquetas disponibles: "
        f"{result['n_labels_disponibles']}/{result['n_labels_total']} "
        f"(FECHA_DISPONIBLE {', '.join(result['fecha_disponible']) or 'n/a'}) | "
        f"modelo v{result.get('model_version')}",
        "",
    ]
    if result.get("estado") != "evaluado":
        lines.append(f"**Sin evaluacion:** {result.get('motivo', result.get('estado'))}")
        return "\n".join(lines) + "\n"
    lines += [
        "| n | Tasa observada | Prob. media | Gap | AUC | KS | Captura top 20 % | % alto |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {result['n']} | {_f(result['tasa_observada'])} | "
        f"{_f(result['prob_media_etiquetados'])} | {_f(result['gap_calibracion'], '+.3f')} | "
        f"{_f(result.get('auc'))} | {_f(result.get('ks'))} | {_f(result.get('capture_top20'))} | "
        f"{_f(result.get('pct_alto'))} |",
        "",
        "## Tasa de fuga por rango de antiguedad",
        "",
        "| Rango | n | Tasa real | Prob. media |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {r['rango']} | {r['n']} | {_f(r['tasa_real'])} | {_f(r['prob_media'])} |"
        for r in result.get("tasa_por_antiguedad", [])
    ]
    ctrl = result.get("vs_control")
    if ctrl and ctrl.get("tasa_por_antiguedad_diff"):
        lines += [
            "",
            f"## Comparacion vs control ({ctrl['control_period']})",
            "",
            f"AUC control {_f(ctrl.get('auc_control'))} | diferencia "
            f"{_f(ctrl.get('auc_diff'), '+.3f')}",
            "",
            "| Rango | Diferencia tasa (pp) |",
            "|---|---:|",
        ]
        lines += [
            f"| {b['rango']} | {100 * b['diff']:+.1f} |" for b in ctrl["tasa_por_antiguedad_diff"]
        ]
    lines += ["", "## Alertas (requieren etiquetas)", ""]
    lines += [f"- {a}" for a in result.get("alertas", [])] or ["- ninguna"]
    return "\n".join(lines) + "\n"


def load_period_inputs(
    cfg: Settings, period: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """(scores, etiquetas, clientes) del periodo desde local o S3."""
    from attrition.data import load_raw

    region = cfg.aws.region
    scores, _ = io.read_csv(scores_uri(cfg, period), region=region)
    labels, _ = io.read_csv(labels_uri(cfg, period), region=region)
    try:
        clientes = load_raw(cfg, "oot", period).clientes
    except FileNotFoundError:
        log.warning("sin clientes crudos: no se calcula tasa por antiguedad", extra={"p": period})
        clientes = None
    return scores, labels, clientes


def run_evaluate_labels(
    cfg: Settings,
    period: str,
    eval_date: date,
    control_period: str | None = None,
    log_mlflow: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    """Evalua un periodo (y opcionalmente lo compara con el de control); escribe JSON + MD en
    `<scoring.local_root|s3>/monitoring/<period>/evaluacion_etiquetas_<period>.{json,md}`."""
    from attrition.batch import output_base

    scores, labels, clientes = load_period_inputs(cfg, period)
    result = evaluate_period(scores, labels, cfg, period, eval_date, clientes)
    if control_period and control_period != period:
        c_scores, c_labels, c_cli = load_period_inputs(cfg, control_period)
        control = evaluate_period(c_scores, c_labels, cfg, control_period, eval_date, c_cli)
        result["vs_control"] = compare_to_control(result, control, cfg)
    if write:
        base = io.join_uri(output_base(cfg, cfg.scoring.monitoring_prefix), str(period))
        region = cfg.aws.region
        result["outputs"] = [
            io.write_json(result, io.join_uri(base, f"evaluacion_etiquetas_{period}.json"), region),
            io.write_text(
                render_markdown(result),
                io.join_uri(base, f"evaluacion_etiquetas_{period}.md"),
                region,
            ),
        ]
    if log_mlflow and result.get("estado") == "evaluado":
        _log_mlflow(cfg, result)
    return result


def _log_mlflow(cfg: Settings, result: dict[str, Any]) -> None:
    import mlflow

    from attrition.tracking import base_tags, setup_mlflow

    setup_mlflow(cfg)
    keys = ("n", "tasa_observada", "prob_media_etiquetados", "gap_calibracion", "auc", "ks")
    with mlflow.start_run(run_name=f"labels-{result['period']}"):
        mlflow.set_tags(
            {
                **base_tags(cfg, data_period=result["period"]),
                "pipeline_step": "label_evaluation",
                "model_version": str(result.get("model_version")),
                "eval_date": result["eval_date"],
            }
        )
        mlflow.log_metrics(
            {
                **{k: result[k] for k in keys if result.get(k) is not None},
                "n_alertas": len(result.get("alertas", [])),
            }
        )
