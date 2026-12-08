"""Corrida de monitoreo de los lotes de la guia de drift (local o contra S3).

Para cada periodo: score-batch (modelo FIJO, sin reentrenar) + drift PSI vs la referencia de
entrenamiento (202408, la que usa el batch productivo) + drift vs la referencia de la guia
(septiembre-noviembre 2024: perfil construido aqui con los mismos bins) + KS del canal 2 +
cambio de % provincia en pp + evaluacion con etiquetas a una fecha dada. Consolida todo en una
tabla markdown.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from attrition import io
from attrition.config import Settings
from attrition.data import load_raw
from attrition.features import build_features, split_feature_types
from attrition.labels import compare_to_control, evaluate_period, load_period_inputs
from attrition.logging_utils import get_logger
from attrition.lotes import pct_provincia
from attrition.monitoring import build_reference, drift_report

log = get_logger(__name__)

CANAL2 = "NRO_ACCES_CANAL2_MENOS0"
KS_PVALUE_ALERT = 0.01


def _top_vars(summary: dict[str, Any], n: int = 3) -> str:
    rows = [r for r in summary.get("top_variables", []) if r["estado"] != "estable"][:n]
    return ", ".join(f"{r['variable']} ({r['psi']:.2f})" for r in rows) or "-"


def _scoring_alerts(
    ref_summary: dict[str, Any], ks_p: float, prov_pp: float | None, label: str
) -> list[str]:
    alerts = []
    if ref_summary["estado_global"] != "estable":
        alerts.append(
            f"PSI {label}: {ref_summary['estado_global']} "
            f"({ref_summary['n_critico']} criticas, {ref_summary['n_alerta']} en alerta)"
        )
    if ref_summary.get("score_estado") not in (None, "estable"):
        alerts.append(f"PSI score {label}: {ref_summary['score_psi']:.3f}")
    if ks_p < KS_PVALUE_ALERT:
        alerts.append(f"KS canal 2 p={ks_p:.1e} < {KS_PVALUE_ALERT}")
    if prov_pp is not None and abs(prov_pp) >= 10:
        alerts.append(f"% provincia {prov_pp:+.1f} pp")
    return alerts


def run_monitor_lotes(
    cfg: Settings,
    periods: list[str],
    reference_periods: list[str],
    control_period: str,
    eval_date: date,
    model: Any = None,
    model_meta: dict[str, Any] | None = None,
    train_reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score + drift (dos referencias) + etiquetas para cada periodo. Devuelve filas + detalle."""
    from attrition.batch import load_drift_reference, output_base, run_drift, score_period
    from attrition.registry import load_model_by_alias

    if model is None:
        model, model_meta = load_model_by_alias(cfg)
    model_meta = model_meta or {}
    if train_reference is None:
        train_reference = load_drift_reference(model_meta["run_id"])

    feats: dict[str, pd.DataFrame] = {}
    probs: dict[str, np.ndarray] = {}
    raws: dict[str, pd.DataFrame] = {}
    for p in sorted(set(periods) | set(reference_periods) | {control_period}):
        score_period(cfg, p, skip_drift=True, model=model, model_meta=model_meta)
        raw = load_raw(cfg, "oot", p)
        X = build_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data)
        feats[p], probs[p], raws[p] = X, model.predict_proba(X)[:, 1], raw.clientes

    X_ref = pd.concat([feats[p] for p in reference_periods])
    _, categorical = split_feature_types(X_ref, cfg.features)
    ref_scores = np.concatenate([probs[p] for p in reference_periods])
    guide_reference = build_reference(X_ref, categorical, ref_scores, cfg.monitoring.numeric_bins)
    cli_ref = pd.concat([raws[p] for p in reference_periods])
    prov_ref = pct_provincia(cli_ref)
    canal2_ref = cli_ref[CANAL2].to_numpy("float64")

    evals = {}
    for p in sorted(set(periods) | {control_period}):
        scores, labels, clientes = load_period_inputs(cfg, p)
        evals[p] = evaluate_period(scores, labels, cfg, p, eval_date, clientes)
    control_eval = evals[control_period]

    rows, details = [], {}
    base = output_base(cfg, cfg.scoring.monitoring_prefix)
    for p in periods:
        train_summary = run_drift(
            cfg,
            p,
            features=feats[p],
            scores=probs[p],
            model_meta=model_meta,
            reference=train_reference,
        )
        table, guide_summary = drift_report(guide_reference, feats[p], probs[p], cfg.monitoring)
        io.write_dataframe(
            table, io.join_uri(base, p, f"drift_psi_ref_sep_nov_{p}.csv"), cfg.aws.region
        )
        psi_canal2 = float(table.loc[table["variable"] == CANAL2, "psi"].iloc[0])
        canal2 = raws[p][CANAL2].to_numpy("float64")
        ks = ks_2samp(canal2, canal2_ref)
        prov = pct_provincia(raws[p])
        prov_pp = None if prov is None or prov_ref is None else 100 * (prov - prov_ref)
        ev = evals[p]
        if p != control_period:
            ev["vs_control"] = compare_to_control(ev, control_eval, cfg)
        in_ref = p in reference_periods
        scoring_alerts = _scoring_alerts(guide_summary, ks.pvalue, prov_pp, "vs sep-nov")
        rows.append(
            {
                "period": p,
                "rol": "referencia"
                if in_ref
                else "control"
                if p == control_period
                else "cambio en entradas",
                "pct_provincia": prov,
                "provincia_pp_vs_ref": prov_pp,
                "canal2_mean": float(np.mean(canal2)),
                "canal2_psi_ref": psi_canal2,
                "canal2_ks": float(ks.statistic),
                "canal2_ks_pvalue": float(ks.pvalue),
                "estado_ref_sep_nov": guide_summary["estado_global"],
                "max_psi_ref_sep_nov": guide_summary["max_psi"],
                "score_psi_ref_sep_nov": guide_summary["score_psi"],
                "top_psi_ref_sep_nov": _top_vars(guide_summary),
                "estado_ref_train": train_summary["estado_global"],
                "max_psi_ref_train": train_summary["max_psi"],
                "top_psi_ref_train": _top_vars(train_summary),
                "alertas_scoring": scoring_alerts,
                "prob_media": ev.get("prob_media"),
                "pct_alto": ev.get("pct_alto"),
                "estado_etiquetas": ev.get("estado"),
                "tasa_observada": ev.get("tasa_observada"),
                "auc": ev.get("auc"),
                "ks": ev.get("ks"),
                "capture_top20": ev.get("capture_top20"),
                "alertas_etiquetas": ev.get("alertas", []),
                "fecha_disponible": ", ".join(ev.get("fecha_disponible", [])),
            }
        )
        details[p] = {"evaluacion": ev, "drift_ref_sep_nov": guide_summary}

    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model": model_meta,
        "periods": periods,
        "reference_periods": reference_periods,
        "control_period": control_period,
        "eval_date": eval_date.isoformat(),
        "pct_provincia_ref": prov_ref,
        "canal2_mean_ref": float(np.mean(canal2_ref)),
        "rows": rows,
        "details": details,
    }
    result["outputs"] = [
        io.write_json(result, io.join_uri(base, "lotes", "monitoreo_lotes.json"), cfg.aws.region)
    ]
    return result


def _f(v: Any, fmt: str = ".3f") -> str:
    return "n/a" if v is None else format(v, fmt)


def _pct(v: Any) -> str:
    return "n/a" if v is None else f"{100 * v:.1f} %"


def render_monitor_markdown(result: dict[str, Any], title_note: str = "") -> str:
    """Tabla consolidada (alertas al puntuar vs alertas que requieren etiquetas)."""
    m = result["model"]
    lines = [
        "# Monitoreo de lotes (guia de drift)",
        "",
        title_note,
        "",
        f"- Modelo: `{m.get('model_name')}` v{m.get('model_version')} "
        f"(alias `{m.get('model_alias')}`, run `{m.get('run_id')}`), FIJO para todos los cortes.",
        f"- Referencia de la guia: {', '.join(result['reference_periods'])} "
        f"(% provincia {_pct(result['pct_provincia_ref'])}, canal 2 media "
        f"{result['canal2_mean_ref']:.2f}). Control: {result['control_period']}.",
        "- Referencia del batch productivo: perfil de entrenamiento 202408 (drift_reference.json).",
        f"- Etiquetas: FECHA_DISPONIBLE <= {result['eval_date']}.",
        f"- Generado: {result['generated_at']}",
        "",
        "## 1. Al puntuar (sin etiquetas)",
        "",
        "| Periodo | Rol | % provincia | Δ pp vs ref | Canal 2 media | PSI canal 2 | KS canal 2 "
        "(p) | Estado PSI vs sep-nov (max) | Top PSI vs sep-nov | Estado PSI vs train 202408 "
        "(max) | Prob. media | % alto |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['period']} | {r['rol']} | {_pct(r['pct_provincia'])} | "
            f"{_f(r['provincia_pp_vs_ref'], '+.1f')} | {r['canal2_mean']:.2f} | "
            f"{r['canal2_psi_ref']:.3f} | {r['canal2_ks']:.3f} ({r['canal2_ks_pvalue']:.1e}) | "
            f"{r['estado_ref_sep_nov']} ({r['max_psi_ref_sep_nov']:.3f}) | "
            f"{r['top_psi_ref_sep_nov']} | "
            f"{r['estado_ref_train']} ({r['max_psi_ref_train']:.3f}) | "
            f"{_f(r['prob_media'])} | {_pct(r['pct_alto'])} |"
        )
    lines += [
        "",
        "## 2. Cuando llegan las etiquetas",
        "",
        "| Periodo | FECHA_DISPONIBLE | Estado | Tasa observada | Prob. media | AUC | KS | "
        "Captura top 20 % |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['period']} | {r['fecha_disponible']} | {r['estado_etiquetas']} | "
            f"{_f(r['tasa_observada'])} | {_f(r['prob_media'])} | {_f(r['auc'])} | "
            f"{_f(r['ks'])} | {_f(r['capture_top20'])} |"
        )
    lines += ["", "### Tasa de fuga por rango de antiguedad (vs control)", ""]
    for p, d in result["details"].items():
        ev = d["evaluacion"]
        bands = ev.get("tasa_por_antiguedad", [])
        if not bands:
            continue
        diffs = {
            b["rango"]: b["diff"]
            for b in ev.get("vs_control", {}).get("tasa_por_antiguedad_diff", [])
        }
        cells = ", ".join(
            f"{b['rango']}: {100 * b['tasa_real']:.1f} %"
            + (f" ({100 * diffs[b['rango']]:+.1f} pp)" if b["rango"] in diffs else "")
            for b in bands
        )
        lines.append(f"- **{p}** — {cells}")
    lines += [
        "",
        "## 3. Alertas: detectables al puntuar vs que requieren etiquetas",
        "",
        "| Periodo | Al puntuar (PSI / KS / % provincia) | Requieren etiquetas |",
        "|---|---|---|",
    ]
    for r in result["rows"]:
        a1 = "<br>".join(r["alertas_scoring"]) or "ninguna"
        a2 = "<br>".join(r["alertas_etiquetas"]) or (
            "ninguna" if r["estado_etiquetas"] == "evaluado" else "pendiente (sin etiquetas)"
        )
        lines.append(f"| {r['period']} | {a1} | {a2} |")
    lines += [
        "",
        "Notas: los periodos de referencia se comparan contra un perfil que los incluye "
        "(PSI ~0 por construccion). El drift vs train 202408 es el que corre el batch productivo "
        "y publica en CloudWatch; el de septiembre-noviembre es el que pide la guia.",
    ]
    return "\n".join(lines) + "\n"


def write_monitor_markdown(result: dict[str, Any], path: str | Path, note: str = "") -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_monitor_markdown(result, note), encoding="utf-8")
    return str(path)
