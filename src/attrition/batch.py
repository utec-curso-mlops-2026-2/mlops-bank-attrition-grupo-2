"""Scoring batch mensual (OOT) + paso de drift (PSI) como parte del pipeline."""

from __future__ import annotations

import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from attrition import io
from attrition.config import ScoringConfig, Settings
from attrition.data import load_raw
from attrition.features import model_features
from attrition.logging_utils import get_logger
from attrition.metrics import score_distribution_stats
from attrition.monitoring import drift_report, publish_cloudwatch, render_html
from attrition.offers import suggest_offer

log = get_logger(__name__)

OUTPUT_COLUMNS = [
    "id_cliente",
    "probabilidad_fuga",
    "decil",
    "segmento_riesgo",
    "fecha_score",
    "periodo",
    "version_modelo",
    "model_alias",
    "run_id",
]
OFFER_COLUMN = "oferta_retencion_sugerida"


def output_base(cfg: Settings, prefix: str) -> str:
    """`s3://<bucket>/<prefix>` o `<scoring.local_root>/<prefix>`."""
    if cfg.scoring.output == "s3":
        if not cfg.data.bucket:
            raise ValueError("scoring.output=s3 requiere DATA_BUCKET / data.bucket")
        return f"s3://{cfg.data.bucket}/{prefix}"
    return io.join_uri(cfg.scoring.local_root, prefix)


def assign_segment(prob: np.ndarray | pd.Series, scfg: ScoringConfig) -> np.ndarray:
    """alto / medio / bajo segun umbrales de probabilidad del config."""
    p = np.asarray(prob, dtype="float64")
    seg = scfg.segments
    return np.where(p >= seg.alto, "alto", np.where(p >= seg.medio, "medio", "bajo"))


def assign_decile(prob: np.ndarray | pd.Series, n_deciles: int = 10) -> np.ndarray:
    """Decil 1 = mayor riesgo. Empates se rompen por orden de aparicion (determinista)."""
    p = pd.Series(np.asarray(prob, dtype="float64"))
    rank = p.rank(method="first", ascending=False).to_numpy()
    return (np.floor((rank - 1) * n_deciles / len(p)) + 1).astype("int64").clip(1, n_deciles)


def build_scores_frame(
    ids: pd.Index | np.ndarray,
    prob: np.ndarray,
    cfg: Settings,
    period: str,
    model_meta: dict[str, Any],
    scored_at: datetime | None = None,
    features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tabla de salida ordenada por probabilidad de fuga (desc).

    Si se pasan `features`, agrega la oferta de retencion sugerida (reglas del config).
    """
    scored_at = scored_at or datetime.now(UTC)
    df = pd.DataFrame(
        {
            "id_cliente": np.asarray(ids),
            "probabilidad_fuga": np.round(np.asarray(prob, dtype="float64"), 6),
            "decil": assign_decile(prob, cfg.scoring.n_deciles),
            "segmento_riesgo": assign_segment(prob, cfg.scoring),
            "fecha_score": scored_at.date().isoformat(),
            "periodo": str(period),
            "version_modelo": str(model_meta.get("model_version")),
            "model_alias": str(model_meta.get("model_alias") or ""),
            "run_id": str(model_meta.get("run_id")),
        }
    )
    columns = list(OUTPUT_COLUMNS)
    if features is not None:
        records = features.to_dict(orient="records")
        df[OFFER_COLUMN] = [
            suggest_offer(r, seg, cfg.offers)[0]
            for r, seg in zip(records, df["segmento_riesgo"], strict=True)
        ]
        columns.append(OFFER_COLUMN)
    return df.sort_values(
        ["probabilidad_fuga", "id_cliente"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)[columns]


def write_scores(df: pd.DataFrame, cfg: Settings, period: str) -> list[str]:
    base = io.join_uri(output_base(cfg, cfg.scoring.scores_prefix), str(period))
    written = []
    for fmt in cfg.scoring.formats:
        uri = io.join_uri(base, f"scores_{period}.{fmt}")
        written.append(io.write_dataframe(df, uri, region=cfg.aws.region))
    return written


def model_tags(model_meta: dict[str, Any]) -> dict[str, str]:
    """Tags MLflow que identifican el modelo que puntuo (version fija o alias)."""
    return {
        "model_version": str(model_meta.get("model_version")),
        "model_alias": str(model_meta.get("model_alias") or ""),
        "model_uri": str(model_meta.get("model_uri") or ""),
        "model_run_id": str(model_meta.get("run_id") or ""),
    }


def load_drift_reference(run_id: str) -> dict[str, Any]:
    """Descarga `monitoring/drift_reference.json` del run que entreno el modelo."""
    import mlflow

    path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="monitoring/drift_reference.json"
    )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score_period(
    cfg: Settings,
    period: str,
    skip_drift: bool = False,
    model: Any = None,
    model_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lee OOT del periodo, construye features (misma funcion que train), predice y escribe."""
    import mlflow

    from attrition.registry import load_serving_model
    from attrition.tracking import base_tags, setup_mlflow

    t0 = time.perf_counter()
    setup_mlflow(cfg)
    if model is None:
        model, model_meta = load_serving_model(cfg)
    model_meta = model_meta or {}
    raw = load_raw(cfg, "oot", period)
    X = model_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data, model)
    prob = model.predict_proba(X)[:, 1]
    scores = build_scores_frame(X.index, prob, cfg, period, model_meta, features=X)
    outputs = write_scores(scores, cfg, period)
    seg_counts = scores["segmento_riesgo"].value_counts().to_dict()
    stats = score_distribution_stats(prob, "score_")
    result: dict[str, Any] = {
        "period": period,
        "n_scored": len(scores),
        "outputs": outputs,
        "segments": seg_counts,
        "model": model_meta,
        "score_stats": stats,
    }

    with mlflow.start_run(run_name=f"batch-score-{period}"):
        mlflow.set_tags(
            {
                **base_tags(cfg, data_period=period),
                "pipeline_step": "batch_scoring",
                **model_tags(model_meta),
            }
        )
        for key, uri in raw.uris.items():
            mlflow.log_param(f"data_uri_{key}", uri)
            mlflow.log_param(f"data_sha256_{key}", raw.sha256[key])
        mlflow.log_metrics(
            {
                **stats,
                "n_scored": len(scores),
                **{f"n_segmento_{k}": v for k, v in seg_counts.items()},
            }
        )
        mlflow.log_param("outputs", ",".join(outputs))
    if not skip_drift:
        result["drift"] = run_drift(cfg, period, features=X, scores=prob, model_meta=model_meta)
    result["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    log.info(
        "scoring batch completado",
        extra={
            k: v
            for k, v in result.items()
            if k in ("period", "n_scored", "outputs", "segments", "elapsed_seconds")
        },
    )
    return result


def run_drift(
    cfg: Settings,
    period: str,
    features: pd.DataFrame | None = None,
    scores: np.ndarray | None = None,
    model_meta: dict[str, Any] | None = None,
    model: Any = None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """PSI de variables y score del periodo vs referencia de entrenamiento del modelo en uso."""
    import mlflow

    from attrition.registry import load_serving_model
    from attrition.tracking import base_tags, setup_mlflow

    setup_mlflow(cfg)
    if features is None or scores is None or model_meta is None:
        if model is None:
            model, model_meta = load_serving_model(cfg)
        raw = load_raw(cfg, "oot", period)
        features = model_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data, model)
        scores = model.predict_proba(features)[:, 1]
    model_meta = model_meta or {}
    if reference is None:
        if not model_meta.get("run_id"):
            raise LookupError("No se puede ubicar la referencia de drift (run_id desconocido)")
        reference = load_drift_reference(model_meta["run_id"])

    table, summary = drift_report(reference, features, scores, cfg.monitoring)
    summary.update(
        {
            "period": period,
            "model_version": model_meta.get("model_version"),
            "model_alias": model_meta.get("model_alias"),
            "model_uri": model_meta.get("model_uri"),
            # run de entrenamiento del modelo servido: de ahi sale drift_reference.json
            "reference_run_id": model_meta.get("run_id"),
            "generated_at": datetime.now(UTC).isoformat(),
        }
    )
    base = io.join_uri(output_base(cfg, cfg.scoring.monitoring_prefix), str(period))
    region = cfg.aws.region
    html = render_html(table, summary, f"Reporte de drift (PSI) - periodo {period}")
    outputs = [
        io.write_json(summary, io.join_uri(base, f"drift_summary_{period}.json"), region),
        io.write_dataframe(table, io.join_uri(base, f"drift_psi_{period}.csv"), region),
        io.write_text(html, io.join_uri(base, f"drift_report_{period}.html"), region),
    ]
    summary["outputs"] = outputs

    with mlflow.start_run(run_name=f"drift-{period}"):
        mlflow.set_tags(
            {
                **base_tags(cfg, data_period=period),
                "pipeline_step": "drift",
                **model_tags(model_meta),
                "estado_global": summary["estado_global"],
            }
        )
        mlflow.log_metrics(
            {
                "max_psi": summary["max_psi"],
                "n_critico": summary["n_critico"],
                "n_alerta": summary["n_alerta"],
                "n_estable": summary["n_estable"],
            }
        )
        if summary["score_psi"] is not None:
            mlflow.log_metric("score_psi", summary["score_psi"])
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            table.to_csv(d / "drift_psi.csv", index=False)
            (d / "drift_report.html").write_text(html, encoding="utf-8")
            (d / "drift_summary.json").write_text(json.dumps(summary, indent=2, default=str))
            mlflow.log_artifacts(str(d), artifact_path="drift")
    summary["cloudwatch_published"] = publish_cloudwatch(
        summary,
        cfg.monitoring,
        period,
        cfg.registry.model_name,
        region,
        model_version=model_meta.get("model_version"),
    )
    log.info(
        "drift calculado",
        extra={
            "period": period,
            "max_psi": summary["max_psi"],
            "score_psi": summary["score_psi"],
            "estado_global": summary["estado_global"],
        },
    )
    return summary
