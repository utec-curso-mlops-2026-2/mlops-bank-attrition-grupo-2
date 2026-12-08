"""Pipeline de entrenamiento: features -> split train/valid/test -> >=3 modelos -> seleccion
(valid) -> calibracion (valid) -> evaluacion final (test) -> registro -> OOT.

Protocolo de evaluacion (el test es intocable):
- train: ajuste de cada candidato (y CV de Optuna si el tuning esta activo).
- valid: seleccion del mejor candidato y ajuste del calibrador de probabilidades.
- test: se evalua UNA sola vez, con el modelo final calibrado (reporte + compuerta del registry).

Organizacion en MLflow: 1 run padre por ejecucion, 1 run hijo (nested) por candidato (metricas
train/valid), 1 run hijo `final-<modelo>` con el modelo calibrado, sus metricas de test y el
artefacto que se registra (+ run de tuning con trials anidados si Optuna esta activo).
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from attrition import plots
from attrition.batch import assign_segment
from attrition.config import CalibrationConfig, ModelSpec, Settings
from attrition.data import load_raw
from attrition.features import build_features, get_target, split_feature_types
from attrition.logging_utils import get_logger
from attrition.metrics import (
    brier,
    evaluate,
    expected_calibration_error,
    gains_table,
    score_distribution_stats,
    segment_table,
)
from attrition.models import make_estimator
from attrition.monitoring import build_reference, numeric_bin_edges, numeric_proportions
from attrition.preprocessing import build_pipeline, build_preprocessor
from attrition.tracking import base_tags, setup_mlflow

log = get_logger(__name__)

MODEL_REQUIREMENTS = (
    "scikit-learn",
    "lightgbm",
    "pandas",
    "numpy",
    "scipy",
    "cloudpickle",
    "mlflow",
)


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series


@dataclass
class Candidate:
    """Modelo candidato: ajustado en train, medido en train/valid (nunca en test)."""

    name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    train_scores: np.ndarray
    valid_scores: np.ndarray
    params: dict[str, Any]
    run_id: str | None = None


@dataclass
class FinalModel:
    """Candidato elegido + calibrador. Es lo que se evalua en test y se registra."""

    name: str
    model: Any  # CalibratedClassifierCV(FrozenEstimator(pipeline)) o el pipeline sin calibrar
    base: Candidate
    calibration: str
    metrics: dict[str, float]
    train_scores: np.ndarray
    test_scores: np.ndarray
    test_scores_raw: np.ndarray
    run_id: str | None = None
    model_uri: str | None = None


# --------------------------------------------------------------------------- helpers puros
def pip_requirements() -> list[str]:
    reqs = []
    for pkg in MODEL_REQUIREMENTS:
        try:
            reqs.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            continue
    return reqs


def data_version(period: str, sha256: dict[str, str]) -> str:
    """Identificador corto y estable de la version de datos: periodo + hash combinado."""
    import hashlib

    combo = hashlib.sha256("".join(sha256[k] for k in sorted(sha256)).encode()).hexdigest()
    return f"{period}-{combo[:12]}"


def split_data(X: pd.DataFrame, y: pd.Series, cfg: Settings) -> Splits:
    """train / valid / test estratificado y reproducible.

    Primero se separa el test (misma semilla y fraccion que el split train/test historico, asi
    el test no cambia) y luego valid sale del resto.
    """
    sc, seed = cfg.split, cfg.project.seed
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=sc.test_size, random_state=seed, stratify=y if sc.stratify else None
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_rest,
        y_rest,
        test_size=sc.valid_size / (1.0 - sc.test_size),
        random_state=seed,
        stratify=y_rest if sc.stratify else None,
    )
    return Splits(X_train, X_valid, X_test, y_train, y_valid, y_test)


def prefixed(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def _evaluate(y: pd.Series, s: np.ndarray, cfg: Settings) -> dict[str, float]:
    ev = cfg.evaluation
    return evaluate(y.to_numpy(), s, ev.contact_pct, ev.lift_percentiles, ev.calibration_bins)


def fit_and_evaluate(
    name: str,
    spec: ModelSpec,
    sp: Splits,
    cfg: Settings,
    numeric: list[str],
    categorical: list[str],
    params: dict[str, Any] | None = None,
) -> Candidate:
    """Ajusta preprocesamiento + modelo SOLO con train y lo mide en train/valid.

    El test no se toca aqui: `valid_*` es lo que decide la seleccion.
    """
    params = dict(spec.params if params is None else params)
    pipe = build_pipeline(
        build_preprocessor(numeric, categorical, cfg.preprocessing, scale=spec.scale),
        make_estimator(name, params, cfg.project.seed),
    )
    pipe.fit(sp.X_train, sp.y_train)
    s_train = pipe.predict_proba(sp.X_train)[:, 1]
    s_valid = pipe.predict_proba(sp.X_valid)[:, 1]
    metrics = {
        **prefixed(_evaluate(sp.y_train, s_train, cfg), "train"),
        **prefixed(_evaluate(sp.y_valid, s_valid, cfg), "valid"),
    }
    metrics["overfit_gap_valid_auc"] = metrics["train_auc"] - metrics["valid_auc"]
    return Candidate(name, pipe, metrics, s_train, s_valid, params)


def select_best(candidates: list[Candidate], metric: str, max_gap: float) -> tuple[Candidate, str]:
    """Criterio explicito: max `valid_<metric>` entre los que cumplen
    `overfit_gap_valid_auc` = train_auc - valid_auc <= max_gap.

    El test NO participa en la seleccion (evita sesgo de seleccion). Si ninguno cumple el gap,
    se elige el de mejor metrica y se reporta.
    """
    if not candidates:
        raise ValueError("No hay modelos candidatos")
    key = f"valid_{metric}"
    eligible = [c for c in candidates if c.metrics["overfit_gap_valid_auc"] <= max_gap]
    pool, note = (eligible, "cumple gap") if eligible else (candidates, "ninguno cumple gap")
    best = max(pool, key=lambda c: c.metrics[key])
    reason = (
        f"max {key} con overfit_gap_valid_auc <= {max_gap} ({note}): "
        f"{best.name}={best.metrics[key]:.4f}"
    )
    return best, reason


def calibrate(
    pipe: Pipeline, X_valid: pd.DataFrame, y_valid: pd.Series, ccfg: CalibrationConfig
) -> tuple[Any, str]:
    """Calibra las probabilidades del pipeline YA ajustado usando valid (no re-entrena).

    `FrozenEstimator` impide que el calibrador vuelva a ajustar el pipeline: solo aprende el
    mapeo score -> probabilidad (isotonica o Platt) sobre valid. El resultado expone
    `predict_proba(DataFrame)` igual que el pipeline, asi batch y API no cambian.
    """
    if not ccfg.enabled:
        return pipe, "none"
    cal = CalibratedClassifierCV(FrozenEstimator(pipe), method=ccfg.method)
    cal.fit(X_valid, y_valid)
    return cal, ccfg.method


def segment_metrics(
    y: pd.Series, scores: np.ndarray, cfg: Settings, prefix: str
) -> dict[str, float]:
    """% de clientes y tasa de fuga real por segmento (alto/medio/bajo)."""
    t = segment_table(y.to_numpy(), assign_segment(scores, cfg.scoring))
    out: dict[str, float] = {}
    for row in t.itertuples():
        out[f"{prefix}_pct_segmento_{row.seg}"] = float(row.pct)
        out[f"{prefix}_tasa_segmento_{row.seg}"] = float(row.tasa_real)
    return out


def evaluate_final(
    best: Candidate, model: Any, calibration: str, sp: Splits, cfg: Settings
) -> FinalModel:
    """Unica evaluacion sobre test, con el modelo final (calibrado)."""
    s_train = model.predict_proba(sp.X_train)[:, 1]
    s_valid = model.predict_proba(sp.X_valid)[:, 1]
    s_test = model.predict_proba(sp.X_test)[:, 1]
    s_test_raw = best.pipeline.predict_proba(sp.X_test)[:, 1]
    bins = cfg.evaluation.calibration_bins
    y_te = sp.y_test.to_numpy()
    metrics = {
        **prefixed(_evaluate(sp.y_train, s_train, cfg), "train"),
        # valid es optimista para calibracion (el calibrador se ajusto ahi): solo referencia
        **prefixed(_evaluate(sp.y_valid, s_valid, cfg), "valid"),
        **prefixed(_evaluate(sp.y_test, s_test, cfg), "test"),
        "test_brier_raw": brier(y_te, s_test_raw),
        "test_ece_raw": expected_calibration_error(y_te, s_test_raw, bins),
        **segment_metrics(sp.y_test, s_test, cfg, "test"),
    }
    metrics["overfit_gap_auc"] = metrics["train_auc"] - metrics["test_auc"]
    return FinalModel(
        name=best.name,
        model=model,
        base=best,
        calibration=calibration,
        metrics=metrics,
        train_scores=s_train,
        test_scores=s_test,
        test_scores_raw=s_test_raw,
    )


def feature_importance(
    pipe: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int, max_rows: int = 4000
) -> pd.Series:
    """Importancia nativa (arboles / |coef|) o permutation importance como respaldo."""
    est = pipe.named_steps["model"]
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=names, dtype="float64")
    if hasattr(est, "coef_"):
        return pd.Series(np.abs(np.ravel(est.coef_)), index=names, dtype="float64")
    sample = X.sample(min(max_rows, len(X)), random_state=seed)
    res = permutation_importance(
        pipe, sample, y.loc[sample.index], scoring="roc_auc", n_repeats=3, random_state=seed
    )
    return pd.Series(res.importances_mean, index=X.columns, dtype="float64")


def with_score_reference(
    reference: dict[str, Any], train_scores: np.ndarray, cfg: Settings
) -> dict[str, Any]:
    """Agrega a la referencia de features el perfil del score en train (para PSI del score)."""
    edges = numeric_bin_edges(train_scores, cfg.monitoring.numeric_bins)
    return {
        **reference,
        "score": {
            "type": "numeric",
            "edges": edges,
            "expected": numeric_proportions(train_scores, edges),
        },
    }


def training_features(cfg: Settings, raw: Any) -> pd.DataFrame:
    """Features de entrenamiento: calculadas aqui, o leidas del Feature Store si se configura."""
    if cfg.feature_store.enabled and cfg.feature_store.use_for_training:
        from attrition import feature_store

        fs_feats = feature_store.read_offline_features(cfg, raw.period)
        ids = raw.clientes[cfg.data.id_col]
        return fs_feats.loc[fs_feats.index.intersection(ids)]
    return build_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data)


# --------------------------------------------------------------------------- logging MLflow
def _log_eval_plots(
    d: Path, y: np.ndarray, s: np.ndarray, label: str, name: str, cfg: Settings
) -> None:
    ev = cfg.evaluation
    plots.plot_roc(y, s, d / "roc_curve.png", f"ROC {label} - {name}")
    plots.plot_ks(y, s, d / "ks_plot.png", f"KS {label} - {name}")
    plots.plot_gain_lift(y, s, d / "gain_lift.png", f"{name} ({label})")
    plots.plot_confusion(y, s, ev.contact_pct, d / "confusion_matrix_top.png")
    gains_table(y, s).to_csv(d / "gains_table.csv", index=False)


def _log_candidate(cand: Candidate, sp: Splits, cfg: Settings, tags: dict[str, str]) -> None:
    """Run hijo del candidato: hiperparametros, metricas train/valid y graficos sobre valid."""
    import mlflow

    mlflow.set_tags({**tags, "model_type": cand.name, "pipeline_step": "candidate"})
    mlflow.log_params({f"hp_{k}": v for k, v in cand.params.items()})
    mlflow.log_metrics(cand.metrics)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        y_va = sp.y_valid.to_numpy()
        _log_eval_plots(d, y_va, cand.valid_scores, "valid", cand.name, cfg)
        plots.plot_calibration(
            y_va,
            {"sin calibrar": cand.valid_scores},
            d / "calibration.png",
            cfg.evaluation.calibration_bins,
        )
        imp = feature_importance(cand.pipeline, sp.X_valid, sp.y_valid, cfg.project.seed)
        plots.plot_feature_importance(imp, d / "feature_importance.png")
        imp.sort_values(ascending=False).to_csv(d / "feature_importance.csv", header=["importance"])
        (d / "metrics.json").write_text(json.dumps(cand.metrics, indent=2))
        mlflow.log_artifacts(str(d), artifact_path="evaluation")


def _log_final(
    final: FinalModel,
    sp: Splits,
    cfg: Settings,
    tags: dict[str, str],
    reference: dict[str, Any],
) -> None:
    """Run hijo del modelo final: metricas de test, graficos, referencia de drift y modelo."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_tags(
        {
            **tags,
            "model_type": final.name,
            "pipeline_step": "final_model",
            "calibration": final.calibration,
            "candidate_run_id": str(final.base.run_id),
        }
    )
    mlflow.log_params({f"hp_{k}": v for k, v in final.base.params.items()})
    mlflow.log_param("calibration_method", final.calibration)
    mlflow.log_metrics(final.metrics)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        y_te = sp.y_test.to_numpy()
        _log_eval_plots(d, y_te, final.test_scores, "test", final.name, cfg)
        plots.plot_calibration(
            y_te,
            {
                "sin calibrar": final.test_scores_raw,
                f"calibrado ({final.calibration})": final.test_scores,
            },
            d / "calibration.png",
            cfg.evaluation.calibration_bins,
        )
        segment_table(y_te, assign_segment(final.test_scores, cfg.scoring)).to_csv(
            d / "segments_test.csv", index=False
        )
        imp = feature_importance(final.base.pipeline, sp.X_valid, sp.y_valid, cfg.project.seed)
        plots.plot_feature_importance(imp, d / "feature_importance.png")
        imp.sort_values(ascending=False).to_csv(d / "feature_importance.csv", header=["importance"])
        (d / "metrics.json").write_text(json.dumps(final.metrics, indent=2))
        mlflow.log_artifacts(str(d), artifact_path="evaluation")
    # La referencia de drift viaja con el run del modelo (score de train ya calibrado)
    mlflow.log_dict(
        with_score_reference(reference, final.train_scores, cfg), "monitoring/drift_reference.json"
    )

    example = sp.X_train.head(5)
    signature = infer_signature(example, final.model.predict_proba(example)[:, 1])
    info = mlflow.sklearn.log_model(
        final.model,
        name="model",
        signature=signature,
        input_example=example,
        pip_requirements=pip_requirements(),
        serialization_format=cfg.mlflow.serialization_format,
    )
    final.model_uri = info.model_uri


def run_training(cfg: Settings, tune: bool | None = None, register: bool = True) -> dict[str, Any]:
    """Ejecuta el pipeline completo de entrenamiento y devuelve un resumen serializable."""
    import mlflow
    import mlflow.sklearn

    setup_mlflow(cfg)
    raw = load_raw(cfg, "train", cfg.data.train_period)
    X = training_features(cfg, raw)
    y = get_target(raw.clientes, cfg.data).loc[X.index]
    numeric, categorical = split_feature_types(X, cfg.features)
    sp = split_data(X, y, cfg)
    dver = data_version(raw.period, raw.sha256)
    tags = base_tags(cfg, dver, data_period=raw.period)
    do_tune = cfg.tuning.enabled if tune is None else tune
    log.info(
        "inicio entrenamiento",
        extra={
            "rows": len(X),
            "n_train": len(sp.X_train),
            "n_valid": len(sp.X_valid),
            "n_test": len(sp.X_test),
            "n_features": X.shape[1],
            "data_version": dver,
            "tuning": do_tune,
        },
    )

    reference = build_reference(sp.X_train, categorical, None, cfg.monitoring.numeric_bins)
    if cfg.mlflow.autolog:
        mlflow.sklearn.autolog(
            log_models=False,
            log_datasets=False,
            log_input_examples=False,
            log_model_signatures=False,
            log_post_training_metrics=False,
            silent=True,
        )
    candidates: list[Candidate] = []
    with mlflow.start_run(run_name=f"train-{raw.period}") as parent:
        mlflow.set_tags({**tags, "pipeline_step": "training", "run_level": "parent"})
        mlflow.log_params(
            {
                "seed": cfg.project.seed,
                "valid_size": cfg.split.valid_size,
                "test_size": cfg.split.test_size,
                "n_rows": len(X),
                "n_train": len(sp.X_train),
                "n_valid": len(sp.X_valid),
                "n_test": len(sp.X_test),
                "n_features": X.shape[1],
                "n_numeric": len(numeric),
                "n_categorical": len(categorical),
                "target_rate": round(float(y.mean()), 6),
                "data_period": raw.period,
                "data_source": cfg.data.source,
                "data_version": dver,
                "selection_metric": cfg.selection.metric,
                "selection_max_overfit_gap": cfg.selection.max_overfit_gap,
                "calibration_method": cfg.calibration.method if cfg.calibration.enabled else "none",
                "contact_pct": cfg.evaluation.contact_pct,
            }
        )
        for key, uri in raw.uris.items():
            mlflow.log_param(f"data_uri_{key}", uri)
            mlflow.log_param(f"data_sha256_{key}", raw.sha256[key])
        mlflow.log_dict(cfg.model_dump(mode="json"), "config/config_resolved.json")

        for name, spec in cfg.models.items():
            if not spec.enabled:
                continue
            with mlflow.start_run(run_name=name, nested=True) as child:
                cand = fit_and_evaluate(name, spec, sp, cfg, numeric, categorical)
                cand.run_id = child.info.run_id
                _log_candidate(cand, sp, cfg, tags)
                candidates.append(cand)
                log.info(
                    "modelo evaluado",
                    extra={
                        "model": name,
                        **{
                            k: round(v, 4)
                            for k, v in cand.metrics.items()
                            if k in ("train_auc", "valid_auc", "valid_ks", "valid_capture_top20")
                        },
                    },
                )

        tuning_summary = None
        if do_tune:
            from attrition.tuning import run_optuna

            base_name = cfg.tuning.model
            with mlflow.start_run(run_name=f"optuna-{base_name}", nested=True):
                mlflow.set_tags({**tags, "pipeline_step": "tuning"})
                # Optuna optimiza AUC por CV SOLO sobre train (valid y test quedan fuera)
                tuning_summary = run_optuna(cfg, sp.X_train, sp.y_train, numeric, categorical)
            tuned_name = f"{base_name}_optuna"
            with mlflow.start_run(run_name=tuned_name, nested=True) as child:
                cand = fit_and_evaluate(
                    tuned_name,
                    cfg.models[base_name],
                    sp,
                    cfg,
                    numeric,
                    categorical,
                    params=tuning_summary["best_params"],
                )
                cand.run_id = child.info.run_id
                baseline = next((c for c in candidates if c.name == base_name), None)
                if baseline is not None:
                    delta = cand.metrics["valid_auc"] - baseline.metrics["valid_auc"]
                    cand.metrics["tuning_improvement_valid_auc"] = delta
                    tuning_summary["valid_auc_improvement"] = delta
                _log_candidate(cand, sp, cfg, tags)
                candidates.append(cand)

        best, reason = select_best(candidates, cfg.selection.metric, cfg.selection.max_overfit_gap)
        mlflow.set_tags({"best_model": best.name, "selection_reason": reason})
        comparison = pd.DataFrame([{"model": c.name, **c.metrics} for c in candidates])
        mlflow.log_table(comparison, "selection/model_comparison.json")

        # Calibracion (valid) + unica evaluacion en test del modelo elegido
        with mlflow.start_run(run_name=f"final-{best.name}", nested=True) as child:
            model, calibration = calibrate(best.pipeline, sp.X_valid, sp.y_valid, cfg.calibration)
            final = evaluate_final(best, model, calibration, sp, cfg)
            final.run_id = child.info.run_id
            _log_final(final, sp, cfg, tags, reference)
        mlflow.log_metrics({f"best_{k}": v for k, v in final.metrics.items()})
        log.info(
            "modelo final evaluado en test",
            extra={
                "model": final.name,
                "calibration": calibration,
                **{
                    k: round(v, 4)
                    for k, v in final.metrics.items()
                    if k
                    in (
                        "test_auc",
                        "test_ks",
                        "test_capture_top20",
                        "test_precision_top20",
                        "test_ece_raw",
                        "test_ece",
                    )
                },
            },
        )

        # Scoring OOT (sin target): estadisticas de distribucion del score
        oot = load_raw(cfg, "oot", cfg.data.train_period)
        X_oot = build_features(oot.clientes, oot.requerimientos, cfg.features, cfg.data)
        s_oot = final.model.predict_proba(X_oot)[:, 1]
        oot_stats = score_distribution_stats(s_oot, "oot_score_")
        mlflow.log_metrics(oot_stats)
        mlflow.log_metrics(score_distribution_stats(final.test_scores, "test_score_"))
        for key, uri in oot.uris.items():
            mlflow.log_param(f"data_sha256_{key}", oot.sha256[key])
            mlflow.log_param(f"data_uri_{key}", uri)
        with tempfile.TemporaryDirectory() as tmp:
            plots.plot_score_hist(
                {"train": final.train_scores, "test": final.test_scores, "oot": s_oot},
                Path(tmp) / "score_distribution.png",
            )
            mlflow.log_artifact(str(Path(tmp) / "score_distribution.png"), "selection")

        registration: dict[str, Any] = {}
        if register:
            registration = _register_and_promote(cfg, final, tags, dver)

        summary = {
            "parent_run_id": parent.info.run_id,
            "experiment": cfg.mlflow.experiment_name,
            "data_version": dver,
            "data_period": raw.period,
            "n_rows": len(X),
            "n_train": len(sp.X_train),
            "n_valid": len(sp.X_valid),
            "n_test": len(sp.X_test),
            "n_features": int(X.shape[1]),
            "target_rate": float(y.mean()),
            "best_model": best.name,
            "selection_reason": reason,
            "models": {
                c.name: {k: round(float(v), 6) for k, v in c.metrics.items()} for c in candidates
            },
            "child_run_ids": {c.name: c.run_id for c in candidates},
            "final": {
                "model": final.name,
                "calibration": final.calibration,
                "run_id": final.run_id,
                "metrics": {k: round(float(v), 6) for k, v in final.metrics.items()},
            },
            "oot_score_stats": {k: round(v, 6) for k, v in oot_stats.items()},
            "tuning": tuning_summary,
            "registry": registration,
        }
        mlflow.log_dict(summary, "selection/train_summary.json")
    mlflow.sklearn.autolog(disable=True)
    return summary


def _register_and_promote(
    cfg: Settings, final: FinalModel, tags: dict[str, str], dver: str
) -> dict[str, Any]:
    from attrition import registry

    client = registry.get_client(cfg)
    mv = registry.register_version(
        client,
        cfg,
        final.model_uri,
        final.run_id,
        final.metrics,
        tags={
            "model_type": final.name,
            "calibration": final.calibration,
            "data_version": dver,
            "git_commit": tags["git_commit"],
            "pipeline_version": cfg.project.pipeline_version,
        },
    )
    out: dict[str, Any] = {
        "model_name": cfg.registry.model_name,
        "version": str(mv.version),
        "challenger_alias": cfg.registry.challenger_alias,
    }
    if cfg.registry.auto_promote:
        out["promotion"] = registry.promote(cfg, client=client, version=str(mv.version)).to_dict()
    return out
