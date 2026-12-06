"""Pipeline de entrenamiento: features -> split -> >=3 modelos -> seleccion -> registro -> OOT.

Organizacion en MLflow: 1 run padre por ejecucion y 1 run hijo (nested) por modelo candidato
(+ run de tuning con trials anidados si Optuna esta activo).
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
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from attrition import plots
from attrition.config import ModelSpec, Settings
from attrition.data import load_raw
from attrition.features import build_features, get_target, split_feature_types
from attrition.logging_utils import get_logger
from attrition.metrics import evaluate, score_distribution_stats
from attrition.models import make_estimator
from attrition.monitoring import build_reference, numeric_bin_edges, numeric_proportions
from attrition.preprocessing import build_pipeline, build_preprocessor
from attrition.tracking import base_tags, setup_mlflow
from attrition.tuning import cv_auc_scores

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
class Candidate:
    name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    train_scores: np.ndarray
    test_scores: np.ndarray
    params: dict[str, Any]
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


def split_data(X: pd.DataFrame, y: pd.Series, cfg: Settings) -> tuple[pd.DataFrame, ...]:
    return train_test_split(
        X,
        y,
        test_size=cfg.split.test_size,
        random_state=cfg.project.seed,
        stratify=y if cfg.split.stratify else None,
    )


def prefixed(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def fit_and_evaluate(
    name: str,
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cfg: Settings,
    numeric: list[str],
    categorical: list[str],
    params: dict[str, Any] | None = None,
) -> Candidate:
    """Ajusta preprocesamiento + modelo SOLO con train y evalua en train/CV/test.

    `cv_auc` (StratifiedKFold sobre train) es la metrica de seleccion; las metricas `test_*`
    se reservan para el reporte final y la compuerta del registry.
    """
    params = dict(spec.params if params is None else params)
    pipe = build_pipeline(
        build_preprocessor(numeric, categorical, cfg.preprocessing, scale=spec.scale),
        make_estimator(name, params, cfg.project.seed),
    )
    # CV antes del fit final: cross_val_score clona el pipeline (no toca el test)
    cv_scores = cv_auc_scores(cfg, pipe, X_train, y_train)
    pipe.fit(X_train, y_train)
    s_train = pipe.predict_proba(X_train)[:, 1]
    s_test = pipe.predict_proba(X_test)[:, 1]
    ev = cfg.evaluation
    m_train = evaluate(y_train.to_numpy(), s_train, ev.threshold, ev.lift_percentiles)
    m_test = evaluate(y_test.to_numpy(), s_test, ev.threshold, ev.lift_percentiles)
    metrics = {**prefixed(m_train, "train"), **prefixed(m_test, "test")}
    metrics["cv_auc"] = float(np.mean(cv_scores))
    metrics["cv_auc_std"] = float(np.std(cv_scores))
    # gap para seleccion (solo train) y gap train-test para la compuerta del registry
    metrics["overfit_gap_cv_auc"] = metrics["train_auc"] - metrics["cv_auc"]
    metrics["overfit_gap_auc"] = metrics["train_auc"] - metrics["test_auc"]
    return Candidate(name, pipe, metrics, s_train, s_test, params)


def select_best(candidates: list[Candidate], metric: str, max_gap: float) -> tuple[Candidate, str]:
    """Criterio explicito: max `cv_<metric>` (CV sobre train) entre los que cumplen
    `overfit_gap_cv_auc` = train_auc - cv_auc <= max_gap.

    El test NO participa en la seleccion (evita sesgo de seleccion): solo se usa para reportar
    y para la compuerta del registry. Si ninguno cumple el gap, se elige el de mejor metrica.
    """
    if not candidates:
        raise ValueError("No hay modelos candidatos")
    key = f"cv_{metric}"
    eligible = [c for c in candidates if c.metrics["overfit_gap_cv_auc"] <= max_gap]
    pool, note = (eligible, "cumple gap") if eligible else (candidates, "ninguno cumple gap")
    best = max(pool, key=lambda c: c.metrics[key])
    reason = (
        f"max {key} con overfit_gap_cv_auc <= {max_gap} ({note}): "
        f"{best.name}={best.metrics[key]:.4f}"
    )
    return best, reason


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
def _log_candidate(
    cand: Candidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cfg: Settings,
    tags: dict[str, str],
    reference: dict[str, Any],
) -> None:
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    mlflow.set_tags({**tags, "model_type": cand.name, "pipeline_step": "candidate"})
    mlflow.log_params({f"hp_{k}": v for k, v in cand.params.items()})
    mlflow.log_metrics(cand.metrics)
    thr = cfg.evaluation.threshold
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        y_te = y_test.to_numpy()
        plots.plot_roc(y_te, cand.test_scores, d / "roc_curve.png", f"ROC test - {cand.name}")
        plots.plot_ks(y_te, cand.test_scores, d / "ks_plot.png", f"KS test - {cand.name}")
        plots.plot_gain_lift(y_te, cand.test_scores, d / "gain_lift.png", cand.name)
        plots.plot_confusion(y_te, cand.test_scores, thr, d / "confusion_matrix.png")
        imp = feature_importance(cand.pipeline, X_test, y_test, cfg.project.seed)
        plots.plot_feature_importance(imp, d / "feature_importance.png")
        imp.sort_values(ascending=False).to_csv(d / "feature_importance.csv", header=["importance"])
        (d / "metrics.json").write_text(json.dumps(cand.metrics, indent=2))
        mlflow.log_artifacts(str(d), artifact_path="evaluation")
    # La referencia de drift viaja con el run del modelo (incluye distribucion de score train)
    mlflow.log_dict(
        with_score_reference(reference, cand.train_scores, cfg), "monitoring/drift_reference.json"
    )

    example = X_train.head(5)
    signature = infer_signature(example, cand.pipeline.predict_proba(example)[:, 1])
    info = mlflow.sklearn.log_model(
        cand.pipeline,
        name="model",
        signature=signature,
        input_example=example,
        pip_requirements=pip_requirements(),
        serialization_format=cfg.mlflow.serialization_format,
    )
    cand.model_uri = info.model_uri


def run_training(cfg: Settings, tune: bool | None = None, register: bool = True) -> dict[str, Any]:
    """Ejecuta el pipeline completo de entrenamiento y devuelve un resumen serializable."""
    import mlflow
    import mlflow.sklearn

    setup_mlflow(cfg)
    raw = load_raw(cfg, "train", cfg.data.train_period)
    X = training_features(cfg, raw)
    y = get_target(raw.clientes, cfg.data).loc[X.index]
    numeric, categorical = split_feature_types(X, cfg.features)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)
    dver = data_version(raw.period, raw.sha256)
    tags = base_tags(cfg, dver, data_period=raw.period)
    do_tune = cfg.tuning.enabled if tune is None else tune
    log.info(
        "inicio entrenamiento",
        extra={"rows": len(X), "n_features": X.shape[1], "data_version": dver, "tuning": do_tune},
    )

    reference = build_reference(X_train, categorical, None, cfg.monitoring.numeric_bins)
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
                "test_size": cfg.split.test_size,
                "n_rows": len(X),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "n_features": X.shape[1],
                "n_numeric": len(numeric),
                "n_categorical": len(categorical),
                "target_rate": round(float(y.mean()), 6),
                "data_period": raw.period,
                "data_source": cfg.data.source,
                "data_version": dver,
                "selection_metric": cfg.selection.metric,
                "selection_max_overfit_gap": cfg.selection.max_overfit_gap,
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
                cand = fit_and_evaluate(
                    name, spec, X_train, y_train, X_test, y_test, cfg, numeric, categorical
                )
                cand.run_id = child.info.run_id
                _log_candidate(cand, X_train, y_train, X_test, y_test, cfg, tags, reference)
                candidates.append(cand)
                log.info(
                    "modelo evaluado",
                    extra={
                        "model": name,
                        **{
                            k: round(v, 4)
                            for k, v in cand.metrics.items()
                            if k
                            in ("train_auc", "cv_auc", "test_auc", "test_ks", "test_lift_top10")
                        },
                    },
                )

        tuning_summary = None
        if do_tune:
            from attrition.tuning import run_optuna

            base_name = cfg.tuning.model
            with mlflow.start_run(run_name=f"optuna-{base_name}", nested=True):
                mlflow.set_tags({**tags, "pipeline_step": "tuning"})
                tuning_summary = run_optuna(cfg, X_train, y_train, numeric, categorical)
            tuned_name = f"{base_name}_optuna"
            with mlflow.start_run(run_name=tuned_name, nested=True) as child:
                cand = fit_and_evaluate(
                    tuned_name,
                    cfg.models[base_name],
                    X_train,
                    y_train,
                    X_test,
                    y_test,
                    cfg,
                    numeric,
                    categorical,
                    params=tuning_summary["best_params"],
                )
                cand.run_id = child.info.run_id
                baseline = next((c for c in candidates if c.name == base_name), None)
                if baseline is not None:
                    # mejora medida con CV sobre train (el test no guia decisiones)
                    delta = cand.metrics["cv_auc"] - baseline.metrics["cv_auc"]
                    cand.metrics["tuning_improvement_cv_auc"] = delta
                _log_candidate(cand, X_train, y_train, X_test, y_test, cfg, tags, reference)
                candidates.append(cand)

        best, reason = select_best(candidates, cfg.selection.metric, cfg.selection.max_overfit_gap)
        mlflow.set_tags({"best_model": best.name, "selection_reason": reason})
        mlflow.log_metrics({f"best_{k}": v for k, v in best.metrics.items()})
        comparison = pd.DataFrame([{"model": c.name, **c.metrics} for c in candidates])
        mlflow.log_table(comparison, "selection/model_comparison.json")

        # Scoring OOT (sin target): estadisticas de distribucion del score
        oot = load_raw(cfg, "oot", cfg.data.train_period)
        X_oot = build_features(oot.clientes, oot.requerimientos, cfg.features, cfg.data)
        s_oot = best.pipeline.predict_proba(X_oot)[:, 1]
        oot_stats = score_distribution_stats(s_oot, "oot_score_")
        mlflow.log_metrics(oot_stats)
        mlflow.log_metrics(score_distribution_stats(best.test_scores, "test_score_"))
        for key, uri in oot.uris.items():
            mlflow.log_param(f"data_sha256_{key}", oot.sha256[key])
            mlflow.log_param(f"data_uri_{key}", uri)
        with tempfile.TemporaryDirectory() as tmp:
            plots.plot_score_hist(
                {"train": best.train_scores, "test": best.test_scores, "oot": s_oot},
                Path(tmp) / "score_distribution.png",
            )
            mlflow.log_artifact(str(Path(tmp) / "score_distribution.png"), "selection")

        registration: dict[str, Any] = {}
        if register:
            registration = _register_and_promote(cfg, best, tags, dver)

        summary = {
            "parent_run_id": parent.info.run_id,
            "experiment": cfg.mlflow.experiment_name,
            "data_version": dver,
            "data_period": raw.period,
            "n_rows": len(X),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": int(X.shape[1]),
            "target_rate": float(y.mean()),
            "best_model": best.name,
            "selection_reason": reason,
            "models": {
                c.name: {k: round(float(v), 6) for k, v in c.metrics.items()} for c in candidates
            },
            "child_run_ids": {c.name: c.run_id for c in candidates},
            "oot_score_stats": {k: round(v, 6) for k, v in oot_stats.items()},
            "tuning": tuning_summary,
            "registry": registration,
        }
        mlflow.log_dict(summary, "selection/train_summary.json")
    mlflow.sklearn.autolog(disable=True)
    return summary


def _register_and_promote(
    cfg: Settings, best: Candidate, tags: dict[str, str], dver: str
) -> dict[str, Any]:
    from attrition import registry

    client = registry.get_client(cfg)
    mv = registry.register_version(
        client,
        cfg,
        best.model_uri,
        best.run_id,
        best.metrics,
        tags={
            "model_type": best.name,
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
