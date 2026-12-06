"""Busqueda de hiperparametros con Optuna (bonus), registrada como nested runs en MLflow."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from attrition.config import Settings
from attrition.logging_utils import get_logger
from attrition.models import make_estimator
from attrition.preprocessing import build_pipeline, build_preprocessor

log = get_logger(__name__)


def suggest_params(trial: Any, space: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Traduce el `search_space` del config a llamadas `trial.suggest_*`."""
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif kind == "int":
            params[name] = trial.suggest_int(
                name, spec["low"], spec["high"], log=spec.get("log", False)
            )
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Tipo de hiperparametro no soportado: {kind}")
    return params


def cv_auc_scores(cfg: Settings, pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """AUC por fold con StratifiedKFold SOLO sobre train (mismos folds/semilla que Optuna).

    Lo usan el tuning y la seleccion del mejor modelo: el test nunca participa en decisiones.
    """
    cv = StratifiedKFold(cfg.tuning.cv_folds, shuffle=True, random_state=cfg.project.seed)
    return cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")


def cv_auc(
    cfg: Settings,
    model_name: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    numeric: list[str],
    categorical: list[str],
) -> float:
    spec = cfg.models[model_name.removesuffix("_optuna")]
    pipe = build_pipeline(
        build_preprocessor(numeric, categorical, cfg.preprocessing, scale=spec.scale),
        make_estimator(model_name, params, cfg.project.seed),
    )
    return float(np.mean(cv_auc_scores(cfg, pipe, X, y)))


def run_optuna(
    cfg: Settings, X: pd.DataFrame, y: pd.Series, numeric: list[str], categorical: list[str]
) -> dict[str, Any]:
    """Optimiza AUC por CV SOLO sobre train. Cada trial = nested run. Devuelve resumen."""
    import mlflow
    import optuna

    tcfg = cfg.tuning
    base_spec = cfg.models[tcfg.model]
    base_params = dict(base_spec.params)
    baseline = cv_auc(cfg, tcfg.model, base_params, X, y, numeric, categorical)
    mlflow.log_metric("baseline_cv_auc", baseline)

    def objective(trial: Any) -> float:
        params = {**base_params, **suggest_params(trial, tcfg.search_space)}
        with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
            mlflow.set_tag("pipeline_step", "tuning_trial")
            mlflow.log_params({k: v for k, v in params.items()})
            score = cv_auc(cfg, tcfg.model, params, X, y, numeric, categorical)
            mlflow.log_metric("cv_auc", score)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.project.seed)
    )
    study.optimize(objective, n_trials=tcfg.n_trials, timeout=tcfg.timeout_seconds)
    best_params = {**base_params, **study.best_params}
    result = {
        "baseline_cv_auc": baseline,
        "best_cv_auc": float(study.best_value),
        "cv_auc_improvement": float(study.best_value - baseline),
        "n_trials": len(study.trials),
        "best_params": best_params,
    }
    mlflow.log_metrics({k: result[k] for k in ("best_cv_auc", "cv_auc_improvement")})
    mlflow.log_dict(result, "tuning/optuna_result.json")
    log.info("optuna finalizado", extra={k: v for k, v in result.items() if k != "best_params"})
    return result
