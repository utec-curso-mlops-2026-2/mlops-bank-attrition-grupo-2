"""Zoo de modelos instanciado desde la configuracion."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from attrition.logging_utils import get_logger

log = get_logger(__name__)


def _lightgbm(params: dict[str, Any], seed: int) -> Any:
    try:
        from lightgbm import LGBMClassifier
    except (ImportError, OSError) as exc:  # p.ej. libomp ausente en macOS
        log.warning("LightGBM no disponible, se usa HistGradientBoosting", extra={"err": str(exc)})
        return HistGradientBoostingClassifier(random_state=seed)
    return LGBMClassifier(random_state=seed, **params)


MODEL_FACTORIES: dict[str, Callable[[dict[str, Any], int], Any]] = {
    "logistic_regression": lambda p, s: LogisticRegression(random_state=s, **p),
    "random_forest": lambda p, s: RandomForestClassifier(random_state=s, **p),
    "hist_gradient_boosting": lambda p, s: HistGradientBoostingClassifier(random_state=s, **p),
    "lightgbm": _lightgbm,
}


def make_estimator(name: str, params: dict[str, Any], seed: int) -> Any:
    """Crea el estimador `name` con hiperparametros `params` y semilla fija."""
    # Las variantes tuneadas (`lightgbm_optuna`) reutilizan la fabrica base.
    base = name.removesuffix("_optuna")
    if base not in MODEL_FACTORIES:
        raise ValueError(f"Modelo no soportado: {name}. Opciones: {sorted(MODEL_FACTORIES)}")
    return MODEL_FACTORIES[base](dict(params), seed)
