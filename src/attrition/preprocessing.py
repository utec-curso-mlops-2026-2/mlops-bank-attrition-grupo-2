"""Construccion del preprocesamiento (ColumnTransformer) embebido en el Pipeline del modelo.

Todo lo que aprende de los datos (medianas, categorias) se ajusta SOLO con train al hacer
`pipeline.fit(X_train, y_train)` y viaja serializado con el modelo hacia batch/API.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from attrition.config import PreprocessingConfig


def build_preprocessor(
    numeric: list[str],
    categorical: list[str],
    pcfg: PreprocessingConfig,
    scale: bool = False,
) -> ColumnTransformer:
    """Imputacion numerica (+ escalado opcional) y one-hot robusto a categorias no vistas."""
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy=pcfg.numeric_imputer, add_indicator=False))
    ]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=pcfg.categorical_fill_value)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist" if pcfg.min_frequency else "ignore",
                    min_frequency=pcfg.min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", cat_pipe, categorical)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(preprocessor: ColumnTransformer, estimator: object) -> Pipeline:
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])
