import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from attrition.features import build_features, split_feature_types
from attrition.preprocessing import build_pipeline, build_preprocessor


def test_imputer_fit_only_on_train(cfg):
    train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], "c": ["x", "y", None, "x"]})
    test = pd.DataFrame({"a": [100.0, np.nan], "c": ["x", "x"]})
    pre = build_preprocessor(["a"], ["c"], cfg.preprocessing, scale=False)
    pre.fit(train)
    imputer = pre.named_transformers_["num"].named_steps["imputer"]
    assert imputer.statistics_[0] == 2.0  # mediana de train, no influida por test
    out = pre.transform(test)
    assert out[1, 0] == 2.0


def test_unseen_categories_and_pipeline(cfg, clientes, requerimientos):
    X = build_features(clientes, requerimientos, cfg.features, cfg.data)
    y = clientes.set_index("ID_CORRELATIVO")["ATTRITION"]
    num, cat = split_feature_types(X, cfg.features)
    pipe = build_pipeline(
        build_preprocessor(num, cat, cfg.preprocessing, scale=True),
        LogisticRegression(max_iter=500),
    )
    pipe.fit(X, y)
    new = X.head(3).copy()
    new["RANG_INGRESO"] = "Rang_ingreso_NUEVO"
    new["FLAG_LIMA_PROVINCIA"] = None
    proba = pipe.predict_proba(new)[:, 1]
    assert proba.shape == (3,) and np.all((proba >= 0) & (proba <= 1))


def test_no_min_frequency_uses_ignore(cfg):
    cfg.preprocessing.min_frequency = None
    pre = build_preprocessor(["a"], ["c"], cfg.preprocessing)
    enc = pre.transformers[1][1].named_steps["onehot"]
    assert enc.handle_unknown == "ignore"
