import numpy as np
import pandas as pd
import pytest

from attrition.data import normalize_codmes
from attrition.features import (
    build_features,
    feature_names_requerimientos,
    get_target,
    ordinal_from_label,
    requerimientos_features,
    required_client_columns,
    series_stats,
    slugify,
    split_feature_types,
    yyyymm_to_index,
)

from .conftest import make_clientes


def test_series_stats_trend_known_values():
    # columnas MENOS0..MENOS5 ; crece hacia el presente: MENOS5=0 ... MENOS0=5
    m = np.array([[5, 4, 3, 2, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=float)
    st = series_stats(m)
    assert st["slope"][0] == pytest.approx(1.0)
    assert st["slope"][1] == pytest.approx(0.0)
    assert st["mean"][0] == pytest.approx(2.5)
    assert st["delta"][0] == pytest.approx(5.0)
    assert st["last_vs_mean"][0] == pytest.approx(6 / 3.5)
    assert st["recent_vs_old"][1] == pytest.approx(1.0)
    assert st["n_active"][0] == 5
    assert st["min"][0] == 0 and st["max"][0] == 5


def test_series_stats_handles_nan_rows():
    m = np.array([[np.nan] * 6, [2, np.nan, 2, 2, 2, 2]], dtype=float)
    st = series_stats(m)
    assert np.isnan(st["mean"][0]) and np.isnan(st["min"][0])
    assert st["mean"][1] == pytest.approx(2.0)
    assert st["slope"][1] == pytest.approx(0.0)


def test_ordinal_and_slug():
    s = pd.Series(["Rang_ingreso_06", "Cero", None, "Rango_SDO_11", "raro"])
    out = ordinal_from_label(s)
    assert out.iloc[0] == 6 and out.iloc[1] == 0 and np.isnan(out.iloc[2])
    assert out.iloc[3] == 11 and np.isnan(out.iloc[4])
    assert slugify("PROCEDE TOTAL") == "procede_total"


def test_yyyymm_index_diff():
    assert yyyymm_to_index([202408])[0] - yyyymm_to_index([202403])[0] == 5
    assert yyyymm_to_index([202401])[0] - yyyymm_to_index([202312])[0] == 1


def test_requerimientos_aggregation_and_window(cfg):
    ref = pd.Series([202408, 202408], index=pd.Index([1, 2], name="ID_CORRELATIVO"))
    req = pd.DataFrame(
        {
            "ID_CORRELATIVO": [1, 1, 1, 1, 99],
            "CODMES": [202408, 202406, 202301, 202409, 202408],  # 202301 fuera, 202409 futuro
            "TIPO_REQUERIMIENTO2": ["Reclamo", "Solicitud", "Reclamo", "Reclamo", "Reclamo"],
            "DICTAMEN": ["NO PROCEDE", "PROCEDE TOTAL", "NO PROCEDE", "NO PROCEDE", None],
            "PRODUCTO_SERVICIO_2": [
                "Producto 20",
                "Producto 99",
                "Producto 20",
                "Producto 20",
                "x",
            ],
            "SUBMOTIVO_2": ["S1", "S2", "S1", "S1", "S1"],
        }
    )
    out = requerimientos_features(req, ref, cfg.features)
    assert list(out.columns) == feature_names_requerimientos(cfg.features)
    r1, r2 = out.loc[1], out.loc[2]
    assert r1["req_n_total"] == 2
    assert r1["req_n_tipo_reclamo"] == 1 and r1["req_n_tipo_solicitud"] == 1
    assert r1["req_n_producto_producto_20"] == 1 and r1["req_n_producto_otros"] == 1
    assert r1["req_n_reclamo_no_procede"] == 1
    assert r1["req_months_since_last"] == 0
    assert r1["req_n_last_1m"] == 1 and r1["req_n_last_3m"] == 2
    assert r1["req_ratio_reclamo_no_procede"] == 1.0
    # cliente sin requerimientos
    assert r2["req_n_total"] == 0 and r2["req_has_any"] == 0
    assert r2["req_months_since_last"] == cfg.features.window_months


def test_requerimientos_empty(cfg):
    ref = pd.Series([202408], index=pd.Index([7], name="ID_CORRELATIVO"))
    out = requerimientos_features(pd.DataFrame(), ref, cfg.features)
    assert out.loc[7, "req_n_total"] == 0


def test_build_features_no_leakage_and_types(cfg, clientes, requerimientos):
    X = build_features(clientes, requerimientos, cfg.features, cfg.data)
    assert len(X) == len(clientes)
    for forbidden in ("ATTRITION", "ID_CORRELATIVO", "CODMES"):
        assert forbidden not in X.columns
    assert X.index.name == "ID_CORRELATIVO"
    num, cat = split_feature_types(X, cfg.features)
    assert set(cat) == set(cfg.features.static_categorical)
    assert all(X[c].dtype == "float64" for c in num)
    assert "NRO_ACCES_TOTAL_slope" in X.columns and "SDO_ACTIVO_last_vs_mean" in X.columns
    # misma entrada => misma salida (funcion pura)
    X2 = build_features(clientes, requerimientos, cfg.features, cfg.data)
    pd.testing.assert_frame_equal(X, X2)


def test_build_features_single_row_matches_batch(cfg, clientes, requerimientos):
    """Consistencia train/serving: una fila sola produce los mismos valores que en batch."""
    X = build_features(clientes, requerimientos, cfg.features, cfg.data)
    cid = int(requerimientos["ID_CORRELATIVO"].iloc[0])
    one = build_features(
        clientes[clientes.ID_CORRELATIVO == cid],
        requerimientos[requerimientos.ID_CORRELATIVO == cid],
        cfg.features,
        cfg.data,
    )
    pd.testing.assert_series_equal(X.loc[cid], one.loc[cid], check_names=False)


def test_build_features_missing_columns(cfg, clientes):
    with pytest.raises(ValueError, match="Faltan columnas"):
        build_features(clientes.drop(columns=["EDAD"]), None, cfg.features, cfg.data)
    bad_req = pd.DataFrame({"ID_CORRELATIVO": [1], "CODMES": [202408]})
    with pytest.raises(ValueError, match="requerimientos"):
        build_features(clientes, bad_req, cfg.features, cfg.data)


def test_duplicated_ids_rejected(cfg):
    df = make_clientes(5)
    df = pd.concat([df, df.head(1)])
    with pytest.raises(ValueError, match="duplicado"):
        build_features(df, None, cfg.features, cfg.data)


def test_target_and_codmes_alias(cfg):
    df = make_clientes(20)
    df["CODMES"] = 201208
    assert (normalize_codmes(df, cfg)["CODMES"] == 202408).all()
    y = get_target(df, cfg.data)
    assert set(y.unique()) <= {0, 1}
    with pytest.raises(ValueError):
        get_target(df.drop(columns="ATTRITION"), cfg.data)
    df["ATTRITION"] = 3
    with pytest.raises(ValueError):
        get_target(df, cfg.data)


def test_required_columns_list(cfg):
    cols = required_client_columns(cfg.features, cfg.data)
    assert "SDO_ACTIVO_MENOS5" in cols and "ATTRITION" not in cols


def test_derived_series_unknown_prefix(cfg, clientes):
    cfg.features.derived_series = {"X": ["NO_EXISTE"]}
    with pytest.raises(ValueError, match="derived_series"):
        build_features(clientes, None, cfg.features, cfg.data)
