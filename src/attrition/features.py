"""Union clientes + requerimientos y feature engineering (funciones puras).

La MISMA funcion `build_features` se usa en entrenamiento, batch y API online, lo que
garantiza consistencia train/serving. No hay estado aprendido aqui: todo lo que se
"ajusta" con datos (imputacion, encoding) vive en el Pipeline de sklearn (preprocessing.py).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from attrition.config import DataConfig, FeaturesConfig

# Columnas de requerimientos que usa el feature engineering. DICTAMEN NO esta: es el resultado
# del requerimiento (se conoce despues) y la guia del curso lo excluye de los predictores.
REQ_COLUMNS = [
    "ID_CORRELATIVO",
    "CODMES",
    "TIPO_REQUERIMIENTO2",
    "PRODUCTO_SERVICIO_2",
    "SUBMOTIVO_2",
]
# Columnas de requerimientos prohibidas como predictor (p.ej. en `count_by`). IDs y CODMES se
# excluyen en `build_features`.
EXCLUDED_REQ_COLUMNS = ("DICTAMEN",)
# Features derivadas de DICTAMEN que usaban los modelos registrados antes de excluirlo (v1 en
# produccion). Solo se calculan para puntuar esos modelos (`align_to_model`); nunca para entrenar.
LEGACY_DICTAMEN_CATEGORIES = ("PROCEDE TOTAL", "NO PROCEDE", "PROCEDE PARCIAL")
LEGACY_DICTAMEN_FEATURES = (
    "req_n_dictamen_procede_total",
    "req_n_dictamen_no_procede",
    "req_n_dictamen_procede_parcial",
    "req_n_dictamen_otros",
    "req_n_reclamo_no_procede",
    "req_ratio_reclamo_no_procede",
)
SERIES_STATS = (
    "mean",
    "std",
    "min",
    "max",
    "slope",
    "last_vs_mean",
    "delta",
    "recent_vs_old",
    "n_active",
)


def slugify(value: str) -> str:
    """`PROCEDE TOTAL` -> `procede_total`."""
    return re.sub(r"[^0-9a-z]+", "_", str(value).strip().lower()).strip("_")


def short_name(col: str) -> str:
    """`TIPO_REQUERIMIENTO2` -> `tipo`, `PRODUCTO_SERVICIO_2` -> `producto`."""
    return col.split("_")[0].lower()


def series_columns(prefix: str, window: int) -> list[str]:
    """Columnas `<prefix>_MENOS0 .. <prefix>_MENOS{window-1}` (MENOS0 = mes de referencia)."""
    return [f"{prefix}_MENOS{k}" for k in range(window)]


def required_client_columns(fcfg: FeaturesConfig, dcfg: DataConfig) -> list[str]:
    """Columnas crudas de clientes que el feature engineering necesita."""
    cols = [dcfg.id_col, dcfg.period_col, *fcfg.static_numeric, *fcfg.static_categorical]
    for prefix in fcfg.series_prefixes:
        cols.extend(series_columns(prefix, fcfg.window_months))
    return list(dict.fromkeys(cols))


def yyyymm_to_index(codmes: pd.Series | np.ndarray) -> np.ndarray:
    """yyyymm -> indice mensual absoluto (anio*12 + mes) para calcular diferencias."""
    arr = np.asarray(codmes, dtype="int64")
    return (arr // 100) * 12 + (arr % 100)


def ordinal_from_label(values: pd.Series) -> pd.Series:
    """`Rang_ingreso_06` -> 6.0, `Cero` -> 0.0, nulos -> NaN."""
    s = values.astype("object")
    out = s.map(
        lambda v: (
            np.nan
            if v is None or (isinstance(v, float) and np.isnan(v))
            else (0.0 if str(v).strip().lower() == "cero" else _trailing_int(str(v)))
        )
    )
    return out.astype("float64")


def _trailing_int(text: str) -> float:
    match = re.search(r"(\d+)\s*$", text)
    return float(match.group(1)) if match else np.nan


def series_stats(matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Estadisticos de tendencia por fila.

    `matrix` tiene columnas [MENOS0, MENOS1, ..., MENOS{w-1}] (de mas reciente a mas antiguo).
    La pendiente se calcula en orden cronologico: positiva = la variable crece hacia el presente.
    Tolera NaN (se ignoran por fila).
    """
    y = np.asarray(matrix, dtype="float64")
    n_rows, w = y.shape
    x = np.tile(np.arange(w - 1, -1, -1, dtype="float64"), (n_rows, 1))  # MENOS0 -> x=w-1
    mask = ~np.isnan(y)
    n = mask.sum(axis=1).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        y0 = np.where(mask, y, 0.0)
        mean = y0.sum(axis=1) / n
        xbar = np.where(mask, x, 0.0).sum(axis=1) / n
        dx = np.where(mask, x - xbar[:, None], 0.0)
        dy = np.where(mask, y - mean[:, None], 0.0)
        var_x = (dx**2).sum(axis=1)
        slope = np.where(var_x > 0, (dx * dy).sum(axis=1) / var_x, np.nan)
        std = np.sqrt((dy**2).sum(axis=1) / n)
        half = w // 2
        recent = _nanmean_rows(y[:, :half])
        old = _nanmean_rows(y[:, half:])
    last = y[:, 0]
    oldest = y[:, -1]
    return {
        "mean": mean,
        "std": std,
        "min": np.where(n > 0, np.where(mask, y, np.inf).min(axis=1), np.nan),
        "max": np.where(n > 0, np.where(mask, y, -np.inf).max(axis=1), np.nan),
        "slope": slope,
        "last_vs_mean": (last + 1.0) / (mean + 1.0),
        "delta": last - oldest,
        "recent_vs_old": (recent + 1.0) / (old + 1.0),
        "n_active": (np.where(mask, y, 0.0) > 0).sum(axis=1).astype("float64"),
    }


def _nanmean_rows(block: np.ndarray) -> np.ndarray:
    cnt = (~np.isnan(block)).sum(axis=1)
    total = np.where(np.isnan(block), 0.0, block).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan)


def _fix_inf(values: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(values), values, np.nan)


def client_features(clientes: pd.DataFrame, fcfg: FeaturesConfig, dcfg: DataConfig) -> pd.DataFrame:
    """Features a nivel cliente: estaticas, ordinales y tendencias de series mensuales."""
    missing = [c for c in required_client_columns(fcfg, dcfg) if c not in clientes.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas en clientes: {missing}")
    if clientes[dcfg.id_col].duplicated().any():
        raise ValueError(f"{dcfg.id_col} duplicado en clientes")

    base = clientes.set_index(dcfg.id_col)
    blocks: dict[str, pd.Series | np.ndarray] = {}
    for col in fcfg.static_numeric:
        blocks[col] = pd.to_numeric(base[col], errors="coerce").astype("float64")
    for col in fcfg.static_categorical:
        cat = base[col].astype("object")
        blocks[col] = cat.where(cat.notna(), None)
    for col in fcfg.ordinal_from_categorical:
        blocks[f"{col}_ord"] = ordinal_from_label(base[col])

    w = fcfg.window_months
    series: dict[str, np.ndarray] = {
        p: base[series_columns(p, w)].apply(pd.to_numeric, errors="coerce").to_numpy("float64")
        for p in fcfg.series_prefixes
    }
    for name, components in fcfg.derived_series.items():
        unknown = [c for c in components if c not in series]
        if unknown:
            raise ValueError(f"derived_series.{name} usa prefijos no configurados: {unknown}")
        series[name] = np.sum([series[c] for c in components], axis=0)

    for prefix, matrix in series.items():
        if fcfg.keep_raw_series and prefix in fcfg.series_prefixes:
            for k in range(w):
                blocks[f"{prefix}_MENOS{k}"] = matrix[:, k]
        for stat, values in series_stats(matrix).items():
            blocks[f"{prefix}_{stat}"] = _fix_inf(values)

    out = pd.DataFrame(
        {k: (v.to_numpy() if isinstance(v, pd.Series) else v) for k, v in blocks.items()},
        index=base.index,
    )
    for col in fcfg.static_categorical:
        out[col] = out[col].astype("object")
    return out


def requerimientos_features(
    requerimientos: pd.DataFrame,
    ref_codmes: pd.Series,
    fcfg: FeaturesConfig,
) -> pd.DataFrame:
    """Agrega requerimientos por cliente ANTES de unir con clientes (guia del curso).

    Ventana: el mes de corte (CODMES del cliente) y los `window_months - 1` anteriores
    ([mes0-(w-1), mes0]; con w=6, el mes de corte + 5 previos). Requerimientos fuera de la
    ventana (p.ej. futuros respecto al mes 0) se descartan para evitar fuga de informacion.
    Clientes sin eventos quedan en 0 (salvo `req_months_since_last`, que toma w = "ninguno en la
    ventana"). DICTAMEN no se usa (ver REQ_COLUMNS).

    `ref_codmes`: Serie indexada por ID con el CODMES de referencia de cada cliente.
    """
    w = fcfg.window_months
    rcfg = fcfg.requerimientos
    names = feature_names_requerimientos(fcfg)
    result = pd.DataFrame(0.0, index=ref_codmes.index, columns=names)
    result["req_months_since_last"] = float(w)
    req = _requerimientos_in_window(requerimientos, ref_codmes, w, REQ_COLUMNS)
    if req is None:
        return result

    g = req.groupby("ID_CORRELATIVO")
    agg = pd.DataFrame(index=g.size().index)
    agg["req_n_total"] = g.size().astype("float64")
    agg["req_has_any"] = 1.0
    for col, cats in rcfg.count_by.items():
        values = req[col].astype("object")
        for cat in cats:
            hit = (values == cat).astype("float64")
            agg[f"req_n_{short_name(col)}_{slugify(cat)}"] = hit.groupby(
                req["ID_CORRELATIVO"]
            ).sum()
        others = (~values.isin(cats)).astype("float64")
        agg[f"req_n_{short_name(col)}_otros"] = others.groupby(req["ID_CORRELATIVO"]).sum()
    agg["req_nunique_producto"] = g["PRODUCTO_SERVICIO_2"].nunique().astype("float64")
    agg["req_nunique_submotivo"] = g["SUBMOTIVO_2"].nunique().astype("float64")
    agg["req_months_since_last"] = g["months_back"].min().astype("float64")
    for n in rcfg.recent_months:
        recent = (req["months_back"] < n).astype("float64")
        agg[f"req_n_last_{n}m"] = recent.groupby(req["ID_CORRELATIVO"]).sum()

    result.loc[agg.index, agg.columns] = agg.fillna(0.0).to_numpy()
    return result


def _requerimientos_in_window(
    requerimientos: pd.DataFrame | None,
    ref_codmes: pd.Series,
    window: int,
    required: list[str],
) -> pd.DataFrame | None:
    """Requerimientos de los clientes de `ref_codmes` dentro de la ventana, con `months_back`
    (0 = mes de corte). None si no queda ninguno."""
    if requerimientos is None or requerimientos.empty:
        return None
    missing = [c for c in required if c not in requerimientos.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas en requerimientos: {missing}")
    req = requerimientos[requerimientos["ID_CORRELATIVO"].isin(ref_codmes.index)].copy()
    if req.empty:
        return None
    ref = ref_codmes.reindex(req["ID_CORRELATIVO"]).to_numpy()
    req["months_back"] = yyyymm_to_index(ref) - yyyymm_to_index(req["CODMES"])
    req = req[(req["months_back"] >= 0) & (req["months_back"] < window)]
    return None if req.empty else req


def feature_names_requerimientos(fcfg: FeaturesConfig) -> list[str]:
    """Nombres (orden estable) de las features de requerimientos."""
    excluded = [c for c in fcfg.requerimientos.count_by if c in EXCLUDED_REQ_COLUMNS]
    if excluded:
        raise ValueError(
            f"features.requerimientos.count_by no puede usar {excluded}: es el resultado del "
            "requerimiento (riesgo de fuga) y se excluye de los predictores"
        )
    names = ["req_n_total", "req_has_any"]
    for col, cats in fcfg.requerimientos.count_by.items():
        names += [f"req_n_{short_name(col)}_{slugify(c)}" for c in cats]
        names.append(f"req_n_{short_name(col)}_otros")
    names += [
        "req_nunique_producto",
        "req_nunique_submotivo",
        "req_months_since_last",
    ]
    names += [f"req_n_last_{n}m" for n in fcfg.requerimientos.recent_months]
    return names


def legacy_dictamen_features(
    requerimientos: pd.DataFrame | None,
    ref_codmes: pd.Series,
    fcfg: FeaturesConfig,
) -> pd.DataFrame:
    """Features de DICTAMEN de los modelos registrados ANTES de excluirlo (misma definicion).

    Solo para seguir puntuando esas versiones (v1 en produccion) hasta su reemplazo; los modelos
    nuevos no las ven porque `build_features` no las genera. Sin DICTAMEN en la entrada, el
    requerimiento cuenta como `otros` (igual que un DICTAMEN nulo en la version original).
    """
    w = fcfg.window_months
    result = pd.DataFrame(0.0, index=ref_codmes.index, columns=list(LEGACY_DICTAMEN_FEATURES))
    req = _requerimientos_in_window(
        requerimientos, ref_codmes, w, ["ID_CORRELATIVO", "CODMES", "TIPO_REQUERIMIENTO2"]
    )
    if req is None:
        return result
    ids = req["ID_CORRELATIVO"]
    dictamen = (
        req["DICTAMEN"].astype("object")
        if "DICTAMEN" in req.columns
        else pd.Series(None, index=req.index, dtype="object")
    )
    agg = pd.DataFrame(index=ids.groupby(ids).size().index)  # orden de groupby (alineado)
    for cat in LEGACY_DICTAMEN_CATEGORIES:
        hit = (dictamen == cat).astype("float64")
        agg[f"req_n_dictamen_{slugify(cat)}"] = hit.groupby(ids).sum()
    others = ~dictamen.isin(LEGACY_DICTAMEN_CATEGORIES)
    agg["req_n_dictamen_otros"] = others.astype("float64").groupby(ids).sum()
    is_reclamo = req["TIPO_REQUERIMIENTO2"].astype("object") == "Reclamo"
    reclamo_np = is_reclamo & (dictamen == "NO PROCEDE")
    agg["req_n_reclamo_no_procede"] = reclamo_np.astype("float64").groupby(ids).sum()
    n_reclamo = is_reclamo.astype("float64").groupby(ids).sum().reindex(agg.index)
    agg["req_ratio_reclamo_no_procede"] = (
        agg["req_n_reclamo_no_procede"] / n_reclamo.where(n_reclamo > 0)
    ).fillna(0.0)
    agg = agg.fillna(0.0)
    result.loc[agg.index, agg.columns] = agg.to_numpy()
    return result


def expected_feature_names(model: object) -> list[str] | None:
    """Columnas con las que se entreno el modelo (sklearn `feature_names_in_`), si las expone."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        # CalibratedClassifierCV(FrozenEstimator(pipeline)) / Pipeline: buscar en el estimador base
        for attr in ("estimator", "calibrated_classifiers_"):
            inner = getattr(model, attr, None)
            if isinstance(inner, list) and inner:
                inner = getattr(inner[0], "estimator", None)
            inner = getattr(inner, "estimator", inner)  # FrozenEstimator
            names = getattr(inner, "feature_names_in_", None)
            if names is not None:
                break
    return None if names is None else [str(n) for n in names]


def align_to_model(
    features: pd.DataFrame,
    model: object,
    requerimientos: pd.DataFrame | None,
    ref_codmes: pd.Series,
    fcfg: FeaturesConfig,
) -> pd.DataFrame:
    """Agrega las features legacy de DICTAMEN SOLO si el modelo las espera (versiones previas).

    Permite que el codigo nuevo siga sirviendo la v1 (fijada en config/model.json) hasta que la
    nueva version se promueva por canary. Si al modelo le faltan otras columnas no se inventan:
    sklearn fallara con un error explicito.
    """
    expected = expected_feature_names(model)
    if not expected:
        return features
    missing = [c for c in expected if c not in features.columns]
    legacy = [c for c in missing if c in LEGACY_DICTAMEN_FEATURES]
    if not legacy:
        return features
    extra = legacy_dictamen_features(requerimientos, ref_codmes, fcfg)[legacy]
    out = features.join(extra.reindex(features.index).fillna(0.0))
    # mismo orden de columnas que en el fit (sklearn valida nombres y orden)
    return out[[*expected, *[c for c in out.columns if c not in expected]]]


def build_features(
    clientes: pd.DataFrame,
    requerimientos: pd.DataFrame | None,
    fcfg: FeaturesConfig,
    dcfg: DataConfig,
) -> pd.DataFrame:
    """Une clientes + requerimientos y devuelve la matriz de features indexada por ID.

    Nunca incluye la columna target, el ID ni CODMES como features.
    """
    cli = client_features(clientes, fcfg, dcfg)
    ref = clientes.set_index(dcfg.id_col)[dcfg.period_col].astype("int64")
    req = requerimientos_features(
        requerimientos if requerimientos is not None else pd.DataFrame(), ref, fcfg
    )
    feats = cli.join(req, how="left")
    forbidden = {dcfg.target_col, dcfg.id_col, dcfg.period_col}
    leaked = forbidden.intersection(feats.columns)
    if leaked:
        raise AssertionError(f"Columnas prohibidas en features: {leaked}")
    feats.index.name = dcfg.id_col
    return feats


def split_feature_types(
    features: pd.DataFrame, fcfg: FeaturesConfig
) -> tuple[list[str], list[str]]:
    """(numericas, categoricas) en el orden de columnas del DataFrame."""
    categorical = [c for c in features.columns if c in fcfg.static_categorical]
    numeric = [c for c in features.columns if c not in categorical]
    return numeric, categorical


def get_target(clientes: pd.DataFrame, dcfg: DataConfig) -> pd.Series:
    """Target binario indexado por ID."""
    if dcfg.target_col not in clientes.columns:
        raise ValueError(f"No existe la columna target {dcfg.target_col}")
    y = clientes.set_index(dcfg.id_col)[dcfg.target_col].astype("int64")
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("El target debe ser binario 0/1")
    return y


def model_features(
    clientes: pd.DataFrame,
    requerimientos: pd.DataFrame | None,
    fcfg: FeaturesConfig,
    dcfg: DataConfig,
    model: object,
) -> pd.DataFrame:
    """`build_features` + columnas legacy que el `model` espere (puntuacion: batch, API, drift)."""
    feats = build_features(clientes, requerimientos, fcfg, dcfg)
    ref = clientes.set_index(dcfg.id_col)[dcfg.period_col].astype("int64")
    return align_to_model(feats, model, requerimientos, ref, fcfg)
