"""Fixtures sinteticas (sin CSV reales, sin red, sin AWS)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from attrition.config import Settings, load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "config.yaml"

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

SERIES = {
    "SDO_ACTIVO": "amount",
    "FLG_SEGURO": "flag",
    "NRO_ACCES_CANAL1": "count",
    "NRO_ACCES_CANAL2": "count",
    "NRO_ACCES_CANAL3": "count",
    "NRO_ENTID_SSFF": "count",
    "FLG_SDO_OTSSFF": "flag",
}


def make_clientes(
    n: int = 300, seed: int = 0, codmes: int = 202408, with_target: bool = True, id_start: int = 1
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "ID_CORRELATIVO": np.arange(id_start, id_start + n),
            "CODMES": codmes,
            "FLG_BANCARIZADO": rng.integers(0, 2, n),
            "RANG_INGRESO": rng.choice([f"Rang_ingreso_0{i}" for i in range(1, 8)], n).astype(
                object
            ),
            "FLAG_LIMA_PROVINCIA": rng.choice(["Lima", "Provincia"], n).astype(object),
            "EDAD": rng.integers(18, 80, n).astype(float),
            "ANTIGUEDAD": rng.integers(0, 20, n).astype(float),
            "RANG_SDO_PASIVO_MENOS0": rng.choice(
                ["Cero", "Rango_SDO_01", "Rango_SDO_02", "Rango_SDO_05"], n
            ).astype(object),
            "RANG_NRO_PRODUCTOS_MENOS0": rng.choice(["Rango_01", "Rango_02", "Rango_03"], n).astype(
                object
            ),
            "FLG_NOMINA": rng.integers(0, 2, n),
        }
    )
    for prefix, kind in SERIES.items():
        for k in range(6):
            if kind == "amount":
                vals = rng.exponential(1000, n).round(0)
            elif kind == "flag":
                vals = rng.integers(0, 2, n)
            else:
                vals = rng.poisson(2, n)
            df[f"{prefix}_MENOS{k}"] = vals
    # nulos como en los datos reales
    for col in ("RANG_INGRESO", "FLAG_LIMA_PROVINCIA", "EDAD", "ANTIGUEDAD"):
        df.loc[rng.random(n) < 0.05, col] = None
    if with_target:
        logit = (
            -1.5
            - 0.6 * df["FLG_NOMINA"]
            + 0.05 * (df["ANTIGUEDAD"].fillna(5) < 2)
            - 0.3 * df["NRO_ACCES_CANAL3_MENOS0"]
            + 0.4 * df["FLG_BANCARIZADO"]
        )
        df["ATTRITION"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def make_requerimientos(ids: np.ndarray, seed: int = 0, ref_codmes: int = 202408) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = [202403, 202404, 202405, 202406, 202407, 202408]
    rows = []
    for cid in ids:
        for _ in range(rng.poisson(0.8)):
            rows.append(
                {
                    "ID_CORRELATIVO": int(cid),
                    "TIPO_REQUERIMIENTO2": rng.choice(["Reclamo", "Solicitud"]),
                    "DICTAMEN": rng.choice(["PROCEDE TOTAL", "NO PROCEDE", "PROCEDE PARCIAL"]),
                    "CODMES": int(rng.choice(months)),
                    "PRODUCTO_SERVICIO_2": rng.choice(
                        ["Producto 20", "Producto 07", "Producto 99"]
                    ),
                    "SUBMOTIVO_2": rng.choice(["Submotivo 1", "Submotivo 2"]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "ID_CORRELATIVO",
            "TIPO_REQUERIMIENTO2",
            "DICTAMEN",
            "CODMES",
            "PRODUCTO_SERVICIO_2",
            "SUBMOTIVO_2",
        ],
    )


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for var in (
        "MLFLOW_TRACKING_URI",
        "DATA_BUCKET",
        "DATA_SOURCE",
        "MODEL_NAME",
        "MODEL_ALIAS",
        "MODEL_VERSION",
        "MLFLOW_EXPERIMENT_NAME",
        "SCORING_OUTPUT",
        "ATTRITION_CONFIG",
        "CLOUDWATCH_METRICS_ENABLED",
        "CLOUDWATCH_NAMESPACE",
        "FEATURE_STORE_ENABLED",
        "FEATURE_GROUP_NAME",
        "FEATURE_STORE_ROLE_ARN",
        "TRAIN_PERIOD",
    ):
        monkeypatch.delenv(var, raising=False)
    return load_config(CONFIG_PATH)


@pytest.fixture
def clientes() -> pd.DataFrame:
    return make_clientes()


@pytest.fixture
def requerimientos(clientes: pd.DataFrame) -> pd.DataFrame:
    return make_requerimientos(clientes["ID_CORRELATIVO"].to_numpy())


@pytest.fixture
def local_project(tmp_path: Path, cfg: Settings) -> Settings:
    return build_local_project(tmp_path, cfg)


def build_local_project(tmp_path: Path, cfg: Settings) -> Settings:
    """Config apuntando a un arbol de datos sintetico + MLflow sqlite en tmp_path."""
    period = cfg.data.train_period
    raw = tmp_path / "data" / "raw" / period
    raw.mkdir(parents=True)
    tr = make_clientes(600, seed=1)
    tr.loc[:, "CODMES"] = 201208  # artefacto real de la muestra (alias -> 202408)
    oot = make_clientes(200, seed=2, with_target=False, id_start=10_000)
    tr.to_csv(raw / cfg.data.files.train_clientes, index=False)
    make_requerimientos(tr["ID_CORRELATIVO"].to_numpy(), 1).to_csv(
        raw / cfg.data.files.train_requerimientos, index=False
    )
    oot.to_csv(raw / cfg.data.files.oot_clientes, index=False)
    make_requerimientos(oot["ID_CORRELATIVO"].to_numpy(), 2).to_csv(
        raw / cfg.data.files.oot_requerimientos, index=False
    )

    cfg.data.local_root = str(tmp_path / "data")
    cfg.scoring.local_root = str(tmp_path / "outputs")
    cfg.mlflow.tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg.mlflow.artifact_location = (tmp_path / "mlartifacts").as_uri()
    cfg.mlflow.experiment_name = "test-attrition"
    # modelos chicos y rapidos
    cfg.models["random_forest"].params.update(n_estimators=20, n_jobs=1)
    cfg.models["lightgbm"].params.update(n_estimators=30, n_jobs=1, min_child_samples=10)
    cfg.models["hist_gradient_boosting"].params.update(max_iter=30)
    cfg.registry.gate.auc_min = 0.0
    cfg.registry.gate.ks_min = 0.0
    cfg.registry.gate.max_overfit_gap = 1.0
    cfg.registry.gate.max_ece = None  # muestra sintetica chica: ECE ruidoso
    cfg.selection.max_overfit_gap = 1.0
    cfg.tuning.n_trials = 2
    cfg.tuning.cv_folds = 2
    cfg.tuning.search_space = {"num_leaves": {"type": "int", "low": 4, "high": 8}}
    return cfg
