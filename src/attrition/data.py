"""Carga de datos crudos (clientes + requerimientos) desde local o S3."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from attrition.config import Settings
from attrition.io import join_uri, read_csv

DATASETS = ("train", "oot")


@dataclass
class RawData:
    """Tablas crudas + trazabilidad (rutas y hashes SHA-256)."""

    clientes: pd.DataFrame
    requerimientos: pd.DataFrame
    period: str
    uris: dict[str, str] = field(default_factory=dict)
    sha256: dict[str, str] = field(default_factory=dict)


def raw_base_uri(cfg: Settings, period: str) -> str:
    """Base `s3://<bucket>/raw/<period>` o `<local_root>/raw/<period>`."""
    if cfg.data.source == "s3":
        return f"s3://{cfg.data.bucket}/{cfg.data.raw_prefix}/{period}"
    return join_uri(cfg.data.local_root, cfg.data.raw_prefix, period)


def raw_uri(cfg: Settings, period: str, filename: str) -> str:
    return join_uri(raw_base_uri(cfg, period), filename)


def normalize_codmes(df: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Aplica `data.codmes_aliases` a la columna CODMES (corrige artefactos de la muestra)."""
    col = cfg.data.period_col
    if col not in df.columns or not cfg.data.codmes_aliases:
        return df
    out = df.copy()
    out[col] = out[col].replace(cfg.data.codmes_aliases)
    return out


def load_raw(cfg: Settings, dataset: str, period: str | None = None) -> RawData:
    """Carga clientes y requerimientos de `train` u `oot` para un periodo dado."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset debe ser uno de {DATASETS}")
    period = period or cfg.data.train_period
    files = cfg.data.files
    names = {
        "clientes": getattr(files, f"{dataset}_clientes"),
        "requerimientos": getattr(files, f"{dataset}_requerimientos"),
    }
    frames: dict[str, pd.DataFrame] = {}
    uris: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for key, fname in names.items():
        uri = raw_uri(cfg, period, fname)
        df, digest = read_csv(uri, region=cfg.aws.region)
        frames[key] = normalize_codmes(df, cfg)
        uris[f"{dataset}_{key}"] = uri
        hashes[f"{dataset}_{key}"] = digest
    return RawData(frames["clientes"], frames["requerimientos"], period, uris, hashes)
