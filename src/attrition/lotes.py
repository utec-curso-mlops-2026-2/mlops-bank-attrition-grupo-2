"""Preparacion de los lotes mensuales entregados en Excel (guia de drift del integrador).

Cada lote (`Lote_<n>_*.xlsx`) trae tres hojas:

- `Clientes`: 1.200 clientes por CODMES, mismas 52 columnas que `oot_clientes_sample.csv`.
- `Requerimientos`: eventos de esos clientes (CODMES del mes de corte y los 5 anteriores).
- `Etiquetas`: ID_CORRELATIVO, CODMES, ATTRITION, FECHA_DISPONIBLE (fin de mes + 2 meses).

`prepare_lotes` los convierte al formato que ya consume el pipeline, un periodo por carpeta:

    <root>/raw/<yyyymm>/oot_clientes_sample.csv
    <root>/raw/<yyyymm>/oot_requerimientos_sample.csv
    <root>/labels/<yyyymm>/etiquetas.csv

Es idempotente: si el archivo ya existe con el mismo contenido no se reescribe; si existe con
otro contenido falla salvo `force=True` (protege, p.ej., los CSV originales de `raw/202408`).
"""

from __future__ import annotations

import io as _io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from attrition.config import Settings
from attrition.features import REQ_COLUMNS, required_client_columns, yyyymm_to_index
from attrition.logging_utils import get_logger

log = get_logger(__name__)

SHEET_CLIENTES = "Clientes"
SHEET_REQUERIMIENTOS = "Requerimientos"
SHEET_ETIQUETAS = "Etiquetas"
LABEL_COLUMNS = ["ID_CORRELATIVO", "CODMES", "ATTRITION", "FECHA_DISPONIBLE"]
PROVINCIA = "Provincia"


class LoteSchemaError(ValueError):
    """El Excel no cumple el esquema esperado (hojas o columnas faltantes, duplicados...)."""


@dataclass
class PeriodSummary:
    period: str
    lote: str
    n_clientes: int
    n_requerimientos: int
    pct_provincia: float | None
    canal2_mean: float
    n_etiquetas: int
    tasa_fuga: float | None
    fecha_disponible: str | None
    archivos: dict[str, str]


def read_lote(path: str | Path) -> dict[str, pd.DataFrame]:
    """Lee las tres hojas del lote (requiere openpyxl)."""
    sheets = pd.read_excel(
        path, sheet_name=[SHEET_CLIENTES, SHEET_REQUERIMIENTOS, SHEET_ETIQUETAS], engine="openpyxl"
    )
    return dict(sheets)


def validate_lote(sheets: dict[str, pd.DataFrame], cfg: Settings, name: str = "lote") -> None:
    """Valida columnas requeridas, CODMES y unicidad (ID, CODMES). Lanza LoteSchemaError."""
    dcfg = cfg.data
    errors: list[str] = []
    expected = {
        SHEET_CLIENTES: required_client_columns(cfg.features, dcfg),
        SHEET_REQUERIMIENTOS: REQ_COLUMNS,
        SHEET_ETIQUETAS: LABEL_COLUMNS,
    }
    for sheet, cols in expected.items():
        df = sheets.get(sheet)
        if df is None:
            errors.append(f"falta la hoja {sheet}")
            continue
        missing = [c for c in cols if c not in df.columns]
        if missing:
            errors.append(f"{sheet}: faltan columnas {missing}")
            continue
        codmes = pd.to_numeric(df[dcfg.period_col], errors="coerce")
        if codmes.isna().any() or not codmes.between(190001, 299912).all():
            errors.append(f"{sheet}: CODMES invalido (formato yyyymm)")
    if not errors:
        cli, lab = sheets[SHEET_CLIENTES], sheets[SHEET_ETIQUETAS]
        key = [dcfg.id_col, dcfg.period_col]
        if cli.duplicated(key).any():
            errors.append(f"{SHEET_CLIENTES}: (ID, CODMES) duplicado")
        if lab.duplicated(key).any():
            errors.append(f"{SHEET_ETIQUETAS}: (ID, CODMES) duplicado")
        if not set(pd.to_numeric(lab[dcfg.target_col]).dropna().unique()).issubset({0, 1}):
            errors.append(f"{SHEET_ETIQUETAS}: {dcfg.target_col} debe ser 0/1")
        extra = [c for c in lab.columns if c not in LABEL_COLUMNS]
        if extra:
            log.warning("columnas extra en Etiquetas (se ignoran)", extra={"cols": extra})
    if errors:
        raise LoteSchemaError(f"{name}: " + "; ".join(errors))


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = _io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _write_if_changed(data: bytes, path: Path, force: bool) -> str:
    """Escribe solo si cambia. Devuelve 'creado' | 'sin cambios' | 'reemplazado'."""
    if path.exists():
        if path.read_bytes() == data:
            return "sin cambios"
        if not force:
            raise FileExistsError(
                f"{path} ya existe con otro contenido (usar --force para reemplazarlo)"
            )
        path.write_bytes(data)
        return "reemplazado"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return "creado"


def pct_provincia(clientes: pd.DataFrame) -> float | None:
    """% de clientes de provincia sobre los que tienen dato (FLAG_LIMA_PROVINCIA no nulo)."""
    s = clientes["FLAG_LIMA_PROVINCIA"].dropna().astype(str)
    return float((s == PROVINCIA).mean()) if len(s) else None


def split_period(
    sheets: dict[str, pd.DataFrame], period: int, cfg: Settings
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(clientes, requerimientos, etiquetas) de un CODMES.

    Requerimientos: solo los clientes del periodo y CODMES dentro de la ventana de features
    [mes0 - (w-1), mes0] (el mes de corte y los 5 anteriores, igual que la guia). Lo de fuera
    lo descartaria `build_features` de todos modos; filtrarlo aqui evita guardar eventos futuros.
    """
    dcfg = cfg.data
    id_col, per = dcfg.id_col, dcfg.period_col
    cli = sheets[SHEET_CLIENTES]
    cli = cli[cli[per].astype("int64") == period].reset_index(drop=True)
    req = sheets[SHEET_REQUERIMIENTOS]
    months_back = yyyymm_to_index(np.full(len(req), period)) - yyyymm_to_index(req[per])
    in_window = (months_back >= 0) & (months_back < cfg.features.window_months)
    req = req[req[id_col].isin(cli[id_col]) & in_window][REQ_COLUMNS].reset_index(drop=True)
    lab = sheets[SHEET_ETIQUETAS]
    lab = lab[lab[per].astype("int64") == period][LABEL_COLUMNS].reset_index(drop=True)
    lab["FECHA_DISPONIBLE"] = pd.to_datetime(lab["FECHA_DISPONIBLE"]).dt.strftime("%Y-%m-%d")
    lab[dcfg.target_col] = lab[dcfg.target_col].astype("int64")
    return cli, req, lab


def prepare_lotes(
    cfg: Settings,
    paths: list[str | Path],
    root: str | Path | None = None,
    force: bool = False,
) -> list[PeriodSummary]:
    """Convierte los lotes Excel a `raw/<p>/oot_*.csv` + `labels/<p>/etiquetas.csv`."""
    root = Path(root or cfg.data.local_root)
    dcfg = cfg.data
    seen: dict[int, str] = {}
    summaries: list[PeriodSummary] = []
    for path in paths:
        name = Path(path).name
        sheets = read_lote(path)
        validate_lote(sheets, cfg, name)
        periods = sorted(sheets[SHEET_CLIENTES][dcfg.period_col].astype("int64").unique())
        for period in periods:
            if period in seen:
                raise LoteSchemaError(f"CODMES {period} aparece en {seen[period]} y en {name}")
            seen[period] = name
            cli, req, lab = split_period(sheets, int(period), cfg)
            missing_labels = int((~cli[dcfg.id_col].isin(lab[dcfg.id_col])).sum())
            if missing_labels:
                log.warning(
                    "clientes sin etiqueta", extra={"period": int(period), "n": missing_labels}
                )
            raw_dir = root / dcfg.raw_prefix / str(period)
            targets = {
                dcfg.files.oot_clientes: (cli, raw_dir / dcfg.files.oot_clientes),
                dcfg.files.oot_requerimientos: (req, raw_dir / dcfg.files.oot_requerimientos),
                dcfg.labels_file: (lab, root / dcfg.labels_prefix / str(period) / dcfg.labels_file),
            }
            status = {
                str(dst): _write_if_changed(_csv_bytes(df), dst, force)
                for df, dst in targets.values()
            }
            fechas = sorted(lab["FECHA_DISPONIBLE"].unique())
            summaries.append(
                PeriodSummary(
                    period=str(period),
                    lote=name,
                    n_clientes=len(cli),
                    n_requerimientos=len(req),
                    pct_provincia=pct_provincia(cli),
                    canal2_mean=float(cli["NRO_ACCES_CANAL2_MENOS0"].mean()),
                    n_etiquetas=len(lab),
                    tasa_fuga=float(lab[dcfg.target_col].mean()) if len(lab) else None,
                    fecha_disponible=", ".join(fechas) if fechas else None,
                    archivos=status,
                )
            )
    return sorted(summaries, key=lambda s: s.period)


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f} %"


def summary_markdown(summaries: list[PeriodSummary]) -> str:
    """Tabla markdown: periodo, filas, % provincia, canal 2, tasa de fuga, fecha disponible."""
    lines = [
        "| Periodo | Lote | Clientes | Req. | % provincia | Canal 2 (media MENOS0) | "
        "Etiquetas | Tasa fuga | FECHA_DISPONIBLE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.period} | {s.lote} | {s.n_clientes} | {s.n_requerimientos} | "
            f"{_fmt_pct(s.pct_provincia)} | {s.canal2_mean:.2f} | {s.n_etiquetas} | "
            f"{_fmt_pct(s.tasa_fuga)} | {s.fecha_disponible or 'n/a'} |"
        )
    return "\n".join(lines)


def summaries_to_dicts(summaries: list[PeriodSummary]) -> list[dict[str, Any]]:
    return [asdict(s) for s in summaries]
