"""prepare-lotes, evaluate-labels y monitor-lotes con lotes .xlsx sinteticos (sin AWS)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from attrition.labels import (
    SIN_DATO,
    compare_to_control,
    evaluate_period,
    filter_available,
    render_markdown,
    run_evaluate_labels,
    tenure_band,
)
from attrition.lotes import (
    LoteSchemaError,
    prepare_lotes,
    summary_markdown,
    validate_lote,
)

from .conftest import make_clientes, make_requerimientos

PERIODS = (202409, 202410)


def fecha_disponible(period: int) -> str:
    """Fin de mes + 2 meses -> dia 1 del segundo mes siguiente (como en los lotes reales)."""
    y, m = divmod(period, 100)
    m += 2
    if m > 12:
        y, m = y + 1, m - 12
    return f"{y}-{m:02d}-01"


def make_lote_sheets(periods=PERIODS, n=120, seed=0) -> dict[str, pd.DataFrame]:
    cli, req, lab = [], [], []
    for i, p in enumerate(periods):
        c = make_clientes(n, seed=seed + i, codmes=p, id_start=1000 * (i + 1))
        r = make_requerimientos(c["ID_CORRELATIVO"].to_numpy(), seed=seed + i)
        # los eventos sinteticos son de 202403..202408: se corren al mes de corte
        shift = (p // 100 * 12 + p % 100) - (2024 * 12 + 8)
        idx = r["CODMES"] // 100 * 12 + r["CODMES"] % 100 - 1 + shift
        r["CODMES"] = (idx // 12) * 100 + idx % 12 + 1
        lab.append(
            pd.DataFrame(
                {
                    "ID_CORRELATIVO": c["ID_CORRELATIVO"],
                    "CODMES": p,
                    "ATTRITION": c.pop("ATTRITION"),
                    "FECHA_DISPONIBLE": pd.Timestamp(fecha_disponible(p)),
                }
            )
        )
        cli.append(c)
        req.append(r)
    return {
        "Clientes": pd.concat(cli, ignore_index=True),
        "Requerimientos": pd.concat(req, ignore_index=True),
        "Etiquetas": pd.concat(lab, ignore_index=True),
    }


def write_xlsx(sheets: dict[str, pd.DataFrame], path) -> str:
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
    return str(path)


@pytest.fixture
def lote_path(tmp_path):
    return write_xlsx(make_lote_sheets(), tmp_path / "Lote_1.xlsx")


def test_prepare_lotes_writes_periods_and_is_idempotent(cfg, tmp_path, lote_path):
    root = tmp_path / "data"
    summaries = prepare_lotes(cfg, [lote_path], root=root)
    assert [s.period for s in summaries] == ["202409", "202410"]
    for s in summaries:
        cli = pd.read_csv(root / "raw" / s.period / cfg.data.files.oot_clientes)
        req = pd.read_csv(root / "raw" / s.period / cfg.data.files.oot_requerimientos)
        lab = pd.read_csv(root / "labels" / s.period / cfg.data.labels_file)
        assert len(cli) == s.n_clientes == 120 and (cli["CODMES"] == int(s.period)).all()
        assert set(req["ID_CORRELATIVO"]) <= set(cli["ID_CORRELATIVO"])
        assert req["CODMES"].max() <= int(s.period)  # sin eventos futuros
        assert list(lab.columns) == ["ID_CORRELATIVO", "CODMES", "ATTRITION", "FECHA_DISPONIBLE"]
        assert lab["FECHA_DISPONIBLE"].unique().tolist() == [fecha_disponible(int(s.period))]
        assert s.tasa_fuga == pytest.approx(lab["ATTRITION"].mean())
        assert 0 < s.pct_provincia < 1
        assert set(s.archivos.values()) == {"creado"}
    # idempotente
    again = prepare_lotes(cfg, [lote_path], root=root)
    assert all(set(s.archivos.values()) == {"sin cambios"} for s in again)
    md = summary_markdown(again)
    assert "| 202409 |" in md and "% provincia" in md


def test_prepare_lotes_protects_existing_files(cfg, tmp_path, lote_path):
    root = tmp_path / "data"
    target = root / "raw" / "202409" / cfg.data.files.oot_clientes
    target.parent.mkdir(parents=True)
    target.write_text("otro contenido\n")
    with pytest.raises(FileExistsError):
        prepare_lotes(cfg, [lote_path], root=root)
    out = prepare_lotes(cfg, [lote_path], root=root, force=True)
    assert out[0].archivos[str(target)] == "reemplazado"


def test_prepare_lotes_rejects_duplicate_period_across_lotes(cfg, tmp_path, lote_path):
    other = write_xlsx(make_lote_sheets(periods=(202410,), seed=5), tmp_path / "Lote_2.xlsx")
    with pytest.raises(LoteSchemaError, match="202410"):
        prepare_lotes(cfg, [lote_path, other], root=tmp_path / "data")


def test_validate_lote_schema_errors(cfg):
    sheets = make_lote_sheets(periods=(202409,), n=20)
    validate_lote(sheets, cfg)
    bad = dict(sheets, Clientes=sheets["Clientes"].drop(columns=["FLG_NOMINA"]))
    with pytest.raises(LoteSchemaError, match="FLG_NOMINA"):
        validate_lote(bad, cfg)
    no_sheet = {k: v for k, v in sheets.items() if k != "Etiquetas"}
    with pytest.raises(LoteSchemaError, match="Etiquetas"):
        validate_lote(no_sheet, cfg)
    dup = dict(sheets, Etiquetas=pd.concat([sheets["Etiquetas"]] * 2))
    with pytest.raises(LoteSchemaError, match="duplicado"):
        validate_lote(dup, cfg)


def test_cli_prepare_lotes(cfg, tmp_path, lote_path):
    from attrition.cli import app

    res = CliRunner().invoke(app, ["prepare-lotes", lote_path, "--out-root", str(tmp_path / "d")])
    assert res.exit_code == 0, res.output
    assert "| 202410 |" in res.output
    assert (tmp_path / "d" / "labels" / "202410" / "etiquetas.csv").exists()


# ---------------------------------------------------------------- evaluate-labels


def test_tenure_band():
    s = pd.Series([0, 1, 2, 3, 5, 6, 10, 11, 18, None])
    bands = tenure_band(s, [1, 3, 6, 11]).tolist()
    assert bands == ["0", "1-2", "1-2", "3-5", "3-5", "6-10", "6-10", "11+", "11+", SIN_DATO]


def synthetic_scored(n=400, seed=0, period=202412, flip=0.0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.6, n)
    y = (rng.random(n) < p).astype(int)
    if flip:
        y = np.where(rng.random(n) < flip, 1 - y, y)
    ids = np.arange(n) + 1
    scores = pd.DataFrame(
        {
            "id_cliente": ids,
            "probabilidad_fuga": p,
            "segmento_riesgo": np.where(p >= 0.35, "alto", np.where(p >= 0.15, "medio", "bajo")),
            "version_modelo": "1",
        }
    )
    labels = pd.DataFrame(
        {
            "ID_CORRELATIVO": ids,
            "CODMES": period,
            "ATTRITION": y,
            "FECHA_DISPONIBLE": fecha_disponible(period),
        }
    )
    clientes = pd.DataFrame({"ID_CORRELATIVO": ids, "ANTIGUEDAD": rng.integers(0, 15, n)})
    return scores, labels, clientes


def test_evaluate_period_metrics(cfg):
    scores, labels, clientes = synthetic_scored()
    r = evaluate_period(scores, labels, cfg, "202412", date(2025, 2, 1), clientes)
    assert r["estado"] == "evaluado" and r["n"] == 400 and r["cobertura"] == 1.0
    assert r["tasa_observada"] == pytest.approx(labels["ATTRITION"].mean())
    assert r["prob_media_etiquetados"] == pytest.approx(scores["probabilidad_fuga"].mean())
    assert 0.6 < r["auc"] < 1 and 0 < r["ks"] < 1 and 0 < r["capture_top20"] <= 1
    assert {b["rango"] for b in r["tasa_por_antiguedad"]} <= {"0", "1-2", "3-5", "6-10", "11+"}
    assert sum(b["n"] for b in r["tasa_por_antiguedad"]) == 400
    assert "Tasa de fuga por rango" in render_markdown(r)


def test_evaluate_period_respects_fecha_disponible(cfg):
    scores, labels, _ = synthetic_scored()
    assert filter_available(labels, date(2025, 1, 31)).empty
    r = evaluate_period(scores, labels, cfg, "202412", date(2025, 1, 31))
    assert r["estado"] == "sin_etiquetas" and r["n_labels_disponibles"] == 0
    assert "2025-02-01" in r["motivo"]
    assert "Sin evaluacion" in render_markdown(r)


def test_compare_to_control_flags_degradation(cfg):
    s0, l0, c0 = synthetic_scored(seed=1)
    s1, l1, c1 = synthetic_scored(seed=2, period=202501, flip=0.45)
    control = evaluate_period(s0, l0, cfg, "202412", date(2025, 4, 1), c0)
    current = evaluate_period(s1, l1, cfg, "202501", date(2025, 4, 1), c1)
    cmp = compare_to_control(current, control, cfg)
    assert cmp["auc_diff"] < -0.05
    assert cmp["decision"]["reentrenar"] is True
    assert any(a.startswith("vs control: caida AUC") for a in current["alertas"])
    same = compare_to_control(dict(control, alertas=[]), control, cfg)
    assert same["auc_diff"] == 0 and same["alertas"] == []


def test_run_evaluate_labels_local_files(cfg, tmp_path):
    cfg.data.local_root = str(tmp_path / "data")
    cfg.scoring.local_root = str(tmp_path / "out")
    for period, seed in (("202412", 1), ("202501", 2)):
        scores, labels, clientes = synthetic_scored(seed=seed, period=int(period))
        (tmp_path / "out" / "scores" / period).mkdir(parents=True)
        scores.to_csv(tmp_path / "out" / "scores" / period / f"scores_{period}.csv", index=False)
        (tmp_path / "data" / "labels" / period).mkdir(parents=True)
        labels.to_csv(tmp_path / "data" / "labels" / period / "etiquetas.csv", index=False)
    r = run_evaluate_labels(cfg, "202501", date(2025, 4, 1), control_period="202412")
    assert r["estado"] == "evaluado"
    assert r["vs_control"]["control_period"] == "202412"
    # sin clientes crudos: no hay tasa por antiguedad pero la evaluacion sigue
    assert r["tasa_por_antiguedad"] == []
    assert all(p.endswith((".json", ".md")) for p in r["outputs"])
    assert (tmp_path / "out" / "monitoring" / "202501" / "evaluacion_etiquetas_202501.md").exists()


# ---------------------------------------------------------------- monitor-lotes


class FakeModel:
    """Modelo fijo determinista (sin MLflow registry): prob segun nomina y canal 3."""

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        z = -1.5 - 0.6 * X["FLG_NOMINA"].fillna(0) - 0.2 * X["NRO_ACCES_CANAL3_MENOS0"].fillna(0)
        p = 1 / (1 + np.exp(-z.to_numpy("float64")))
        return np.c_[1 - p, p]


def test_monitor_lotes_end_to_end(cfg, tmp_path):
    from attrition.features import build_features, split_feature_types
    from attrition.lotes_monitor import render_monitor_markdown, run_monitor_lotes
    from attrition.monitoring import build_reference

    periods = (202409, 202410, 202411, 202412, 202501)
    sheets = make_lote_sheets(periods=periods, n=150)
    jan = sheets["Clientes"]["CODMES"] == 202501
    sheets["Clientes"].loc[jan, "FLAG_LIMA_PROVINCIA"] = "Provincia"  # cambio en entradas
    sheets["Clientes"].loc[jan, "NRO_ACCES_CANAL2_MENOS0"] += 8
    lote = write_xlsx(sheets, tmp_path / "Lote.xlsx")
    cfg.data.local_root = str(tmp_path / "data")
    cfg.scoring.local_root = str(tmp_path / "out")
    cfg.mlflow.tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg.mlflow.artifact_location = (tmp_path / "mlartifacts").as_uri()
    prepare_lotes(cfg, [lote])

    cli0 = sheets["Clientes"][sheets["Clientes"]["CODMES"] == 202409]
    X0 = build_features(cli0, None, cfg.features, cfg.data)
    _, cat = split_feature_types(X0, cfg.features)
    train_ref = build_reference(X0, cat, FakeModel().predict_proba(X0)[:, 1], 10)
    meta = {"model_name": "fake", "model_version": "0", "model_alias": "test", "run_id": "r0"}
    result = run_monitor_lotes(
        cfg,
        [str(p) for p in periods],
        ["202409", "202410", "202411"],
        "202412",
        date(2025, 2, 15),
        model=FakeModel(),
        model_meta=meta,
        train_reference=train_ref,
    )
    rows = {r["period"]: r for r in result["rows"]}
    assert rows["202501"]["pct_provincia"] == 1.0
    assert rows["202501"]["provincia_pp_vs_ref"] > 30
    assert rows["202501"]["canal2_ks_pvalue"] < 0.01
    assert rows["202501"]["estado_ref_sep_nov"] == "critico"
    assert rows["202501"]["alertas_scoring"]
    assert rows["202412"]["rol"] == "control" and rows["202409"]["rol"] == "referencia"
    # etiquetas a 2025-02-15: dic (disponible 2025-02-01) evaluado, ene (2025-03-01) pendiente
    assert rows["202412"]["estado_etiquetas"] == "evaluado"
    assert rows["202501"]["estado_etiquetas"] == "sin_etiquetas"
    md = render_monitor_markdown(result, "nota de prueba")
    assert "pendiente (sin etiquetas)" in md and "nota de prueba" in md
    assert (tmp_path / "out" / "monitoring" / "lotes" / "monitoreo_lotes.json").exists()
