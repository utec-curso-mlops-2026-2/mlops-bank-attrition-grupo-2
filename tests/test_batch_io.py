import json
from datetime import UTC, datetime
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from attrition import io
from attrition.batch import (
    OUTPUT_COLUMNS,
    assign_decile,
    assign_segment,
    build_scores_frame,
    output_base,
    write_scores,
)
from attrition.data import load_raw, raw_uri
from attrition.logging_utils import JsonFormatter, get_logger, setup_logging

META = {"model_version": "3", "model_alias": "champion", "run_id": "r1"}


def test_deciles_and_segments(cfg):
    p = np.linspace(0.99, 0.0, 100)
    d = assign_decile(p, 10)
    assert d[0] == 1 and d[-1] == 10 and np.bincount(d)[1:].tolist() == [10] * 10
    seg = assign_segment([0.5, 0.2, 0.01], cfg.scoring)
    assert seg.tolist() == ["alto", "medio", "bajo"]


def test_build_scores_frame(cfg):
    prob = np.array([0.1, 0.9, 0.5])
    feats = pd.DataFrame({"FLG_NOMINA": [0, 0, 1]}, index=[11, 12, 13])
    df = build_scores_frame(
        feats.index,
        prob,
        cfg,
        "202408",
        META,
        scored_at=datetime(2024, 9, 1, tzinfo=UTC),
        features=feats,
    )
    assert list(df.columns) == [*OUTPUT_COLUMNS, "oferta_retencion_sugerida"]
    assert df["id_cliente"].tolist() == [12, 13, 11]
    assert df["decil"].iloc[0] == 1 and df["fecha_score"].iloc[0] == "2024-09-01"
    assert (df["version_modelo"] == "3").all()
    no_offer = build_scores_frame(feats.index, prob, cfg, "202408", META)
    assert list(no_offer.columns) == OUTPUT_COLUMNS


def test_write_scores_local(cfg, tmp_path):
    cfg.scoring.local_root = str(tmp_path)
    df = build_scores_frame([1, 2], np.array([0.2, 0.3]), cfg, "202408", META)
    paths = write_scores(df, cfg, "202408")
    assert len(paths) == 2
    assert pd.read_csv(paths[0]).shape == (2, len(OUTPUT_COLUMNS))
    assert pd.read_parquet(paths[1]).shape[0] == 2


def test_output_base_s3(cfg):
    cfg.scoring.output = "s3"
    with pytest.raises(ValueError):
        output_base(cfg, "scores")
    cfg.data.bucket = "bkt"
    assert output_base(cfg, "scores") == "s3://bkt/scores"


def test_io_uris_and_local_roundtrip(tmp_path):
    assert io.split_s3_uri("s3://b/a/c.csv") == ("b", "a/c.csv")
    with pytest.raises(ValueError):
        io.split_s3_uri("/local")
    with pytest.raises(ValueError):
        io.split_s3_uri("s3:///x")
    assert io.join_uri("s3://b", "raw", "202408", "x.csv") == "s3://b/raw/202408/x.csv"
    p = str(tmp_path / "sub" / "x.csv")
    io.write_dataframe(pd.DataFrame({"a": [1]}), p)
    df, digest = io.read_csv(p)
    assert df["a"].tolist() == [1] and len(digest) == 64
    io.write_json({"a": 1}, str(tmp_path / "x.json"))
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1}
    with pytest.raises(ValueError):
        io.write_dataframe(pd.DataFrame(), str(tmp_path / "x.txt"))
    with pytest.raises(FileNotFoundError):
        io.read_bytes(tmp_path / "nope.csv")
    dst = io.upload_file(p, str(tmp_path / "copy" / "x.csv"))
    assert pd.read_csv(dst).shape == (1, 1)
    assert io.make_tempdir().exists()


def test_io_s3_mocked(monkeypatch):
    fake = MagicMock()
    fake.get_object.return_value = {"Body": MagicMock(read=lambda: b"a,b\n1,2\n")}
    monkeypatch.setattr(io, "_s3_client", lambda region=None: fake)
    df, _ = io.read_csv("s3://bkt/raw/202408/x.csv")
    assert df.shape == (1, 2)
    fake.get_object.assert_called_with(Bucket="bkt", Key="raw/202408/x.csv")
    io.write_text("hola", "s3://bkt/out/x.txt")
    assert fake.put_object.call_args.kwargs["Key"] == "out/x.txt"
    io.upload_file("/tmp/x", "s3://bkt/raw/x")
    fake.upload_file.assert_called_with("/tmp/x", "bkt", "raw/x")


def test_raw_uri_s3_and_load_errors(cfg):
    cfg.data.source = "s3"
    cfg.data.bucket = "bkt"
    assert raw_uri(cfg, "202408", "f.csv") == "s3://bkt/raw/202408/f.csv"
    with pytest.raises(ValueError):
        load_raw(cfg, "validation")


def test_json_logging():
    import io as std_io
    import logging

    setup_logging("INFO")
    setup_logging("INFO")  # idempotente: un solo handler JSON
    root = logging.getLogger("attrition")
    assert sum(getattr(h, "_attrition_json", False) for h in root.handlers) == 1
    buf = std_io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(JsonFormatter())
    log = get_logger("test")
    log.addHandler(handler)
    try:
        log.info("hola", extra={"request_id": "r1"})
        try:
            raise RuntimeError("x")
        except RuntimeError:
            log.exception("fallo")
    finally:
        log.removeHandler(handler)
    lines = [json.loads(x) for x in buf.getvalue().strip().splitlines()]
    assert lines[0]["message"] == "hola" and lines[0]["request_id"] == "r1"
    assert lines[0]["logger"] == "attrition.test" and "exception" in lines[1]
