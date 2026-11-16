from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from attrition.config import apply_env_overrides, load_config, resolve_config_path

from .conftest import CONFIG_PATH


def test_load_default_config(cfg):
    assert cfg.project.seed == 42
    assert cfg.registry.model_name == "bank-attrition"
    assert cfg.data.codmes_aliases == {201208: 202408}
    assert sum(m.enabled for m in cfg.models.values()) >= 3


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("MODEL_NAME", "otro-modelo")
    monkeypatch.setenv("MODEL_ALIAS", "challenger")
    monkeypatch.setenv("DATA_BUCKET", "mi-bucket")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    cfg = load_config(CONFIG_PATH)
    assert cfg.mlflow.tracking_uri == "http://mlflow:5000"
    assert cfg.registry.model_name == "otro-modelo"
    assert cfg.registry.serving_alias == "challenger"
    assert cfg.data.bucket == "mi-bucket"
    assert cfg.aws.region == "us-west-2"


def test_empty_env_values_ignored():
    raw = {"mlflow": {"tracking_uri": "sqlite:///x.db"}}
    out = apply_env_overrides(raw, env={"MLFLOW_TRACKING_URI": ""})
    assert out["mlflow"]["tracking_uri"] == "sqlite:///x.db"


def test_attrition_config_env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ATTRITION_CONFIG", str(tmp_path / "c.yaml"))
    assert resolve_config_path() == tmp_path / "c.yaml"
    with pytest.raises(FileNotFoundError):
        load_config()


def test_s3_source_requires_bucket(tmp_path: Path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["data"]["source"] = "s3"
    raw["data"]["bucket"] = None
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="bucket"):
        load_config(p, env={})


def test_invalid_segments_and_unknown_keys(tmp_path: Path):
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["scoring"]["segments"] = {"alto": 0.1, "medio": 0.3}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p, env={})
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    raw["typo_section"] = {}
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(p, env={})


def test_cloudwatch_and_feature_store_env_overrides():
    env = {
        "CLOUDWATCH_METRICS_ENABLED": "true",
        "CLOUDWATCH_NAMESPACE": "Otro/NS",
        "FEATURE_STORE_ENABLED": "1",
        "FEATURE_GROUP_NAME": "fg-x",
        "FEATURE_STORE_ROLE_ARN": "arn:aws:iam::123:role/x",
    }
    cfg = load_config(CONFIG_PATH, env=env)
    assert cfg.monitoring.cloudwatch.enabled is True
    assert cfg.monitoring.cloudwatch.namespace == "Otro/NS"
    assert cfg.feature_store.enabled is True
    assert cfg.feature_store.feature_group_name == "fg-x"
    assert cfg.feature_store.role_arn.endswith("role/x")
    off = load_config(CONFIG_PATH, env={"CLOUDWATCH_METRICS_ENABLED": "false"})
    assert off.monitoring.cloudwatch.enabled is False


def test_s3_source_and_output_env_overrides():
    env = {"DATA_SOURCE": "s3", "SCORING_OUTPUT": "s3", "DATA_BUCKET": "bkt"}
    cfg = load_config(CONFIG_PATH, env=env)
    assert cfg.data.source == "s3" and cfg.scoring.output == "s3"
    from attrition.batch import output_base
    from attrition.data import raw_uri

    assert raw_uri(cfg, "202408", "a.csv") == "s3://bkt/raw/202408/a.csv"
    assert output_base(cfg, "scores") == "s3://bkt/scores"
    with pytest.raises(ValidationError, match="bucket"):
        load_config(CONFIG_PATH, env={"DATA_SOURCE": "s3"})


def test_env_override_invalid_value_rejected():
    with pytest.raises(ValidationError):
        load_config(CONFIG_PATH, env={"SCORING_OUTPUT": "ftp"})
