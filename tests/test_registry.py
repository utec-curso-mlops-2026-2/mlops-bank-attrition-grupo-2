from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mlflow.exceptions import MlflowException

from attrition import registry
from attrition.config import load_config
from attrition.registry import beats_champion, promote, validate_gate, version_metrics

GOOD = {"test_auc": 0.84, "test_ks": 0.5, "overfit_gap_auc": 0.03}


def mv(version, **metrics):
    return SimpleNamespace(
        version=str(version), run_id=f"run{version}", tags={k: str(v) for k, v in metrics.items()}
    )


def fake_client(versions, aliases):
    client = MagicMock()

    def by_alias(name, alias):
        if alias not in aliases:
            raise MlflowException("not found")
        return versions[aliases[alias]]

    client.get_model_version_by_alias.side_effect = by_alias
    client.get_model_version.side_effect = lambda name, v: versions[str(v)]
    client.get_run.return_value = SimpleNamespace(data=SimpleNamespace(metrics={}))
    return client


def test_validate_gate(cfg):
    g = cfg.registry.gate
    assert validate_gate(GOOD, g).passed
    res = validate_gate({"test_auc": 0.6, "test_ks": 0.1, "overfit_gap_auc": 0.2}, g)
    assert not res.passed and len(res.reasons) == 3
    assert not validate_gate({}, g).passed
    # calibracion: se exige ECE en test si la version lo trae (retrocompatible si no)
    bad_ece = validate_gate({**GOOD, "test_ece": 0.2}, g)
    assert not bad_ece.passed and "test_ece" in bad_ece.reasons[0]
    assert validate_gate({**GOOD, "test_ece": 0.01}, g).passed
    g.max_ece = None
    assert validate_gate({**GOOD, "test_ece": 0.2}, g).passed


def test_beats_champion(cfg):
    g = cfg.registry.gate
    assert beats_champion(GOOD, None, g)[0]
    assert beats_champion(GOOD, {"test_auc": 0.80}, g)[0]
    assert not beats_champion(GOOD, {"test_auc": 0.90}, g)[0]
    assert not beats_champion(GOOD, {"test_auc": 0.84}, g)[0]  # empate no promueve
    assert beats_champion(GOOD, {}, g)[0]
    assert not beats_champion({}, {"test_auc": 0.8}, g)[0]
    g.min_improvement = 0.05
    assert not beats_champion(GOOD, {"test_auc": 0.80}, g)[0]


def test_promote_no_champion(cfg):
    client = fake_client({"1": mv(1, **GOOD)}, {"challenger": "1"})
    res = promote(cfg, client=client)
    assert res.promoted and res.champion_version_after == "1"
    client.set_registered_model_alias.assert_called_with("bank-attrition", "champion", "1")


def test_promote_rejected_by_gate(cfg):
    client = fake_client(
        {"2": mv(2, test_auc=0.6, test_ks=0.5, overfit_gap_auc=0.0)}, {"challenger": "2"}
    )
    res = promote(cfg, client=client)
    assert not res.promoted and "compuerta" in res.reason
    client.set_registered_model_alias.assert_not_called()


def test_promote_champion_better_and_force(cfg):
    versions = {"1": mv(1, test_auc=0.9, test_ks=0.6, overfit_gap_auc=0.01), "2": mv(2, **GOOD)}
    client = fake_client(versions, {"champion": "1", "challenger": "2"})
    res = promote(cfg, client=client)
    assert not res.promoted and res.champion_version_after == "1"
    res = promote(cfg, client=client, force=True)
    assert res.promoted and res.champion_version_after == "2"


def test_promote_challenger_is_champion_and_missing(cfg):
    client = fake_client({"1": mv(1, **GOOD)}, {"champion": "1", "challenger": "1"})
    assert not promote(cfg, client=client).promoted
    client = fake_client({}, {})
    res = promote(cfg, client=client)
    assert res.challenger_version is None and not res.promoted
    assert "sin challenger" in res.to_dict()["reason"]


def test_version_metrics_fallback_to_run(cfg):
    client = MagicMock()
    client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(metrics={"test_auc": 0.8, "test_ks": 0.4})
    )
    m = version_metrics(client, SimpleNamespace(run_id="r", tags={"test_auc": "bad"}))
    assert m["test_auc"] == 0.8 and m["test_ks"] == 0.4


def _with_registry(cfg, **update):
    return cfg.model_copy(update={"registry": cfg.registry.model_copy(update=update)})


@pytest.fixture
def mlflow_stub(monkeypatch):
    import mlflow.sklearn

    loaded = []
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: loaded.append(uri) or "MODEL")
    client = fake_client({"1": mv(1), "2": mv(2)}, {"champion": "2"})
    monkeypatch.setattr(registry, "get_client", lambda cfg: client)
    return loaded


def test_serving_model_uri_version_vs_alias(cfg):
    assert registry.serving_model_uri(cfg) == "models:/bank-attrition@champion"
    pinned = _with_registry(cfg, serving_version="1")
    assert registry.serving_model_uri(pinned) == "models:/bank-attrition/1"


def test_load_serving_model_pinned_version(cfg, mlflow_stub):
    model, meta = registry.load_serving_model(_with_registry(cfg, serving_version="1"))
    assert model == "MODEL" and mlflow_stub == ["models:/bank-attrition/1"]
    assert meta["model_version"] == "1" and meta["model_alias"] is None
    assert meta["model_uri"] == "models:/bank-attrition/1" and meta["run_id"] == "run1"


def test_load_serving_model_falls_back_to_alias(cfg, mlflow_stub):
    model, meta = registry.load_serving_model(_with_registry(cfg, serving_version=None))
    assert mlflow_stub == ["models:/bank-attrition@champion"]
    assert meta["model_version"] == "2" and meta["model_alias"] == "champion"


def test_load_serving_model_missing_version(cfg, monkeypatch):
    client = MagicMock()
    client.get_model_version.side_effect = MlflowException("not found")
    monkeypatch.setattr(registry, "get_client", lambda cfg: client)
    with pytest.raises(LookupError, match="models:/bank-attrition/9"):
        registry.load_serving_model(_with_registry(cfg, serving_version="9"))


def test_model_version_env_override(monkeypatch):
    from .conftest import ROOT

    path = ROOT / "config" / "config.yaml"
    monkeypatch.setenv("MODEL_VERSION", "")
    assert load_config(path).registry.serving_version is None
    monkeypatch.setenv("MODEL_VERSION", "4")
    assert load_config(path).registry.serving_version == "4"


def test_config_model_json_is_valid():
    import json

    from .conftest import ROOT

    data = json.loads((ROOT / "config" / "model.json").read_text())
    assert data["name"] == "bank-attrition" and str(data["version"]).isdigit()
    # Compuerta de calidad del canary (alarma ModelHighRiskAlarm del stack online)
    rate = data["max_high_risk_rate"]
    assert isinstance(rate, int | float) and 0 < rate <= 0.95
    assert isinstance(data["min_predictions"], int) and data["min_predictions"] >= 1
