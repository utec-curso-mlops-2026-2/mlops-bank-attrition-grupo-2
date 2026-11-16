from types import SimpleNamespace
from unittest.mock import MagicMock

from mlflow.exceptions import MlflowException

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
