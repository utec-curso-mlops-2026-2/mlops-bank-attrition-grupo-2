"""Hook BeforeAllowTraffic (pre-calentamiento) y ruta warmup del handler Lambda. Sin AWS."""

from __future__ import annotations

import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from attrition.serving import prewarm_hook as hook
from attrition.serving.app import ModelService
from attrition.serving.warmup import ModelWarmer, budget_from_context

APPSPEC_JSON = json.dumps(
    {
        "version": 0.0,
        "Resources": [
            {
                "utec-bank-attrition-prod-online": {
                    "Type": "AWS::Lambda::Function",
                    "Properties": {
                        "Name": "utec-bank-attrition-prod-online",
                        "Alias": "live",
                        "CurrentVersion": "18",
                        "TargetVersion": "19",
                    },
                }
            }
        ],
        "Hooks": [{"BeforeAllowTraffic": "CodeDeployHook_utec-bank-attrition-prod-online-prewarm"}],
    }
)
APPSPEC_YAML = """version: 0.0
Resources:
  - myfn:
      Type: AWS::Lambda::Function
      Properties:
        Name: "myfn"
        Alias: "live"
        CurrentVersion: "4"
        TargetVersion: "5"
"""


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.lock = threading.Lock()

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        with self.lock:
            self.t += s


def _resp(payload: dict, function_error: str | None = None) -> dict:
    out = {"StatusCode": 200, "Payload": io.BytesIO(json.dumps(payload).encode())}
    if function_error:
        out["FunctionError"] = function_error
    return out


# Forma real (CloudFormation): get_deployment trae solo el sha256 de una revision tipo String.
REVISION = {"revisionType": "String", "string": {"sha256": "4893"}}
APP = "utec-bank-attrition-prod-online"


def _deployment(**extra) -> dict:
    return {"deploymentInfo": {"applicationName": APP, "revision": REVISION, **extra}}


def _codedeploy(content: str = APPSPEC_JSON, **extra) -> MagicMock:
    cd = MagicMock()
    cd.get_deployment.return_value = _deployment(**extra)
    cd.get_application_revision.return_value = {
        "applicationName": APP,
        "revision": {"revisionType": "String", "string": {"content": content, "sha256": "4893"}},
    }
    return cd


# ---------------------------------------------------------------- version destino


def test_appspec_content_fetches_registered_revision():
    cd = _codedeploy()
    content = hook.appspec_content(cd, _deployment()["deploymentInfo"])
    assert hook.target_version(content) == "19"
    cd.get_application_revision.assert_called_once_with(applicationName=APP, revision=REVISION)


def test_appspec_content_inline_skips_extra_call():
    cd = MagicMock()
    info = {"revision": {"revisionType": "AppSpecContent", "appSpecContent": {"content": "x"}}}
    assert hook.appspec_content(cd, info) == "x"
    cd.get_application_revision.assert_not_called()


def test_appspec_content_missing_raises():
    with pytest.raises(ValueError):
        hook.appspec_content(MagicMock(), {})


def test_target_version_from_yaml_appspec():
    assert hook.target_version(APPSPEC_YAML) == "5"


@pytest.mark.parametrize("content", ['{"Resources": []}', "version: 0.0", "{}"])
def test_target_version_missing_raises(content):
    with pytest.raises(ValueError):
        hook.target_version(content)


def test_is_rollback():
    assert hook.is_rollback({"creator": "codeDeployRollback"})
    assert hook.is_rollback({"rollbackInfo": {"rollbackTriggeringDeploymentId": "d-1"}})
    assert not hook.is_rollback(
        {"creator": "user", "rollbackInfo": {"rollbackDeploymentId": "d-2"}}
    )


# ---------------------------------------------------------------- reintentos


def test_warm_one_succeeds_after_retries():
    clock = FakeClock()
    lam = MagicMock()
    lam.invoke.side_effect = [
        RuntimeError("TooManyRequestsException"),
        _resp({"errorMessage": "Task timed out"}, function_error="Unhandled"),
        _resp({"warmup": True, "model_loaded": False, "loading": True, "error": None}),
        _resp({"warmup": True, "model_loaded": True, "model_version": "2"}),
    ]
    out = hook.warm_one(lam, "fn", "19", deadline=600, worker=0, clock=clock, sleep=clock.sleep)
    assert out["ok"] and out["attempts"] == 4 and out["result"]["model_version"] == "2"
    kwargs = lam.invoke.call_args.kwargs
    assert kwargs["Qualifier"] == "19" and kwargs["FunctionName"] == "fn"
    assert json.loads(kwargs["Payload"])["warmup"] is True
    # backoff solo tras errores (2 s, 3 s) + 1 s mientras carga
    assert clock.t == pytest.approx(2 + 3 + 1)


def test_warm_one_gives_up_at_deadline():
    clock = FakeClock()
    lam = MagicMock()
    lam.invoke.side_effect = lambda **_: _resp({}, function_error="Unhandled")
    out = hook.warm_one(lam, "fn", "19", deadline=30, worker=1, clock=clock, sleep=clock.sleep)
    assert not out["ok"] and out["attempts"] >= 2
    assert "FunctionError" in out["result"]["error"]


def test_prewarm_requires_all_workers():
    lam = MagicMock()
    lam.invoke.side_effect = lambda **_: _resp({"model_loaded": True, "model_version": "2"})
    ok, results = hook.prewarm(lam, "fn", "19", concurrency=3, timeout_s=60, sleep=lambda s: None)
    assert ok and len(results) == 3 and lam.invoke.call_count == 3


# ---------------------------------------------------------------- handler (reporte a CodeDeploy)


def _event() -> dict:
    return {"DeploymentId": "d-123", "LifecycleEventHookExecutionId": "exec-1"}


def _ctx(remaining_ms: int = 900_000):
    return SimpleNamespace(get_remaining_time_in_millis=lambda: remaining_ms)


def test_handler_reports_succeeded(monkeypatch):
    monkeypatch.setenv("TARGET_FUNCTION_NAME", "fn")
    monkeypatch.setenv("PREWARM_CONCURRENCY", "2")
    cd = _codedeploy()
    lam = MagicMock()
    lam.invoke.side_effect = [
        _resp({"model_loaded": False, "loading": True}),
        _resp({"model_loaded": True, "model_version": "2"}),
        _resp({"model_loaded": True, "model_version": "2"}),
    ]
    out = hook.handler(_event(), _ctx(), codedeploy=cd, lam=lam, sleep=lambda s: None)
    assert out["status"] == "Succeeded" and out["version"] == "19"
    cd.put_lifecycle_event_hook_execution_status.assert_called_once_with(
        deploymentId="d-123", lifecycleEventHookExecutionId="exec-1", status="Succeeded"
    )


def test_handler_reports_failed_when_never_healthy(monkeypatch):
    monkeypatch.setenv("TARGET_FUNCTION_NAME", "fn")
    monkeypatch.setenv("PREWARM_CONCURRENCY", "1")
    monkeypatch.setenv("PREWARM_TIMEOUT_S", "0")  # sin presupuesto -> ningun intento
    cd = _codedeploy()
    lam = MagicMock()
    out = hook.handler(_event(), _ctx(), codedeploy=cd, lam=lam, sleep=lambda s: None)
    assert out["status"] == "Failed"
    lam.invoke.assert_not_called()
    assert cd.put_lifecycle_event_hook_execution_status.call_args.kwargs["status"] == "Failed"


def test_handler_reports_failed_on_unexpected_error(monkeypatch):
    monkeypatch.setenv("TARGET_FUNCTION_NAME", "fn")
    cd = MagicMock()
    cd.get_deployment.side_effect = RuntimeError("AccessDenied")
    out = hook.handler(_event(), _ctx(), codedeploy=cd, lam=MagicMock())
    assert out["status"] == "Failed" and out["version"] is None
    assert cd.put_lifecycle_event_hook_execution_status.call_args.kwargs["status"] == "Failed"


def test_handler_rollback_succeeds_without_warming(monkeypatch):
    # El rollback reusa el AppSpec del deployment fallido (TargetVersion = version mala).
    monkeypatch.setenv("TARGET_FUNCTION_NAME", "fn")
    cd = _codedeploy(creator="codeDeployRollback")
    lam = MagicMock()
    out = hook.handler(_event(), _ctx(), codedeploy=cd, lam=lam)
    assert out["status"] == "Succeeded" and out["rollback"] is True
    lam.invoke.assert_not_called()
    assert cd.put_lifecycle_event_hook_execution_status.call_args.kwargs["status"] == "Succeeded"


def test_budget_respects_lambda_remaining_time(monkeypatch):
    monkeypatch.setenv("PREWARM_TIMEOUT_S", "480")
    assert hook._budget_s(_ctx(900_000)) == 480
    assert hook._budget_s(_ctx(100_000)) == pytest.approx(100 - hook.REPORT_MARGIN_S)
    assert hook._budget_s(_ctx(1_000)) == 0


# ---------------------------------------------------------------- ruta warmup del handler online


def test_warmer_loads_in_background_without_blocking_past_budget(cfg):
    release = threading.Event()

    def slow_loader(settings):
        release.wait(5)
        return object(), {"model_version": "2"}

    warmer = ModelWarmer(ModelService(cfg, loader=slow_loader))
    first = warmer.warm(budget_s=0.05)
    assert first["model_loaded"] is False and first["loading"] is True
    release.set()
    second = warmer.warm(budget_s=5)
    assert second["model_loaded"] is True and second["model_version"] == "2"
    assert second["error"] is None


def test_warmer_reports_load_error_and_retries(cfg):
    calls = []

    def flaky(settings):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("mlflow caido")
        return object(), {"model_version": "2"}

    warmer = ModelWarmer(ModelService(cfg, loader=flaky))
    out = warmer.warm(budget_s=5)
    assert out["model_loaded"] is False and "mlflow caido" in out["error"]
    assert warmer.warm(budget_s=5)["model_loaded"] is True and len(calls) == 2


def test_budget_from_context():
    assert budget_from_context(_ctx(29_000)) == pytest.approx(26.0)
    assert budget_from_context(_ctx(1_000)) == 0.0
    assert budget_from_context(object()) == 20.0


def test_lambda_handler_routes_warmup_event(cfg, monkeypatch):
    from attrition.serving import lambda_handler as lh

    svc = ModelService(cfg, loader=lambda s: (object(), {"model_version": "2"}))
    monkeypatch.setattr(lh, "_warmer", ModelWarmer(svc))
    mangum = MagicMock()
    monkeypatch.setattr(lh, "_mangum", mangum)
    out = lh.handler({"warmup": True, "max_wait_s": 5}, _ctx(29_000))
    assert out["warmup"] is True and out["model_loaded"] is True and out["model_version"] == "2"
    mangum.assert_not_called()
    assert not lh.is_warmup_event({"warmup": "yes"}) and not lh.is_warmup_event([])
    lh.handler({"version": "2.0", "rawPath": "/health"}, _ctx())
    mangum.assert_called_once()
