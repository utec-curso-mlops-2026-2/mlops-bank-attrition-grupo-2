"""Hook BeforeAllowTraffic de CodeDeploy: pre-calienta la version NUEVA antes del canary.

CodeDeploy lo invoca despues de publicar la version nueva de la Lambda online y ANTES de mover
trafico del alias `live` (en Canary, Linear y AllAtOnce). El hook:

1. Lee la version destino del AppSpec del deployment (`get_deployment` +
   `get_application_revision` -> `TargetVersion`). En un deployment de ROLLBACK no calienta nada y
   responde Succeeded al instante (el rollback vuelve a la version anterior, ya caliente).
2. Invoca esa version directo (`Qualifier=<version>`, no el alias: sus errores/timeouts no cuentan
   en la alarma `online-lambda-errors`, que mira `Resource=<fn>:live`) con `{"warmup": true}`,
   en paralelo desde `PREWARM_CONCURRENCY` workers (= entornos calientes), reintentando con backoff
   hasta que cada uno responde `model_loaded: true` o se acaba `PREWARM_TIMEOUT_S`.
3. Reporta `Succeeded` (CodeDeploy empieza a mover trafico) o `Failed` (CodeDeploy falla el
   deployment SIN mandar trafico; CloudFormation hace rollback del stack).

Siempre reporta un estado (try/finally): si no, CodeDeploy esperaria 1 h al hook.

Incidente que lo motivo: docs/incidentes/2026-12-08-rollback-cold-start.md.

Este modulo solo importa boto3 (el init del hook es liviano aunque use la imagen online).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from attrition.logging_utils import get_logger, setup_logging

log = get_logger("attrition.prewarm_hook")

DEFAULT_TIMEOUT_S = 480.0
DEFAULT_CONCURRENCY = 3
REPORT_MARGIN_S = 45.0  # tiempo reservado para la ultima invocacion (<= 29 s) y el reporte
_TARGET_RE = re.compile(r"""["']?TargetVersion["']?\s*:\s*["']?(\d+)""")


def _revision_content(revision: dict[str, Any]) -> str | None:
    return (revision.get("appSpecContent") or {}).get("content") or (
        revision.get("string") or {}
    ).get("content")


def appspec_content(codedeploy: Any, deployment_info: dict[str, Any]) -> str:
    """AppSpec del deployment. `get_deployment` solo trae el sha256 de la revision (tipo String,
    la que registra CloudFormation): el contenido sale de `get_application_revision`."""
    revision = deployment_info.get("revision") or {}
    content = _revision_content(revision)
    if not content and revision:
        resp = codedeploy.get_application_revision(
            applicationName=deployment_info["applicationName"], revision=revision
        )
        content = _revision_content(resp.get("revision") or {})
    if not content:
        raise ValueError(f"Deployment sin AppSpec (revisionType={revision.get('revisionType')})")
    return content


def target_version(content: str) -> str:
    """Version destino (`TargetVersion`) del AppSpec (JSON o YAML) de un deployment Lambda."""
    try:
        spec = json.loads(content)
    except json.JSONDecodeError:
        spec = None
    if isinstance(spec, dict):
        for resource in spec.get("Resources") or []:
            for body in (resource or {}).values():
                version = ((body or {}).get("Properties") or {}).get("TargetVersion")
                if version is not None and str(version).isdigit():
                    return str(version)
    match = _TARGET_RE.search(content)  # AppSpec en YAML
    if match:
        return match.group(1)
    raise ValueError("No se encontro TargetVersion en el AppSpec del deployment")


def is_rollback(deployment_info: dict[str, Any]) -> bool:
    """Deployment de rollback automatico: reusa el AppSpec del deployment fallido (TargetVersion =
    la version MALA) pero devuelve el trafico a la anterior. Nunca se debe bloquear."""
    rollback = deployment_info.get("rollbackInfo") or {}
    return deployment_info.get("creator") == "codeDeployRollback" or bool(
        rollback.get("rollbackTriggeringDeploymentId")
    )


def invoke_warmup(lam: Any, function: str, version: str, max_wait_s: float) -> dict[str, Any]:
    """Una invocacion sincrona de la version. Devuelve el payload o `{"error": ...}`."""
    resp = lam.invoke(
        FunctionName=function,
        Qualifier=version,
        InvocationType="RequestResponse",
        Payload=json.dumps({"warmup": True, "max_wait_s": max_wait_s}).encode(),
    )
    raw = resp["Payload"].read()
    try:
        payload = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        payload = {"raw": raw[:500].decode(errors="replace")}
    if resp.get("FunctionError"):
        # Timeout / excepcion no manejada: el entorno se reinicia; se reintenta.
        return {"error": f"FunctionError={resp['FunctionError']}", "payload": payload}
    return payload if isinstance(payload, dict) else {"error": "payload inesperado"}


def warm_one(
    lam: Any,
    function: str,
    version: str,
    deadline: float,
    worker: int,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    max_wait_s: float = 25.0,
) -> dict[str, Any]:
    """Invoca hasta `model_loaded: true` o hasta `deadline`. Backoff solo ante errores."""
    attempts, backoff = 0, 2.0
    last: dict[str, Any] = {}
    while clock() < deadline:
        attempts += 1
        try:
            last = invoke_warmup(lam, function, version, max_wait_s)
        except Exception as exc:  # throttling, version en Pending, red...
            last = {"error": f"{type(exc).__name__}: {exc}"}
        log.info(
            "prewarm intento",
            extra={"worker": worker, "attempt": attempts, "version": version, "result": last},
        )
        if last.get("model_loaded") is True:
            return {"worker": worker, "ok": True, "attempts": attempts, "result": last}
        if last.get("error") and not last.get("loading"):
            sleep(min(backoff, max(0.0, deadline - clock())))
            backoff = min(backoff * 1.5, 15.0)
        else:
            sleep(1.0)  # sigue cargando: volver rapido (el hilo de carga solo avanza invocando)
    return {"worker": worker, "ok": False, "attempts": attempts, "result": last}


def prewarm(
    lam: Any,
    function: str,
    version: str,
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[bool, list[dict[str, Any]]]:
    """Calienta `concurrency` entornos de la version en paralelo. OK si TODOS cargaron el modelo."""
    concurrency = max(1, int(concurrency))
    deadline = clock() + max(0.0, timeout_s)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(warm_one, lam, function, version, deadline, i, clock=clock, sleep=sleep)
            for i in range(concurrency)
        ]
        results = [f.result() for f in futures]
    return all(r["ok"] for r in results), results


def _budget_s(context: Any) -> float:
    timeout_s = float(os.environ.get("PREWARM_TIMEOUT_S", DEFAULT_TIMEOUT_S))
    get_remaining = getattr(context, "get_remaining_time_in_millis", None)
    if callable(get_remaining):
        timeout_s = min(timeout_s, get_remaining() / 1000.0 - REPORT_MARGIN_S)
    return max(0.0, timeout_s)


def handler(
    event: dict[str, Any],
    context: Any,
    *,
    codedeploy: Any = None,
    lam: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    setup_logging()
    deployment_id = event["DeploymentId"]
    execution_id = event["LifecycleEventHookExecutionId"]
    if codedeploy is None or lam is None:
        import boto3
        from botocore.config import Config

        codedeploy = codedeploy or boto3.client("codedeploy")
        # Sin reintentos de botocore (los maneja warm_one) y read_timeout > timeout de la Lambda.
        lam = lam or boto3.client(
            "lambda",
            config=Config(read_timeout=70, connect_timeout=10, retries={"max_attempts": 1}),
        )
    function = os.environ["TARGET_FUNCTION_NAME"]
    concurrency = int(os.environ.get("PREWARM_CONCURRENCY", DEFAULT_CONCURRENCY))
    status, version, results = "Failed", None, []
    try:
        info = codedeploy.get_deployment(deploymentId=deployment_id)["deploymentInfo"]
        if is_rollback(info):
            log.info(
                "prewarm omitido: deployment de rollback", extra={"deployment_id": deployment_id}
            )
            status = "Succeeded"
            return {"status": status, "version": None, "workers": [], "rollback": True}
        version = target_version(appspec_content(codedeploy, info))
        log.info(
            "prewarm inicio",
            extra={"deployment_id": deployment_id, "function": function, "version": version},
        )
        ok, results = prewarm(
            lam,
            function,
            version,
            concurrency=concurrency,
            timeout_s=_budget_s(context),
            sleep=sleep,
        )
        status = "Succeeded" if ok else "Failed"
    except Exception:
        log.exception("prewarm: error inesperado", extra={"deployment_id": deployment_id})
    finally:
        codedeploy.put_lifecycle_event_hook_execution_status(
            deploymentId=deployment_id,
            lifecycleEventHookExecutionId=execution_id,
            status=status,
        )
        log.info(
            "prewarm fin",
            extra={
                "deployment_id": deployment_id,
                "version": version,
                "status": status,
                "workers": results,
            },
        )
    return {"status": status, "version": version, "workers": results}
