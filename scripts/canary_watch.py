#!/usr/bin/env python3
"""Monitor en vivo del canary del modelo (terminal 2 de la demo). SOLO LECTURA (boto3).

Cada ~5 s imprime una linea con:
- el ultimo deployment de CodeDeploy del grupo `live` (id + estado),
- el reparto del alias `live` de la Lambda, traducido a version del MODELO (cada version publicada
  de la Lambda guarda MODEL_VERSION en su entorno y en su Description),
- el estado del stack online de CloudFormation,
- el estado de las 3 alarmas que vigila CodeDeploy (5XX, errores Lambda, calidad del modelo).

Ejemplo:
    19:42:05 · Canary: InProgress · live: v1 90% / v3 10% · api-5xx: OK · lambda-errors: OK ·
    model-high-risk: ALARM · stack: UPDATE_IN_PROGRESS

Termina con `Canary terminado: promoted` o `Canary terminado: rolled_back` y el modelo que queda
sirviendo; luego espera a que el stack termine (UPDATE_COMPLETE / UPDATE_ROLLBACK_COMPLETE).

Por defecto espera un deployment NUEVO (creado despues de arrancar el monitor): se puede abrir antes
de `make canary-demo`. `--current` sigue el ultimo deployment existente.

Uso:
    AWS_PROFILE=mlops-labs python scripts/canary_watch.py [--interval 5] [--current]
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import time
from collections.abc import Callable
from typing import Any

TERMINAL = {"Succeeded": "promoted", "Failed": "rolled_back", "Stopped": "rolled_back"}
ALARMS = (
    ("api-5xx", "{p}-{e}-api-5xx"),
    ("lambda-errors", "{p}-{e}-online-lambda-errors"),
    ("model-high-risk", "{p}-{e}-online-model-high-risk"),
)
_DESC_MODEL = re.compile(r"model \S+?/(\d+)")


def model_from_config(config: dict[str, Any]) -> str:
    """Version del modelo de una version publicada de la Lambda (MODEL_VERSION o Description)."""
    env = (config.get("Environment") or {}).get("Variables") or {}
    if env.get("MODEL_VERSION"):
        return str(env["MODEL_VERSION"])
    match = _DESC_MODEL.search(config.get("Description") or "")
    if match:
        return match.group(1)
    if env.get("MODEL_ALIAS"):
        return f"@{env['MODEL_ALIAS']}"
    return "?"


def alias_weights(alias: dict[str, Any]) -> list[tuple[str, float]]:
    """[(version_lambda, peso)] del alias: version principal = 1 - suma de pesos adicionales."""
    extra = ((alias.get("RoutingConfig") or {}).get("AdditionalVersionWeights")) or {}
    main = str(alias["FunctionVersion"])
    weights = [(main, 1.0 - sum(float(w) for w in extra.values()))]
    weights += [(str(v), float(w)) for v, w in extra.items() if float(w) > 0]
    return weights


def format_routing(weights: list[tuple[str, float]], model_of: Callable[[str], str]) -> str:
    """'v1 90% / v3 10%' (versiones del MODELO; si dos versiones Lambda sirven el mismo modelo se
    distinguen con el numero de version Lambda)."""
    models = [model_of(v) for v, _ in weights]
    dup = len(set(models)) < len(models)
    parts = []
    for (fn_version, weight), model in zip(weights, models, strict=True):
        label = f"v{model}" + (f" (λ{fn_version})" if dup else "")
        parts.append(f"{label} {weight:.0%}")
    return " / ".join(parts)


def format_line(
    now: dt.datetime,
    deployment_status: str,
    routing: str,
    alarms: dict[str, str],
    stack_status: str,
) -> str:
    alarm_txt = " · ".join(f"{name}: {alarms.get(name, '?')}" for name, _ in ALARMS)
    return (
        f"{now:%H:%M:%S} · Canary: {deployment_status} · live: {routing} · {alarm_txt} · "
        f"stack: {stack_status}"
    )


def outcome(deployment: dict[str, Any]) -> str | None:
    """promoted / rolled_back cuando el deployment termino; None si sigue en curso."""
    return TERMINAL.get(deployment.get("status", ""))


def pick_latest(deployments: list[dict[str, Any]], since: dt.datetime | None) -> dict | None:
    """Deployment mas reciente (createTime); con `since`, solo los creados despues."""
    cands = [d for d in deployments if since is None or d["createTime"] >= since]
    return max(cands, key=lambda d: d["createTime"]) if cands else None


class Watcher:
    def __init__(self, session: Any, project: str, env: str, stack: str) -> None:
        self.cd = session.client("codedeploy")
        self.lam = session.client("lambda")
        self.cw = session.client("cloudwatch")
        self.cfn = session.client("cloudformation")
        self.app = f"{project}-{env}-online"
        self.function = f"{project}-{env}-online"
        self.stack = stack
        self.alarm_names = {short: tpl.format(p=project, e=env) for short, tpl in ALARMS}
        self._model_cache: dict[str, str] = {}
        self._last_alarm: dict[str, str] = {}

    def model_of(self, fn_version: str) -> str:
        if fn_version not in self._model_cache:
            cfg = self.lam.get_function_configuration(
                FunctionName=self.function, Qualifier=fn_version
            )
            self._model_cache[fn_version] = model_from_config(cfg)
        return self._model_cache[fn_version]

    def latest_deployment(self, since: dt.datetime | None) -> dict[str, Any] | None:
        ids = self.cd.list_deployments(applicationName=self.app, deploymentGroupName="live").get(
            "deployments", []
        )[:10]
        if not ids:
            return None
        infos = self.cd.batch_get_deployments(deploymentIds=ids).get("deploymentsInfo", [])
        return pick_latest(infos, since)

    def routing(self) -> tuple[str, list[tuple[str, float]]]:
        alias = self.lam.get_alias(FunctionName=self.function, Name="live")
        weights = alias_weights(alias)
        return format_routing(weights, self.model_of), weights

    def alarms(self) -> tuple[dict[str, str], list[str]]:
        resp = self.cw.describe_alarms(AlarmNames=list(self.alarm_names.values()))
        by_name = {a["AlarmName"]: a for a in resp.get("MetricAlarms", [])}
        states: dict[str, str] = {}
        changes: list[str] = []
        for short, full in self.alarm_names.items():
            alarm = by_name.get(full)
            state = alarm["StateValue"] if alarm else "N/A"
            states[short] = state
            prev = self._last_alarm.get(short)
            if alarm and prev is not None and prev != state:
                changes.append(f"   ↳ {short}: {prev} -> {state}: {alarm.get('StateReason', '')}")
            self._last_alarm[short] = state
        return states, changes

    def stack_status(self) -> str:
        try:
            return self.cfn.describe_stacks(StackName=self.stack)["Stacks"][0]["StackStatus"]
        except Exception as exc:  # stack inexistente / permisos
            return f"? ({type(exc).__name__})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--project", default=os.environ.get("PROJECT_NAME", "utec-bank-attrition"))
    ap.add_argument("--env", default=os.environ.get("ENV_NAME", "prod"))
    ap.add_argument("--stack", default=os.environ.get("ONLINE_STACK", ""))
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument("--current", action="store_true", help="seguir el ultimo deployment existente")
    ap.add_argument("--timeout-min", type=float, default=30.0, help="corte de seguridad (30)")
    args = ap.parse_args(argv)

    import boto3

    stack = args.stack or f"{args.project}-online"
    w = Watcher(boto3.Session(region_name=args.region), args.project, args.env, stack)
    since = None if args.current else dt.datetime.now(dt.UTC) - dt.timedelta(seconds=30)
    print(
        f"Monitor del canary · app {w.app} / grupo live · stack {stack} · cada {args.interval:g}s "
        "(Ctrl-C para salir)"
    )
    deadline = time.monotonic() + args.timeout_min * 60
    deployment_id = None
    try:
        while time.monotonic() < deadline:
            now = dt.datetime.now()
            dep = w.latest_deployment(since)
            routing, _ = w.routing()
            alarms, changes = w.alarms()
            stack_status = w.stack_status()
            if dep is None:
                status = "esperando deployment nuevo (lanzar make canary-demo VERSION=N)"
            else:
                if dep["deploymentId"] != deployment_id:
                    deployment_id = dep["deploymentId"]
                    print(
                        f"Deployment {deployment_id} ({dep.get('deploymentConfigName', '?')}) "
                        f"creado {dep['createTime']:%H:%M:%S}"
                    )
                status = dep["status"]
            print(format_line(now, status, routing, alarms, stack_status), flush=True)
            for line in changes:
                print(line, flush=True)
            if dep is not None and outcome(dep):
                result = outcome(dep)
                reason = (dep.get("errorInformation") or {}).get("message", "")
                print(f"\nCanary terminado: {result}" + (f" · {reason}" if reason else ""))
                time.sleep(2)
                routing, weights = w.routing()
                print(f"Modelo sirviendo en live: {routing} (Lambda version {weights[0][0]})")
                while "IN_PROGRESS" in (s := w.stack_status()):
                    print(f"{dt.datetime.now():%H:%M:%S} · stack: {s}", flush=True)
                    time.sleep(args.interval)
                print(f"Stack {stack}: {w.stack_status()}")
                return 0 if result == "promoted" else 3
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nMonitor detenido (el canary sigue su curso en AWS).")
        return 130
    print("Timeout del monitor.")
    return 4


if __name__ == "__main__":
    sys.exit(main())
