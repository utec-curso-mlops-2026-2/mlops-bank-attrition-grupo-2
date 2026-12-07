#!/usr/bin/env python3
"""Lanza el canary de un modelo SIN pasar por un PR (terminal 3 de la demo en vivo).

Hace `cloudformation update-stack` del stack online reutilizando la plantilla y TODOS los parametros
desplegados (UsePreviousValue: imagen, MLflow, throttling, umbrales...) salvo:
- ModelVersion = --version N  (nueva version publicada de la Lambda con MODEL_VERSION=N)
- DeploymentPreference = CodeDeployDefault.LambdaCanary10Percent10Minutes (10 min: la alarma de
  calidad necesita 2 minutos seguidos con >= 30 predicciones de la version nueva para decidir).

Que pasa despues (UpdatePolicy CodeDeployLambdaAliasUpdate del alias `live` en online.yaml):
- CloudFormation crea un deployment de CodeDeploy que manda 10 % del trafico a la version nueva y
  vigila las alarmas api-5xx, online-lambda-errors y online-model-high-risk (esta ultima ya apunta a
  ModelVersion=N porque se actualiza en el mismo update).
- Si una alarma pasa a ALARM: CodeDeploy detiene el deployment y devuelve el 100 % a la version
  anterior; el update del stack FALLA y CloudFormation hace rollback automatico de todo el stack
  (ModelVersion y DeploymentPreference vuelven a sus valores previos). No hay que hacer nada.
- Si no hay alarmas en 10 min: 100 % a la version nueva y el stack queda en UPDATE_COMPLETE con
  ModelVersion=N. Produccion sigue en N hasta `make canary-restore` (vuelve a config/model.json con
  AllAtOnce) o hasta el proximo CD desde master (que tambien usa config/model.json).

Pre-calentamiento (--prewarm, default ON): en cuanto se publica la version nueva de la Lambda, la
invoca directo (no pasa por el alias `live`, no cuenta para las alarmas de 5XX/errores del alias)
con un POST /predict de examples/request.json, para que el canary no arranque con cold starts de
~20 s (el timeout de la API es 29 s).

Uso:
    AWS_PROFILE=mlops-labs python scripts/canary_demo.py --version 2
    AWS_PROFILE=mlops-labs python scripts/canary_demo.py --version 1 \
        --preference CodeDeployDefault.LambdaAllAtOnce --no-prewarm      # = make canary-restore
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "request.json"
CANARY_10MIN = "CodeDeployDefault.LambdaCanary10Percent10Minutes"
OVERRIDES = ("ModelVersion", "DeploymentPreference")


def build_parameters(current: list[dict[str, str]], version: str, preference: str) -> list[dict]:
    """Parametros: UsePreviousValue en todos salvo ModelVersion y DeploymentPreference."""
    params: list[dict[str, Any]] = [
        {"ParameterKey": p["ParameterKey"], "UsePreviousValue": True}
        for p in current
        if p["ParameterKey"] not in OVERRIDES
    ]
    params.append({"ParameterKey": "ModelVersion", "ParameterValue": str(version)})
    params.append({"ParameterKey": "DeploymentPreference", "ParameterValue": preference})
    return params


def param_value(current: list[dict[str, str]], key: str) -> str | None:
    for p in current:
        if p["ParameterKey"] == key:
            return p.get("ParameterValue")
    return None


def predict_event(body: dict[str, Any]) -> dict[str, Any]:
    """Evento API Gateway HTTP API (payload 2.0) de POST /predict, para invocar la Lambda."""
    return {
        "version": "2.0",
        "routeKey": "POST /predict",
        "rawPath": "/predict",
        "rawQueryString": "",
        "headers": {"content-type": "application/json", "x-request-id": "canary-prewarm"},
        "requestContext": {
            "accountId": "demo",
            "apiId": "prewarm",
            "domainName": "prewarm.local",
            "http": {
                "method": "POST",
                "path": "/predict",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "canary-demo-prewarm",
            },
            "requestId": "canary-prewarm",
            "routeKey": "POST /predict",
            "stage": "$default",
            "timeEpoch": int(time.time() * 1000),
        },
        "body": json.dumps(body),
        "isBase64Encoded": False,
    }


def find_new_version(lam: Any, function: str, model_version: str, after: int) -> str | None:
    """Version publicada de la Lambda (> after) cuyo MODEL_VERSION es el del canary."""
    found = None
    for page in lam.get_paginator("list_versions_by_function").paginate(FunctionName=function):
        for v in page.get("Versions", []):
            if v["Version"] == "$LATEST" or int(v["Version"]) <= after:
                continue
            env = (v.get("Environment") or {}).get("Variables") or {}
            if env.get("MODEL_VERSION") == str(model_version):
                found = v["Version"] if found is None else max(found, v["Version"], key=int)
    return found


def prewarm(lam: Any, function: str, model_version: str, after: int, timeout_s: float) -> None:
    print(
        f"Pre-calentando: esperando la version nueva de {function} con modelo v{model_version}..."
    )
    deadline = time.monotonic() + timeout_s
    version = None
    while time.monotonic() < deadline and version is None:
        version = find_new_version(lam, function, model_version, after)
        if version is None:
            time.sleep(3)
    if version is None:
        print("  (no aparecio a tiempo; el canary arrancara con cold start, sigue igual)")
        return
    payload = json.dumps(predict_event(json.loads(EXAMPLE.read_text()))).encode()
    t0 = time.monotonic()
    try:
        resp = lam.invoke(FunctionName=function, Qualifier=version, Payload=payload)
        out = json.loads(resp["Payload"].read() or b"{}")
        body = json.loads(out.get("body") or "{}")
        print(
            f"  Lambda version {version}: HTTP {out.get('statusCode')} · modelo "
            f"v{body.get('version_modelo', '?')} · segmento {body.get('segmento_riesgo', '?')} · "
            f"{time.monotonic() - t0:.1f} s"
        )
    except Exception as exc:  # el pre-calentamiento es opcional: nunca bloquea la demo
        print(f"  (pre-calentamiento fallo: {type(exc).__name__}; el canary sigue igual)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--version", required=True, help="version del registry a desplegar")
    ap.add_argument("--preference", default=CANARY_10MIN)
    ap.add_argument("--project", default=os.environ.get("PROJECT_NAME", "utec-bank-attrition"))
    ap.add_argument("--env", default=os.environ.get("ENV_NAME", "prod"))
    ap.add_argument("--stack", default=os.environ.get("ONLINE_STACK", ""))
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument("--prewarm", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(argv)
    if not args.version.isdigit():
        ap.error("--version debe ser un numero de version del registry")

    import boto3

    session = boto3.Session(region_name=args.region)
    cfn = session.client("cloudformation")
    lam = session.client("lambda")
    stack_name = args.stack or f"{args.project}-online"
    function = f"{args.project}-{args.env}-online"

    stack = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]
    status = stack["StackStatus"]
    if status.endswith("_IN_PROGRESS"):
        print(f"El stack {stack_name} esta en {status}: esperar a que termine.", file=sys.stderr)
        return 2
    current = stack.get("Parameters", [])
    served = param_value(current, "ModelVersion")
    if served == args.version:
        print(f"El stack {stack_name} ya sirve el modelo v{served}: no hay canary que lanzar.")
        return 0
    live_before = int(lam.get_alias(FunctionName=function, Name="live")["FunctionVersion"])

    print(
        f"update-stack {stack_name}: ModelVersion {served} -> {args.version} · "
        f"{args.preference} · resto de parametros e imagen sin cambios "
        f"(ImageTag={param_value(current, 'ImageTag')})"
    )
    cfn.update_stack(
        StackName=stack_name,
        UsePreviousTemplate=True,
        Parameters=build_parameters(current, args.version, args.preference),
        Capabilities=["CAPABILITY_IAM"],
    )
    print("Update lanzado. En las otras terminales:")
    print("  T1: make traffic-live            (una linea por request con el modelo que responde)")
    print("  T2: make canary-watch            (estado del canary + alarmas cada 5 s)")
    if args.preference == CANARY_10MIN:
        print(
            "Esperado: ~1-2 min de CloudFormation hasta que arranca el canary; 10 % a la version "
            "nueva por 10 min.\n  buena -> 'Canary terminado: promoted' (~12 min). "
            "mala -> model-high-risk en ALARM a los ~3-5 min -> rollback automatico."
        )
    if args.prewarm:
        prewarm(lam, function, args.version, live_before, timeout_s=300)
    print(
        "Despues de una promocion, produccion queda en el modelo nuevo: volver con "
        "`make canary-restore` (o el proximo CD desde master)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
