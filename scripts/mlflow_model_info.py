#!/usr/bin/env python3
"""Imprime info del Model Registry de MLflow para los workflows de GitHub Actions.

Uso:
    python scripts/mlflow_model_info.py [--name bank-attrition] [--alias champion]
        [--github-output] [--json out.json]

Escribe `latest_version`, `alias_version`, `run_id` y metricas del run en $GITHUB_OUTPUT
(con --github-output) para pasarlos entre jobs. Requiere MLFLOW_TRACKING_URI (y opcionalmente
MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD) en el entorno. No imprime secretos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=os.getenv("MODEL_NAME", "bank-attrition"))
    parser.add_argument("--alias", default=os.getenv("MODEL_ALIAS", "champion"))
    parser.add_argument("--github-output", action="store_true")
    parser.add_argument("--json", dest="json_path")
    args = parser.parse_args()

    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    info: dict[str, object] = {"model_name": args.name, "alias": args.alias}

    versions = client.search_model_versions(f"name='{args.name}'")
    if not versions:
        print(f"No hay versiones registradas para {args.name}", file=sys.stderr)
        return 1
    latest = max(versions, key=lambda v: int(v.version))
    info["latest_version"] = latest.version
    info["latest_run_id"] = latest.run_id

    try:
        aliased = client.get_model_version_by_alias(args.name, args.alias)
        info["alias_version"] = aliased.version
        info["alias_run_id"] = aliased.run_id
    except MlflowException:
        info["alias_version"] = ""
        info["alias_run_id"] = ""

    try:
        run = client.get_run(latest.run_id)
        info["latest_metrics"] = {k: round(v, 6) for k, v in run.data.metrics.items()}
    except MlflowException:
        info["latest_metrics"] = {}

    text = json.dumps(info, indent=2, sort_keys=True)
    print(text)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")

    if args.github_output and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            for key in ("latest_version", "latest_run_id", "alias_version", "alias_run_id"):
                fh.write(f"{key}={info[key]}\n")
            fh.write(f"latest_metrics={json.dumps(info['latest_metrics'])}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
