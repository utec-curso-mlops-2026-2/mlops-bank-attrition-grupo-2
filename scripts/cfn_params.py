#!/usr/bin/env python3
"""Combina un archivo de parametros CloudFormation con overrides KEY=VALUE.

Uso:
    python scripts/cfn_params.py infra/parameters/batch.json ImageTag=abc123 > /tmp/params.json
    aws cloudformation deploy ... --parameter-overrides file:///tmp/params.json

Si el archivo no existe se usa <nombre>.example.json. Los overrides con valor vacio se ignoran.
Formato de entrada/salida: [{"ParameterKey": "...", "ParameterValue": "..."}].
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[0])
    if not path.exists():
        example = path.with_name(path.name.replace(".json", ".example.json"))
        if not example.exists():
            print(f"No existe {path} ni {example}", file=sys.stderr)
            return 1
        print(f"[cfn_params] usando {example} (copiar a {path} y ajustar)", file=sys.stderr)
        path = example
    params = {p["ParameterKey"]: p["ParameterValue"] for p in json.loads(path.read_text())}
    for item in argv[1:]:
        key, sep, value = item.partition("=")
        if not sep:
            print(f"Override invalido (esperado KEY=VALUE): {item}", file=sys.stderr)
            return 2
        if value != "":
            params[key] = value
    placeholders = [k for k, v in params.items() if "REPLACE" in str(v)]
    if placeholders:
        print(f"Parametros sin definir: {placeholders}", file=sys.stderr)
        return 1
    out = [{"ParameterKey": k, "ParameterValue": str(v)} for k, v in params.items()]
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
