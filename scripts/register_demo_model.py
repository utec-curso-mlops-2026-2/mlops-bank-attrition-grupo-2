#!/usr/bin/env python3
"""Registra una version NUEVA de `bank-attrition` en el Model Registry remoto (demo del canary).

Dos tipos (--kind):
- buena: re-registra los MISMOS artefactos de la version fuente (default: la de config/model.json).
  Mismas predicciones -> la alarma de calidad queda OK -> el canary se promueve.
- mala: envuelve el modelo fuente y DISTORSIONA la probabilidad hacia arriba:
      p' = floor + (1 - floor) * p        (default floor = 0.5 -> p' >= 0.5)
  Con el umbral de segmento alto = 0.35 (config.yaml), el 100 % de las predicciones cae en "alto"
  (v1 ~ 12-15 %). La API responde 200 (no hay 5XX ni errores Lambda), pero la alarma
  `model-high-risk` (tasa > max_high_risk_rate = 0.22) pasa a ALARM y CodeDeploy hace rollback.

Compatibilidad con la API: la Lambda carga con `mlflow.sklearn.load_model(models:/name/N)` y llama
`model.predict_proba(X)[:, 1]`. El wrapper `InflatedRiskModel` implementa `predict_proba` /
`predict` y se serializa con cloudpickle POR VALOR (la clase viaja dentro del pickle), asi la imagen
de la Lambda no necesita este script. El modelo interno (Pipeline sklearn) va por referencia.
Antes de registrar, el script guarda el modelo en un directorio temporal y lo recarga con
`mlflow.sklearn.load_model` en un proceso Python aislado (sin este script en el path) y predice
`examples/request.json`, igual que la API.

No mueve aliases (@champion / @challenger). Etiqueta la version con demo=<kind>.

Credenciales: MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD del entorno,
o si faltan se leen de los outputs del stack MLflow (TrackingUri, AuthSecretArn -> Secrets Manager)
y se dejan SOLO en os.environ de este proceso. Nunca se imprimen.

Uso:
    AWS_PROFILE=mlops-labs python scripts/register_demo_model.py --kind buena
    AWS_PROFILE=mlops-labs python scripts/register_demo_model.py --kind mala
    AWS_PROFILE=mlops-labs python scripts/register_demo_model.py --kind mala --dry-run  # valida
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_JSON = ROOT / "config" / "model.json"
EXAMPLE = ROOT / "examples" / "request.json"
KINDS = ("buena", "mala")
DEFAULT_FLOOR = 0.5
# Tags de la version fuente que NO se copian (son decisiones del registry, no de los artefactos).
SKIP_TAGS = {"validation_status", "promoted_to"}


class InflatedRiskModel:
    """Modelo "malo" para la demo: misma interfaz sklearn, probabilidades infladas.

    p' = floor + (1 - floor) * p  ->  monotona (no cambia el ranking) pero todo >= floor.
    Autocontenido (solo numpy) para que cloudpickle lo serialice por valor.
    """

    def __init__(self, base: Any, floor: float = DEFAULT_FLOOR) -> None:
        if not 0.0 <= floor < 1.0:
            raise ValueError("floor debe estar en [0, 1)")
        self.base = base
        self.floor = float(floor)
        self.classes_ = getattr(base, "classes_", np.array([0, 1]))
        n_features = getattr(base, "n_features_in_", None)
        if n_features is not None:
            self.n_features_in_ = n_features
        names = getattr(base, "feature_names_in_", None)
        if names is not None:
            self.feature_names_in_ = names

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.asarray(self.base.predict_proba(X), dtype="float64")[:, 1]
        p = np.clip(self.floor + (1.0 - self.floor) * p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype("int64")

    def __repr__(self) -> str:
        return f"InflatedRiskModel(floor={self.floor}, base={type(self.base).__name__})"


def inflate(p: float | np.ndarray, floor: float = DEFAULT_FLOOR) -> np.ndarray:
    """La misma distorsion que aplica InflatedRiskModel (para tests y para el resumen)."""
    return np.clip(floor + (1.0 - floor) * np.asarray(p, dtype="float64"), 0.0, 1.0)


def build_tags(kind: str, source_version: str, source_tags: dict[str, str], floor: float):
    tags = {k: v for k, v in source_tags.items() if k not in SKIP_TAGS}
    tags.update(
        {"demo": kind, "demo_source_version": str(source_version), "validation_status": "demo"}
    )
    if kind == "mala":
        tags["demo_distortion"] = f"p' = {floor:g} + {1 - floor:g} * p"
        tags["model_type"] = f"demo_inflated({source_tags.get('model_type', '?')})"
        for k in ("test_auc", "test_ks", "overfit_gap_auc", "test_gini", "test_capture_top10"):
            tags.pop(k, None)  # metricas del modelo fuente: no aplican al modelo distorsionado
    return tags


def build_description(kind: str, source_version: str, floor: float) -> str:
    if kind == "buena":
        return (
            f"DEMO canary (buena): mismos artefactos que v{source_version}. Debe promoverse. "
            "No usar como champion."
        )
    return (
        f"DEMO canary (mala): v{source_version} con probabilidad inflada p' = {floor:g} + "
        f"{1 - floor:g}*p (casi todo segmento 'alto'). Debe disparar la alarma model-high-risk "
        "y el rollback. No usar en produccion."
    )


def ensure_mlflow_env(region: str, mlflow_stack: str) -> None:
    """Completa MLFLOW_TRACKING_* desde el stack MLflow + Secrets Manager (sin imprimir nada)."""
    need_uri = not os.environ.get("MLFLOW_TRACKING_URI")
    need_auth = not os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if not (need_uri or need_auth):
        return
    import boto3

    outputs = {
        o["OutputKey"]: o["OutputValue"]
        for o in boto3.client("cloudformation", region_name=region)
        .describe_stacks(StackName=mlflow_stack)["Stacks"][0]
        .get("Outputs", [])
    }
    if need_uri:
        os.environ["MLFLOW_TRACKING_URI"] = outputs["TrackingUri"]
    if need_auth:
        secret = boto3.client("secretsmanager", region_name=region).get_secret_value(
            SecretId=outputs["AuthSecretArn"]
        )
        creds = json.loads(secret["SecretString"])
        os.environ["MLFLOW_TRACKING_USERNAME"] = creds["username"]
        os.environ["MLFLOW_TRACKING_PASSWORD"] = creds["password"]


# Se ejecuta en un proceso aparte con `python -I` (sin este script en sys.path): reproduce la carga
# de la API (mlflow.sklearn.load_model + model_features + predict_proba).
_CHECK_CODE = """
import json, sys
import pandas as pd
import mlflow.sklearn
from attrition.config import load_config
from attrition.features import model_features
from attrition.batch import assign_segment
model = mlflow.sklearn.load_model(sys.argv[1])
cfg = load_config(sys.argv[3])
req = json.load(open(sys.argv[2]))
cli = pd.DataFrame([req["cliente"]])
reqs = pd.DataFrame([{**r, "ID_CORRELATIVO": req["cliente"]["ID_CORRELATIVO"]}
                     for r in req["requerimientos"]])
X = model_features(cli, reqs, cfg.features, cfg.data, model)
p = float(model.predict_proba(X)[:, 1][0])
print(json.dumps({"model": repr(model)[:80], "prob": round(p, 6),
                  "segmento": str(assign_segment([p], cfg.scoring)[0])}))
"""


def check_like_api(model_dir: Path) -> dict[str, Any]:
    """Carga el modelo guardado como lo haria la API, en un proceso aislado."""
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1"}
    out = subprocess.run(  # noqa: S603 (comando fijo)
        [
            sys.executable,
            "-I",
            "-c",
            _CHECK_CODE,
            str(model_dir),
            str(EXAMPLE),
            str(ROOT / "config" / "config.yaml"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"el modelo no carga como en la API:\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def high_risk_rate(model: Any, floor: float | None) -> tuple[float, float, int] | None:
    """Tasa de 'alto' del modelo fuente y del distorsionado sobre el OOT local (si existe)."""
    clientes = ROOT / "data" / "raw" / "202408" / "oot_clientes_sample.csv"
    if not clientes.exists():
        return None
    import pandas as pd

    from attrition.config import load_config
    from attrition.features import model_features

    cfg = load_config(str(ROOT / "config" / "config.yaml"))
    cli = pd.read_csv(clientes)
    reqs_path = clientes.with_name("oot_requerimientos_sample.csv")
    reqs = pd.read_csv(reqs_path) if reqs_path.exists() else None
    X = model_features(
        cli.drop(columns=["ATTRITION"], errors="ignore"), reqs, cfg.features, cfg.data, model
    )
    p = model.predict_proba(X)[:, 1]
    alto = cfg.scoring.segments.alto
    p_new = inflate(p, floor) if floor is not None else p
    return float(np.mean(p >= alto)), float(np.mean(p_new >= alto)), len(p)


def main(argv: list[str] | None = None) -> int:
    model_cfg = json.loads(MODEL_JSON.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--name", default=model_cfg.get("name", "bank-attrition"))
    ap.add_argument("--source-version", default=str(model_cfg.get("version", "1")))
    ap.add_argument("--floor", type=float, default=DEFAULT_FLOOR, help="solo mala (0.5)")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument(
        "--mlflow-stack", default=os.environ.get("MLFLOW_STACK", "utec-bank-attrition-mlflow")
    )
    ap.add_argument("--experiment", default="bank-attrition-demo-canary")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="construye y valida el modelo (carga como la API) pero NO registra nada",
    )
    args = ap.parse_args(argv)
    if not 0.0 <= args.floor < 1.0:
        ap.error("--floor debe estar en [0, 1)")

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    ensure_mlflow_env(args.region, args.mlflow_stack)
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    client = MlflowClient()
    src = client.get_model_version(args.name, args.source_version)
    src_uri = f"models:/{args.name}/{src.version}"
    print(f"Fuente: {src_uri} (run {src.run_id}) -> registry {os.environ['MLFLOW_TRACKING_URI']}")
    tags = build_tags(args.kind, src.version, dict(src.tags or {}), args.floor)
    description = build_description(args.kind, src.version, args.floor)

    if args.kind == "buena":
        if args.dry_run:
            print(f"[dry-run] se registraria {args.name} con source={src.source} y tags {tags}")
            return 0
        mv = client.create_model_version(
            args.name, source=src.source, run_id=src.run_id, tags=tags, description=description
        )
    else:
        base = mlflow.sklearn.load_model(src_uri)
        bad = InflatedRiskModel(base, args.floor)
        rates = high_risk_rate(base, args.floor)
        if rates:
            print(
                f"Tasa 'alto' en OOT local ({rates[2]} clientes): v{src.version}={rates[0]:.1%} -> "
                f"mala={rates[1]:.1%} (umbral de la alarma: {model_cfg.get('max_high_risk_rate')})"
            )
        signature = None
        try:
            signature = mlflow.models.get_model_info(src_uri).signature
        except Exception:  # la firma es informativa; sin ella la API funciona igual
            signature = None
        from attrition.train import pip_requirements

        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "model"
            mlflow.sklearn.save_model(
                bad,
                str(local),
                serialization_format="cloudpickle",
                signature=signature,
                pip_requirements=pip_requirements(),
            )
            check = check_like_api(local)
            print(f"Chequeo de carga como la API (proceso aislado): {check}")
        if args.dry_run:
            print("[dry-run] modelo valido; no se registro nada.")
            return 0
        mlflow.set_experiment(args.experiment)
        with mlflow.start_run(run_name=f"demo-canary-mala-from-v{src.version}") as run:
            mlflow.set_tags({"demo": "mala", "demo_source_version": str(src.version)})
            mlflow.log_params({"floor": args.floor, "source_model_uri": src_uri})
            info = mlflow.sklearn.log_model(
                bad,
                name="model",
                serialization_format="cloudpickle",
                signature=signature,
                pip_requirements=pip_requirements(),
            )
        tags["source_run_id"] = run.info.run_id
        mv = client.create_model_version(
            args.name,
            source=info.model_uri,
            run_id=run.info.run_id,
            tags=tags,
            description=description,
        )

    print(f"\nRegistrada {args.name} v{mv.version} (demo={args.kind}). Aliases sin cambios.")
    print(f"Siguiente paso: make canary-demo VERSION={mv.version}")
    print(f"NEW_VERSION={mv.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
