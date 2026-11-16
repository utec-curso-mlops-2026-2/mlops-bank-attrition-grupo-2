"""Configuracion de MLflow y tags de trazabilidad (git, datos, autor, version)."""

from __future__ import annotations

import getpass
import os
import subprocess
from typing import Any

from attrition.config import Settings


def git_commit() -> str:
    """GITHUB_SHA (CI) > `git rev-parse HEAD` > `unknown`."""
    sha = os.environ.get("GITHUB_SHA") or os.environ.get("GIT_COMMIT")
    if sha:
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def author() -> str:
    for var in ("MLFLOW_AUTHOR", "GITHUB_ACTOR", "USER", "USERNAME"):
        if os.environ.get(var):
            return os.environ[var]
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return "unknown"


def base_tags(cfg: Settings, data_version: str | None = None, **extra: Any) -> dict[str, str]:
    tags = {
        "project": cfg.project.name,
        "pipeline_version": cfg.project.pipeline_version,
        "git_commit": git_commit(),
        "author": author(),
        "mlflow.user": author(),
    }
    if data_version:
        tags["data_version"] = data_version
    tags.update({k: str(v) for k, v in extra.items()})
    return tags


def setup_mlflow(cfg: Settings) -> str:
    """Fija tracking URI (+ registry) y crea/selecciona el experimento. Devuelve experiment_id."""
    import mlflow

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_registry_uri(cfg.mlflow.tracking_uri)
    exp = mlflow.get_experiment_by_name(cfg.mlflow.experiment_name)
    if exp is None:
        exp_id = mlflow.create_experiment(
            cfg.mlflow.experiment_name, artifact_location=cfg.mlflow.artifact_location
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id
