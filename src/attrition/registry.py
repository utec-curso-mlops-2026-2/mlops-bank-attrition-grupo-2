"""Model Registry: registro, aliases (challenger/champion), compuerta de validacion y promocion."""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, field
from typing import Any

from attrition.config import GateConfig, Settings
from attrition.logging_utils import get_logger

log = get_logger(__name__)

GATE_METRICS = (
    "test_auc",
    "test_ks",
    "overfit_gap_auc",
    "test_gini",
    "test_capture_top10",
    "test_capture_top20",
    "test_precision_top20",
    "test_ece",
    "test_brier",
    "valid_auc",
)


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class PromotionResult:
    model_name: str
    challenger_version: str | None
    champion_version_before: str | None
    champion_version_after: str | None
    gate: GateResult
    promoted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_gate(metrics: dict[str, float], gate: GateConfig) -> GateResult:
    """Compuerta de calidad minima (pura, testeable)."""
    reasons: list[str] = []
    auc = metrics.get("test_auc")
    ks = metrics.get("test_ks")
    gap = metrics.get("overfit_gap_auc")
    if auc is None or auc < gate.auc_min:
        reasons.append(f"test_auc={auc} < auc_min={gate.auc_min}")
    if ks is None or ks < gate.ks_min:
        reasons.append(f"test_ks={ks} < ks_min={gate.ks_min}")
    if gap is not None and gap > gate.max_overfit_gap:
        reasons.append(f"overfit_gap_auc={gap:.4f} > max_overfit_gap={gate.max_overfit_gap}")
    ece = metrics.get("test_ece")
    # Versiones previas a la calibracion no traen test_ece: no se les exige (retrocompatible)
    if gate.max_ece is not None and ece is not None and ece > gate.max_ece:
        reasons.append(f"test_ece={ece:.4f} > max_ece={gate.max_ece}")
    return GateResult(passed=not reasons, reasons=reasons)


def beats_champion(
    challenger: dict[str, float], champion: dict[str, float] | None, gate: GateConfig
) -> tuple[bool, str]:
    """El challenger debe superar ESTRICTAMENTE al champion en `gate.metric`
    (y por al menos `min_improvement`). Un empate no promueve."""
    if champion is None:
        return True, "no existe champion"
    c_new, c_old = challenger.get(gate.metric), champion.get(gate.metric)
    if c_old is None:
        return True, f"champion sin metrica {gate.metric}"
    if c_new is None:
        return False, f"challenger sin metrica {gate.metric}"
    if c_new > c_old and c_new - c_old >= gate.min_improvement:
        return True, f"{gate.metric}: {c_new:.4f} vs champion {c_old:.4f}"
    return False, f"{gate.metric}: {c_new:.4f} no supera champion {c_old:.4f}"


# --------------------------------------------------------------------------- MLflow I/O
def get_client(cfg: Settings) -> Any:
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=cfg.mlflow.tracking_uri, registry_uri=cfg.mlflow.tracking_uri)


def get_version_by_alias(client: Any, name: str, alias: str) -> Any | None:
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def version_metrics(client: Any, mv: Any) -> dict[str, float]:
    """Metricas de una version: tags de la version, y si faltan, metricas del run de origen."""
    metrics: dict[str, float] = {}
    for key in GATE_METRICS:
        if key in (mv.tags or {}):
            with contextlib.suppress(TypeError, ValueError):
                metrics[key] = float(mv.tags[key])
    if len(metrics) < len(GATE_METRICS) and getattr(mv, "run_id", None):
        run_metrics = client.get_run(mv.run_id).data.metrics
        for key in GATE_METRICS:
            if key not in metrics and key in run_metrics:
                metrics[key] = float(run_metrics[key])
    return metrics


def register_version(
    client: Any,
    cfg: Settings,
    model_uri: str,
    run_id: str,
    metrics: dict[str, float],
    tags: dict[str, str],
) -> Any:
    """Registra una nueva version y le asigna el alias challenger."""
    import mlflow

    name = cfg.registry.model_name
    mv = mlflow.register_model(model_uri, name, tags=tags)
    for key in GATE_METRICS:
        if key in metrics:
            client.set_model_version_tag(name, mv.version, key, f"{metrics[key]:.6f}")
    client.set_model_version_tag(name, mv.version, "source_run_id", run_id)
    client.set_registered_model_alias(name, cfg.registry.challenger_alias, mv.version)
    log.info(
        "modelo registrado",
        extra={"model": name, "version": mv.version, "alias": cfg.registry.challenger_alias},
    )
    return client.get_model_version(name, mv.version)


def promote(
    cfg: Settings, client: Any | None = None, version: str | None = None, force: bool = False
) -> PromotionResult:
    """Evalua el challenger (o `version`) contra la compuerta y el champion actual."""
    client = client or get_client(cfg)
    reg = cfg.registry
    name = reg.model_name
    challenger = (
        client.get_model_version(name, str(version))
        if version
        else get_version_by_alias(client, name, reg.challenger_alias)
    )
    champion = get_version_by_alias(client, name, reg.champion_alias)
    champ_before = str(champion.version) if champion else None
    if challenger is None:
        return PromotionResult(
            name,
            None,
            champ_before,
            champ_before,
            GateResult(False, [f"no existe version con alias {reg.challenger_alias}"]),
            False,
            "sin challenger",
        )

    ch_metrics = version_metrics(client, challenger)
    gate = validate_gate(ch_metrics, reg.gate)
    client.set_model_version_tag(
        name, challenger.version, "validation_status", "passed" if gate.passed else "failed"
    )
    if champion is not None and str(champion.version) == str(challenger.version):
        return PromotionResult(
            name,
            str(challenger.version),
            champ_before,
            champ_before,
            gate,
            False,
            "el challenger ya es champion",
        )

    if force:
        ok, reason = True, "promocion forzada (--force)"
    elif not gate.passed:
        ok, reason = False, "no pasa la compuerta: " + "; ".join(gate.reasons)
    else:
        ok, reason = beats_champion(
            ch_metrics, version_metrics(client, champion) if champion else None, reg.gate
        )

    champ_after = champ_before
    if ok:
        client.set_registered_model_alias(name, reg.champion_alias, challenger.version)
        client.set_model_version_tag(name, challenger.version, "promoted_to", reg.champion_alias)
        champ_after = str(challenger.version)
    log.info(
        "evaluacion de promocion",
        extra={
            "model": name,
            "challenger": challenger.version,
            "champion_before": champ_before,
            "promoted": ok,
            "reason": reason,
        },
    )
    return PromotionResult(
        name, str(challenger.version), champ_before, champ_after, gate, ok, reason
    )


def load_model_by_alias(cfg: Settings, alias: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Carga SIEMPRE desde el registry: `models:/<name>@<alias>`. Devuelve (pipeline, metadata)."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_registry_uri(cfg.mlflow.tracking_uri)
    alias = alias or cfg.registry.serving_alias
    name = cfg.registry.model_name
    client = get_client(cfg)
    mv = get_version_by_alias(client, name, alias)
    if mv is None:
        raise LookupError(f"No existe el modelo models:/{name}@{alias} en el registry")
    uri = f"models:/{name}@{alias}"
    model = mlflow.sklearn.load_model(uri)
    meta = {
        "model_name": name,
        "model_alias": alias,
        "model_version": str(mv.version),
        "run_id": mv.tags.get("source_run_id") or getattr(mv, "run_id", None),
        "model_uri": uri,
    }
    log.info("modelo cargado desde registry", extra=meta)
    return model, meta


def get_version(client: Any, name: str, version: str) -> Any | None:
    from mlflow.exceptions import MlflowException

    try:
        return client.get_model_version(name, version)
    except MlflowException:
        return None


def serving_model_uri(cfg: Settings) -> str:
    """URI que sirve la API: `models:/<name>/<version>` si hay version fija, si no por alias."""
    reg = cfg.registry
    if reg.serving_version:
        return f"models:/{reg.model_name}/{reg.serving_version}"
    return f"models:/{reg.model_name}@{reg.serving_alias}"


def load_model_by_version(cfg: Settings, version: str) -> tuple[Any, dict[str, Any]]:
    """Carga una version FIJA del registry: `models:/<name>/<version>` (inmutable)."""
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_registry_uri(cfg.mlflow.tracking_uri)
    name = cfg.registry.model_name
    version = str(version)
    mv = get_version(get_client(cfg), name, version)
    if mv is None:
        raise LookupError(f"No existe el modelo models:/{name}/{version} en el registry")
    uri = f"models:/{name}/{version}"
    model = mlflow.sklearn.load_model(uri)
    meta = {
        "model_name": name,
        "model_alias": None,
        "model_version": str(mv.version),
        "run_id": mv.tags.get("source_run_id") or getattr(mv, "run_id", None),
        "model_uri": uri,
    }
    log.info("modelo cargado desde registry", extra=meta)
    return model, meta


def load_serving_model(cfg: Settings) -> tuple[Any, dict[str, Any]]:
    """Loader del modelo en produccion (API online y batch): version fija
    (`registry.serving_version` / MODEL_VERSION) si esta definida; si no, alias
    (`registry.serving_alias` / MODEL_ALIAS), compatible hacia atras."""
    if cfg.registry.serving_version:
        return load_model_by_version(cfg, cfg.registry.serving_version)
    return load_model_by_alias(cfg)
