"""CLI `attrition` (Typer): upload-raw, prepare-lotes, train, promote, score-batch, drift,
evaluate-labels, monitor-lotes, simulate-drift, publish-features, serve."""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

import typer

from attrition.config import Settings, load_config
from attrition.logging_utils import get_logger, setup_logging

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="UTEC Bank - pipeline MLOps de fuga de clientes (ATTRITION)",
)
log = get_logger("attrition.cli")


def _echo(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _cfg() -> Settings:
    return load_config()


def _check_period(period: str | None) -> str | None:
    if period is not None and not re.fullmatch(r"\d{6}", period.strip()):
        raise typer.BadParameter(f"periodo invalido '{period}' (formato YYYYMM)")
    return period.strip() if period else None


def with_train_overrides(
    cfg: Settings, period: str | None = None, auto_promote: bool | None = None
) -> Settings:
    """Copia de la configuracion con `data.train_period` / `registry.auto_promote` sobreescritos
    (reemplaza la config derivada que antes generaba train.yml)."""
    if period:
        cfg = cfg.model_copy(update={"data": cfg.data.model_copy(update={"train_period": period})})
    if auto_promote is not None:
        cfg = cfg.model_copy(
            update={"registry": cfg.registry.model_copy(update={"auto_promote": auto_promote})}
        )
    return cfg


@app.callback()
def main(
    config: str | None = typer.Option(
        None, "--config", "-c", envvar="ATTRITION_CONFIG", help="Ruta del YAML de configuracion"
    ),
    log_level: str = typer.Option("INFO", "--log-level", envvar="LOG_LEVEL"),
) -> None:
    """Opciones globales."""
    if config:
        os.environ["ATTRITION_CONFIG"] = config
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    setup_logging(log_level)


@app.command("upload-raw")
def upload_raw(
    period: str = typer.Option(..., "--period", "-p", help="Periodo yyyymm (carpeta raw/<period>)"),
    local_dir: Path | None = typer.Option(
        None, "--local-dir", help="Carpeta local (default: <local_root>/raw/<period>)"
    ),
    bucket: str | None = typer.Option(None, "--bucket", envvar="DATA_BUCKET"),
    labels: bool = typer.Option(
        False, "--labels", help="Subir tambien <local_root>/labels/<period>/etiquetas.csv"
    ),
) -> None:
    """Sube los archivos crudos locales a s3://<bucket>/raw/<period>/ (y las etiquetas a
    s3://<bucket>/labels/<period>/ con --labels)."""
    from attrition.io import sha256_bytes, upload_file

    cfg = _cfg()
    bucket = bucket or cfg.data.bucket
    if not bucket:
        raise typer.BadParameter("Se requiere --bucket o DATA_BUCKET")
    src = local_dir or Path(cfg.data.local_root, cfg.data.raw_prefix, period)
    names = [*cfg.data.files.model_dump().values(), *cfg.data.extra_upload_files]
    uploaded = []
    for name in dict.fromkeys(names):
        path = src / name
        if not path.exists():
            log.warning("archivo no encontrado, se omite", extra={"path": str(path)})
            continue
        uri = f"s3://{bucket}/{cfg.data.raw_prefix}/{period}/{name}"
        upload_file(path, uri, region=cfg.aws.region)
        uploaded.append({"uri": uri, "sha256": sha256_bytes(path.read_bytes())})
    if labels:
        d = cfg.data
        path = Path(d.local_root, d.labels_prefix, period, d.labels_file)
        if not path.exists():
            raise typer.BadParameter(f"no existe {path} (correr prepare-lotes)")
        uri = f"s3://{bucket}/{d.labels_prefix}/{period}/{d.labels_file}"
        upload_file(path, uri, region=cfg.aws.region)
        uploaded.append({"uri": uri, "sha256": sha256_bytes(path.read_bytes())})
    _echo({"uploaded": uploaded})


@app.command("prepare-lotes")
def prepare_lotes_cmd(
    lotes: list[Path] = typer.Argument(
        ...,
        help="Archivos Lote_*.xlsx (hojas Clientes, Requerimientos, Etiquetas)",
        exists=True,
        dir_okay=False,
    ),
    out_root: Path | None = typer.Option(
        None, "--out-root", help="Raiz de salida (default: data.local_root)"
    ),
    force: bool = typer.Option(
        False, "--force", help="Reemplazar archivos existentes con otro contenido"
    ),
    as_json: bool = typer.Option(False, "--json", help="Salida JSON en vez de tabla"),
) -> None:
    """Separa los lotes Excel por CODMES en raw/<p>/oot_*.csv + labels/<p>/etiquetas.csv."""
    from attrition.lotes import LoteSchemaError, prepare_lotes, summaries_to_dicts, summary_markdown

    try:
        summaries = prepare_lotes(_cfg(), list(lotes), root=out_root, force=force)
    except (LoteSchemaError, FileExistsError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if as_json:
        _echo(summaries_to_dicts(summaries))
        return
    typer.echo(summary_markdown(summaries))
    for s in summaries:
        changed = {k: v for k, v in s.archivos.items() if v != "sin cambios"}
        typer.echo(
            f"{s.period}: "
            + (", ".join(f"{v} {k}" for k, v in changed.items()) if changed else "sin cambios")
        )


@app.command()
def train(
    tune: bool | None = typer.Option(
        None, "--tune/--no-tune", help="Forzar/desactivar Optuna (default: config)"
    ),
    register: bool = typer.Option(True, "--register/--no-register"),
    summary_path: Path = typer.Option(Path("outputs/train_summary.json"), "--summary-path"),
    period: str | None = typer.Option(
        None,
        "--period",
        "-p",
        envvar="TRAIN_PERIOD",
        help="Periodo de entrenamiento YYYYMM (raw/<period>/). Default: data.train_period",
    ),
    auto_promote: bool | None = typer.Option(
        None,
        "--auto-promote/--no-auto-promote",
        help="Promover challenger->champion al final si pasa la compuerta (default: config)",
    ),
) -> None:
    """Entrena >=3 modelos, selecciona el mejor, registra (challenger) y promueve si aplica."""
    from attrition.train import run_training

    cfg = with_train_overrides(_cfg(), _check_period(period), auto_promote)
    summary = run_training(cfg, tune=tune, register=register)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _echo(
        {k: summary[k] for k in ("parent_run_id", "best_model", "selection_reason", "registry")}
        | {"summary_path": str(summary_path)}
    )


@app.command()
def promote(
    version: str | None = typer.Option(
        None, "--version", help="Version a evaluar (default: alias challenger)"
    ),
    force: bool = typer.Option(False, "--force", help="Promover sin compuerta/comparacion"),
) -> None:
    """Compara challenger vs champion y mueve el alias champion si corresponde."""
    from attrition.registry import promote as do_promote

    result = do_promote(_cfg(), version=version, force=force)
    _echo(result.to_dict())
    if not result.promoted and result.challenger_version is None:
        raise typer.Exit(code=1)


@app.command("score-batch")
def score_batch(
    period: str = typer.Option(..., "--period", "-p", help="Periodo OOT yyyymm"),
    skip_drift: bool = typer.Option(False, "--skip-drift", help="No ejecutar el paso de drift"),
) -> None:
    """Scoring batch de OOT con models:/<name>@<alias> y escritura en outputs/ o S3."""
    from attrition.batch import score_period

    _echo(score_period(_cfg(), period, skip_drift=skip_drift))


@app.command()
def drift(period: str = typer.Option(..., "--period", "-p")) -> None:
    """Calcula PSI (variables + score) del periodo vs referencia de entrenamiento."""
    from attrition.batch import run_drift

    _echo(run_drift(_cfg(), period))


def _parse_date(value: str | None) -> date:
    if not value:
        return date.today()
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"fecha invalida '{value}' (formato YYYY-MM-DD)") from exc


def _periods(value: str) -> list[str]:
    out = [p.strip() for p in value.split(",") if p.strip()]
    for p in out:
        _check_period(p)
    return out


@app.command("evaluate-labels")
def evaluate_labels(
    period: str = typer.Option(..., "--period", "-p", help="Periodo puntuado yyyymm"),
    eval_date: str | None = typer.Option(
        None, "--eval-date", help="Solo etiquetas con FECHA_DISPONIBLE <= fecha (default: hoy)"
    ),
    control_period: str | None = typer.Option(
        None, "--control-period", help="Periodo de control para comparar (p.ej. 202412)"
    ),
    log_mlflow: bool = typer.Option(False, "--mlflow/--no-mlflow", help="Registrar en MLflow"),
) -> None:
    """Une scores + etiquetas disponibles y calcula tasa observada vs prob. media, AUC, KS,
    captura top 20 % y tasa por rango de antiguedad (JSON + markdown en monitoring/<p>/)."""
    from attrition.labels import run_evaluate_labels

    _check_period(period)
    _check_period(control_period)
    result = run_evaluate_labels(
        _cfg(), period, _parse_date(eval_date), control_period, log_mlflow=log_mlflow
    )
    _echo(result)


@app.command("monitor-lotes")
def monitor_lotes(
    periods: str = typer.Option(
        "202409,202410,202411,202412,202501,202502", "--periods", help="Periodos a monitorear"
    ),
    reference_periods: str = typer.Option(
        "202409,202410,202411", "--reference-periods", help="Referencia de la guia (sep-nov)"
    ),
    control_period: str = typer.Option("202412", "--control-period"),
    eval_date: str | None = typer.Option(
        None, "--eval-date", help="Fecha de evaluacion de etiquetas (default: hoy)"
    ),
    output_md: Path = typer.Option(
        Path("docs/results/monitoreo_lotes.md"), "--output-md", help="Tabla consolidada"
    ),
    note: str = typer.Option("", "--note", help="Nota en el encabezado del reporte"),
) -> None:
    """score-batch + drift (ref. train 202408 y ref. sep-nov) + evaluate-labels por periodo y
    tabla consolidada en markdown."""
    from attrition.lotes_monitor import run_monitor_lotes, write_monitor_markdown

    result = run_monitor_lotes(
        _cfg(),
        _periods(periods),
        _periods(reference_periods),
        _check_period(control_period) or control_period,
        _parse_date(eval_date),
    )
    result["outputs"].append(write_monitor_markdown(result, output_md, note))
    _echo({"rows": result["rows"], "outputs": result["outputs"]})


@app.command("simulate-drift")
def simulate_drift(
    period: str = typer.Option(..., "--period", "-p", help="Periodo OOT base yyyymm"),
    scenario: str = typer.Option(
        "combined",
        "--scenario",
        "-s",
        help="income_shift | digital_decline | complaints_spike | payroll_loss | "
        "new_customers | combined | concept_shift | all",
    ),
    intensity: float = typer.Option(0.5, "--intensity", min=0.0, max=1.0),
    seed: int = typer.Option(42, "--seed"),
    publish_cloudwatch: bool = typer.Option(
        False, "--publish-cloudwatch", help="Publicar metricas (dispara la alarma de drift)"
    ),
    log_mlflow: bool = typer.Option(True, "--mlflow/--no-mlflow"),
) -> None:
    """SIMULA data/concept drift perturbando el OOT (o las etiquetas de train) y aplica el
    semaforo PSI y el criterio de reentrenamiento. No toca los scores reales."""
    from attrition.simulation import SCENARIOS, compact, run_simulation

    cfg = _cfg()
    _check_period(period)
    if scenario != "all" and scenario not in SCENARIOS:
        raise typer.BadParameter(f"escenario desconocido: {scenario}")
    if scenario != "all":
        _echo(
            run_simulation(cfg, period, scenario, intensity, seed, publish_cloudwatch, log_mlflow)
        )
        return
    from attrition.batch import load_drift_reference
    from attrition.registry import load_model_by_alias

    model, meta = load_model_by_alias(cfg)
    reference = load_drift_reference(meta["run_id"])
    rows = [
        compact(
            run_simulation(
                cfg,
                period,
                sc,
                intensity,
                seed,
                publish_cloudwatch,
                log_mlflow,
                model=model,
                model_meta=meta,
                reference=reference,
            )
        )
        for sc in SCENARIOS
    ]
    _echo({"period": period, "intensity": intensity, "seed": seed, "escenarios": rows})


@app.command("publish-features")
def publish_features(
    period: str = typer.Option(..., "--period", "-p"),
    dataset: str = typer.Option("oot", "--dataset", help="train | oot"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Solo construir features y mostrar el esquema (sin AWS)"
    ),
) -> None:
    """Ingesta features al SageMaker Feature Store (requiere feature_store.enabled=true)."""
    from attrition import feature_store
    from attrition.data import load_raw
    from attrition.features import build_features

    cfg = _cfg()
    if dry_run:
        raw = load_raw(cfg, dataset, period)
        X = build_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data)
        df = feature_store.to_feature_frame(X, cfg, period)
        defs = feature_store.feature_definitions(df, cfg)
        _echo(
            {
                "feature_group_name": cfg.feature_store.feature_group_name,
                "record_identifier": cfg.feature_store.record_identifier,
                "event_time_feature": cfg.feature_store.event_time_feature,
                "n_records": len(df),
                "n_features": len(defs),
                "feature_definitions": defs,
            }
        )
        return
    if not cfg.feature_store.enabled:
        typer.echo("feature_store.enabled=false: no se publica nada", err=True)
        raise typer.Exit(code=2)
    raw = load_raw(cfg, dataset, period)
    X = build_features(raw.clientes, raw.requerimientos, cfg.features, cfg.data)
    _echo({"ingested": feature_store.ingest(cfg, X, period)})


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", envvar="HOST"),
    port: int = typer.Option(8000, "--port", envvar="PORT"),
    workers: int = typer.Option(1, "--workers"),
) -> None:
    """Levanta la API FastAPI (uvicorn)."""
    import uvicorn

    uvicorn.run("attrition.serving.app:app", host=host, port=port, workers=workers, log_config=None)


if __name__ == "__main__":  # pragma: no cover
    app()
