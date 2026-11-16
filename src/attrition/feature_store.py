"""SageMaker Feature Store (opcional, `feature_store.enabled`). Solo boto3; import perezoso.

No se importa desde ningun otro modulo de forma eager ni es necesario para los tests.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from attrition.config import Settings
from attrition.logging_utils import get_logger

log = get_logger(__name__)


def _clients(cfg: Settings) -> tuple[Any, Any]:
    import boto3

    region = cfg.aws.region
    return (
        boto3.client("sagemaker", region_name=region),
        boto3.client("sagemaker-featurestore-runtime", region_name=region),
    )


def _require_enabled(cfg: Settings) -> None:
    if not cfg.feature_store.enabled:
        raise RuntimeError("Feature Store deshabilitado (feature_store.enabled=false)")


def to_feature_frame(features: pd.DataFrame, cfg: Settings, period: str) -> pd.DataFrame:
    """Agrega ID, periodo y event_time; nombres de columnas validos para Feature Store."""
    fs = cfg.feature_store
    df = features.reset_index().rename(
        columns={features.index.name or "index": fs.record_identifier}
    )
    df["CODMES"] = int(period)
    df[fs.event_time_feature] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for col in cfg.features.static_categorical:
        if col in df:
            df[col] = df[col].astype("object").where(df[col].notna(), None)
    return df


INTEGRAL_FEATURES = ("CODMES",)


def feature_definitions(df: pd.DataFrame, cfg: Settings) -> list[dict[str, str]]:
    """Definiciones de features derivadas del DataFrame que se ingesta (fuente unica de verdad).

    - ID (record identifier) y CODMES -> Integral; event_time -> String (ISO-8601).
    - Resto de numericas -> Fractional (acepta "1" y "1.0": robusto a columnas enteras en un
      periodo y con nulos/float en otro). Categoricas -> String.
    """
    fs = cfg.feature_store
    defs = []
    for col, dtype in df.dtypes.items():
        name = str(col)
        if name in (fs.record_identifier, *INTEGRAL_FEATURES):
            ftype = "Integral"
        elif name == fs.event_time_feature:
            ftype = "String"
        elif pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            ftype = "Fractional"
        else:
            ftype = "String"
        defs.append({"FeatureName": name, "FeatureType": ftype})
    return defs


def offline_store_config(cfg: Settings) -> dict[str, Any]:
    fs = cfg.feature_store
    conf: dict[str, Any] = {
        "S3StorageConfig": {"S3Uri": fs.offline_store_s3_uri},
        "DisableGlueTableCreation": False,
    }
    if fs.glue_database:
        conf["DataCatalogConfig"] = {
            "Catalog": "AwsDataCatalog",
            "Database": fs.glue_database,
            "TableName": fs.glue_table or fs.feature_group_name.replace("-", "_"),
        }
    return conf


def ensure_feature_group(cfg: Settings, df: pd.DataFrame, wait_seconds: int = 600) -> str:
    """Crea el feature group (online + offline) si no existe y espera a que este listo.

    El esquema se deriva de `build_features` (mismas columnas que consume el modelo), por eso
    el stack `sagemaker-feature-store.yaml` NO crea el FeatureGroup por defecto: solo el rol,
    la base Glue y el prefijo S3 (CreateFeatureGroup=false).
    """
    _require_enabled(cfg)
    fs = cfg.feature_store
    sm, _ = _clients(cfg)
    try:
        desc = sm.describe_feature_group(FeatureGroupName=fs.feature_group_name)
        return desc["FeatureGroupStatus"]
    except sm.exceptions.ResourceNotFound:
        pass
    if not (fs.role_arn and fs.offline_store_s3_uri):
        raise ValueError("feature_store.role_arn y offline_store_s3_uri son requeridos")
    sm.create_feature_group(
        FeatureGroupName=fs.feature_group_name,
        RecordIdentifierFeatureName=fs.record_identifier,
        EventTimeFeatureName=fs.event_time_feature,
        FeatureDefinitions=feature_definitions(df, cfg),
        OnlineStoreConfig={"EnableOnlineStore": True},
        OfflineStoreConfig=offline_store_config(cfg),
        RoleArn=fs.role_arn,
        Description="UTEC Bank attrition - features por cliente/mes",
    )
    deadline = time.time() + wait_seconds
    status = "Creating"
    while time.time() < deadline:
        status = sm.describe_feature_group(FeatureGroupName=fs.feature_group_name)[
            "FeatureGroupStatus"
        ]
        if status != "Creating":
            break
        time.sleep(10)
    log.info("feature group listo", extra={"name": fs.feature_group_name, "status": status})
    return status


def _record(row: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"FeatureName": k, "ValueAsString": str(v)}
        for k, v in row.items()
        if v is not None and not (isinstance(v, float) and pd.isna(v))
    ]


def ingest(cfg: Settings, features: pd.DataFrame, period: str) -> int:
    """Ingesta fila a fila con PutRecord (suficiente para el volumen del caso)."""
    _require_enabled(cfg)
    df = to_feature_frame(features, cfg, period)
    ensure_feature_group(cfg, df)
    _, runtime = _clients(cfg)
    for row in df.to_dict(orient="records"):
        runtime.put_record(
            FeatureGroupName=cfg.feature_store.feature_group_name, Record=_record(row)
        )
    log.info("features ingeridas", extra={"rows": len(df), "period": period})
    return len(df)


def get_online_features(cfg: Settings, ids: list[int]) -> pd.DataFrame:
    """Lee features del online store (inferencia de baja latencia)."""
    _require_enabled(cfg)
    _, runtime = _clients(cfg)
    fs = cfg.feature_store
    rows = []
    for start in range(0, len(ids), 100):
        resp = runtime.batch_get_record(
            Identifiers=[
                {
                    "FeatureGroupName": fs.feature_group_name,
                    "RecordIdentifiersValueAsString": [str(i) for i in ids[start : start + 100]],
                }
            ]
        )
        for rec in resp.get("Records", []):
            rows.append({f["FeatureName"]: f["ValueAsString"] for f in rec["Record"]})
    return _coerce(pd.DataFrame(rows), cfg)


def read_offline_features(cfg: Settings, period: str) -> pd.DataFrame:
    """Lee el offline store via Athena (ultimo registro por cliente para el periodo)."""
    import boto3

    from attrition.io import read_csv

    _require_enabled(cfg)
    fs = cfg.feature_store
    if not fs.athena_output_s3_uri:
        raise ValueError("feature_store.athena_output_s3_uri es requerido para leer offline")
    sm, _ = _clients(cfg)
    catalog = sm.describe_feature_group(FeatureGroupName=fs.feature_group_name)[
        "OfflineStoreConfig"
    ]["DataCatalogConfig"]
    athena = boto3.client("athena", region_name=cfg.aws.region)
    query = (
        f'SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY "{fs.record_identifier}" '
        f'ORDER BY "{fs.event_time_feature}" DESC) AS rn FROM "{catalog["TableName"]}" '
        f'WHERE "CODMES" = {int(period)} AND NOT is_deleted) WHERE rn = 1'
    )
    qid = athena.start_query_execution(
        QueryString=query,
        QueryExecutionContext={"Database": catalog["Database"]},
        ResultConfiguration={"OutputLocation": fs.athena_output_s3_uri},
    )["QueryExecutionId"]
    while True:
        state = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]
        if state["State"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(2)
    if state["State"] != "SUCCEEDED":
        raise RuntimeError(f"Consulta Athena fallo: {state}")
    df, _ = read_csv(f"{fs.athena_output_s3_uri.rstrip('/')}/{qid}.csv", region=cfg.aws.region)
    return _coerce(df, cfg)


def _coerce(df: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Restaura tipos e indice para que el resultado sea equivalente a `build_features`."""
    fs = cfg.feature_store
    if df.empty:
        return df
    drop = [
        c
        for c in (
            "CODMES",
            fs.event_time_feature,
            "write_time",
            "api_invocation_time",
            "is_deleted",
            "rn",
        )
        if c in df.columns
    ]
    df = df.drop(columns=drop)
    df[fs.record_identifier] = df[fs.record_identifier].astype("int64")
    df = df.set_index(fs.record_identifier)
    for col in df.columns:
        if col in cfg.features.static_categorical:
            df[col] = df[col].astype("object")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df
