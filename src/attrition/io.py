"""Abstraccion de I/O: rutas locales o URIs `s3://bucket/key` (via boto3, sin s3fs)."""

from __future__ import annotations

import hashlib
import io as _io
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from attrition.logging_utils import get_logger

log = get_logger(__name__)


def is_s3(uri: str | Path) -> bool:
    return str(uri).startswith("s3://")


def split_s3_uri(uri: str) -> tuple[str, str]:
    """`s3://bucket/a/b.csv` -> (`bucket`, `a/b.csv`)."""
    if not is_s3(uri):
        raise ValueError(f"No es una URI S3: {uri}")
    bucket, _, key = uri[len("s3://") :].partition("/")
    if not bucket:
        raise ValueError(f"URI S3 sin bucket: {uri}")
    return bucket, key


def join_uri(base: str, *parts: str) -> str:
    """Une segmentos para rutas locales o S3 de forma uniforme."""
    clean = [str(p).strip("/") for p in parts if str(p)]
    if is_s3(base):
        return "/".join([base.rstrip("/"), *clean])
    return str(Path(base, *clean))


def _s3_client(region: str | None = None) -> Any:
    import boto3

    return boto3.client("s3", region_name=region)


def read_bytes(uri: str | Path, region: str | None = None) -> bytes:
    if is_s3(uri):
        bucket, key = split_s3_uri(str(uri))
        obj = _s3_client(region).get_object(Bucket=bucket, Key=key)
        return obj["Body"].read()
    path = Path(uri)
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo: {path}")
    return path.read_bytes()


def write_bytes(data: bytes, uri: str | Path, region: str | None = None) -> str:
    if is_s3(uri):
        bucket, key = split_s3_uri(str(uri))
        _s3_client(region).put_object(Bucket=bucket, Key=key, Body=data)
    else:
        path = Path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return str(uri)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_csv(uri: str | Path, region: str | None = None, **kwargs: Any) -> tuple[pd.DataFrame, str]:
    """Lee un CSV local/S3 y devuelve (DataFrame, sha256 del archivo)."""
    raw = read_bytes(uri, region)
    df = pd.read_csv(_io.BytesIO(raw), **kwargs)
    log.info("archivo leido", extra={"uri": str(uri), "rows": len(df), "cols": df.shape[1]})
    return df, sha256_bytes(raw)


def write_dataframe(df: pd.DataFrame, uri: str, region: str | None = None) -> str:
    """Escribe CSV o parquet segun extension."""
    buf = _io.BytesIO()
    if uri.endswith(".parquet"):
        df.to_parquet(buf, index=False)
    elif uri.endswith(".csv"):
        df.to_csv(buf, index=False)
    else:
        raise ValueError(f"Formato no soportado: {uri}")
    return write_bytes(buf.getvalue(), uri, region)


def write_json(obj: Any, uri: str, region: str | None = None) -> str:
    data = json.dumps(obj, indent=2, ensure_ascii=False, default=str).encode("utf-8")
    return write_bytes(data, uri, region)


def write_text(text: str, uri: str, region: str | None = None) -> str:
    return write_bytes(text.encode("utf-8"), uri, region)


def upload_file(local_path: str | Path, uri: str, region: str | None = None) -> str:
    """Copia un archivo local a S3 (o a otra ruta local)."""
    if is_s3(uri):
        bucket, key = split_s3_uri(uri)
        _s3_client(region).upload_file(str(local_path), bucket, key)
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, uri)
    log.info("archivo subido", extra={"src": str(local_path), "dst": uri})
    return uri


def make_tempdir(prefix: str = "attrition-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))
