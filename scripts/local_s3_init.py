#!/usr/bin/env python3
"""Crea el bucket local (S3-compatible) que usa docker-compose. Idempotente.

Lee AWS_ENDPOINT_URL_S3 y LOCAL_BUCKET del entorno. Usado por el servicio `mlflow` antes de
levantar el servidor (artefactos en s3://<LOCAL_BUCKET>/mlflow-artifacts).
"""

from __future__ import annotations

import os
import sys
import time

import boto3


def main() -> int:
    bucket = os.environ.get("LOCAL_BUCKET", "attrition-local")
    s3 = boto3.client("s3", endpoint_url=os.environ.get("AWS_ENDPOINT_URL_S3"))
    for _ in range(30):
        try:
            names = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
            if bucket not in names:
                s3.create_bucket(Bucket=bucket)
            print(f"bucket listo: {bucket}")
            return 0
        except Exception as exc:  # noqa: BLE001 - reintentar mientras S3 arranca
            print(f"esperando S3... ({exc})")
            time.sleep(2)
    return 1


if __name__ == "__main__":
    sys.exit(main())
