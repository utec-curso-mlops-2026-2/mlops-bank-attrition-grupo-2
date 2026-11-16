"""Handler AWS Lambda (API Gateway / Function URL) via Mangum."""

from __future__ import annotations

from mangum import Mangum

from attrition.serving.app import app

handler = Mangum(app, lifespan="off")
