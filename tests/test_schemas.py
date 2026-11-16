import copy
import json

import pytest
from pydantic import ValidationError

from attrition.features import required_client_columns
from attrition.serving.schemas import ClienteIn, PredictRequest

from .conftest import ROOT, make_clientes, make_requerimientos


def _payload() -> dict:
    row = make_clientes(1, with_target=False).iloc[0].to_dict()
    row = {k: (None if isinstance(v, float) and v != v else v) for k, v in row.items()}
    for k, v in row.items():
        if hasattr(v, "item"):
            row[k] = v.item()
    reqs = make_requerimientos([row["ID_CORRELATIVO"]] * 3, seed=3).to_dict("records")
    return json.loads(json.dumps({"cliente": row, "requerimientos": reqs}, default=str))


def test_valid_payload_and_example_file():
    PredictRequest.model_validate(_payload())
    example = json.loads((ROOT / "examples" / "request.json").read_text())
    req = PredictRequest.model_validate(example)
    assert req.cliente.CODMES == 202408


def test_schema_covers_feature_contract(cfg):
    fields = set(ClienteIn.model_fields)
    assert set(required_client_columns(cfg.features, cfg.data)) <= fields
    assert "ATTRITION" not in fields


def test_unknown_field_rejected():
    p = _payload()
    p["cliente"]["ATTRITION"] = 1
    with pytest.raises(ValidationError, match="Extra inputs"):
        PredictRequest.model_validate(p)


def test_missing_required_and_nullable():
    p = _payload()
    del p["cliente"]["SDO_ACTIVO_MENOS3"]
    with pytest.raises(ValidationError, match="SDO_ACTIVO_MENOS3"):
        PredictRequest.model_validate(p)
    p = _payload()
    p["cliente"]["EDAD"] = None
    p["cliente"].pop("RANG_INGRESO")
    assert PredictRequest.model_validate(p).cliente.RANG_INGRESO is None


@pytest.mark.parametrize(
    "field,value",
    [("CODMES", 202413), ("FLG_NOMINA", 2), ("NRO_ACCES_CANAL1_MENOS0", -1), ("EDAD", 5)],
)
def test_invalid_values(field, value):
    p = _payload()
    p["cliente"][field] = value
    with pytest.raises(ValidationError):
        PredictRequest.model_validate(p)


def test_requerimiento_id_mismatch():
    p = _payload()
    bad = (
        copy.deepcopy(p["requerimientos"][0])
        if p["requerimientos"]
        else {
            "CODMES": 202408,
            "TIPO_REQUERIMIENTO2": "Reclamo",
            "DICTAMEN": None,
            "PRODUCTO_SERVICIO_2": "Producto 20",
            "SUBMOTIVO_2": "S",
        }
    )
    bad["ID_CORRELATIVO"] = 999999
    p["requerimientos"].append(bad)
    with pytest.raises(ValidationError, match="distinto"):
        PredictRequest.model_validate(p)
