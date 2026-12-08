"""Contratos de entrada/salida de la API (pydantic v2).

Campos desconocidos -> 422 (extra=forbid). Campos requeridos faltantes -> 422.
Solo EDAD, ANTIGUEDAD, RANG_INGRESO y FLAG_LIMA_PROVINCIA aceptan null (tienen nulos
historicos y el pipeline los imputa).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

WINDOW = 6
BINARY_SERIES = ("FLG_SEGURO", "FLG_SDO_OTSSFF")
COUNT_SERIES = ("NRO_ACCES_CANAL1", "NRO_ACCES_CANAL2", "NRO_ACCES_CANAL3", "NRO_ENTID_SSFF")
AMOUNT_SERIES = ("SDO_ACTIVO",)

Flag = Annotated[int, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
Amount = Annotated[float, Field(ge=0)]


def _validate_codmes(value: int) -> int:
    year, month = divmod(int(value), 100)
    if not (1990 <= year <= 2100 and 1 <= month <= 12):
        raise ValueError("CODMES debe tener formato yyyymm valido (p.ej. 202408)")
    return int(value)


class _ClienteBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ID_CORRELATIVO: int = Field(..., description="ID del cliente")
    CODMES: int = Field(..., description="Mes de referencia yyyymm (mes 0)", examples=[202408])
    FLG_BANCARIZADO: Flag
    RANG_INGRESO: str | None = Field(None, examples=["Rang_ingreso_03"])
    FLAG_LIMA_PROVINCIA: Literal["Lima", "Provincia"] | None = None
    EDAD: Annotated[float, Field(ge=18, le=120)] | None = None
    ANTIGUEDAD: Annotated[float, Field(ge=0)] | None = None
    RANG_SDO_PASIVO_MENOS0: str = Field(..., examples=["Rango_SDO_02"])
    RANG_NRO_PRODUCTOS_MENOS0: str = Field(..., examples=["Rango_02"])
    FLG_NOMINA: Flag

    @field_validator("CODMES")
    @classmethod
    def _codmes(cls, v: int) -> int:
        return _validate_codmes(v)


def _series_fields() -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for prefixes, typ in ((BINARY_SERIES, Flag), (COUNT_SERIES, Count), (AMOUNT_SERIES, Amount)):
        for p in prefixes:
            for k in range(WINDOW):
                fields[f"{p}_MENOS{k}"] = (typ, ...)
    return fields


ClienteIn = create_model("ClienteIn", __base__=_ClienteBase, **_series_fields())


class RequerimientoIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ID_CORRELATIVO: int | None = Field(None, description="Opcional; si se envia debe coincidir")
    CODMES: int = Field(..., examples=[202407])
    TIPO_REQUERIMIENTO2: str = Field(..., examples=["Reclamo"])
    # No es predictor (resultado del requerimiento, se excluye por riesgo de fuga). Se acepta
    # solo para puntuar modelos registrados antes de excluirlo (v1).
    DICTAMEN: str | None = Field(
        None, examples=["NO PROCEDE"], description="Opcional; no es variable del modelo actual"
    )
    PRODUCTO_SERVICIO_2: str = Field(..., examples=["Producto 20"])
    SUBMOTIVO_2: str = Field(..., examples=["Submotivo 125"])

    @field_validator("CODMES")
    @classmethod
    def _codmes(cls, v: int) -> int:
        return _validate_codmes(v)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cliente: ClienteIn  # type: ignore[valid-type]
    requerimientos: list[RequerimientoIn] = Field(default_factory=list, max_length=500)

    @model_validator(mode="after")
    def _same_client(self) -> PredictRequest:
        cid = self.cliente.ID_CORRELATIVO
        bad = [
            r.ID_CORRELATIVO
            for r in self.requerimientos
            if r.ID_CORRELATIVO is not None and r.ID_CORRELATIVO != cid
        ]
        if bad:
            raise ValueError(
                f"requerimientos con ID_CORRELATIVO distinto al cliente ({cid}): {bad}"
            )
        return self


class PredictResponse(BaseModel):
    id_cliente: int
    probabilidad_fuga: float
    segmento_riesgo: Literal["alto", "medio", "bajo"]
    oferta_retencion_sugerida: str
    regla_oferta: str | None = None
    version_modelo: str
    model_alias: str | None = None  # None si la API sirve una version fija (MODEL_VERSION)
    request_id: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    # Modelo configurado, p.ej. models:/bank-attrition/1 o models:/bank-attrition@champion
    model_target: str | None = None
    model_version: str | None = None  # version efectivamente cargada (None si aun no cargo)


class ModelInfoResponse(BaseModel):
    model_name: str
    model_alias: str | None = None
    model_version: str
    run_id: str | None = None
    model_uri: str
    n_features: int | None = None
