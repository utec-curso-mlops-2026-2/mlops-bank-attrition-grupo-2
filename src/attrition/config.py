"""Carga y validacion de configuracion (YAML + overrides por variables de entorno)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_CONFIG_PATH = "config/config.yaml"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Base):
    name: str = "bank-attrition"
    pipeline_version: str = "1.0.0"
    seed: int = 42


class AwsConfig(_Base):
    region: str = "us-east-1"


class DataFiles(_Base):
    train_clientes: str
    train_requerimientos: str
    oot_clientes: str
    oot_requerimientos: str


class DataConfig(_Base):
    source: Literal["local", "s3"] = "local"
    local_root: str = "data"
    bucket: str | None = None
    raw_prefix: str = "raw"
    train_period: str = "202408"
    files: DataFiles
    extra_upload_files: list[str] = Field(default_factory=list)
    id_col: str = "ID_CORRELATIVO"
    period_col: str = "CODMES"
    target_col: str = "ATTRITION"
    codmes_aliases: dict[int, int] = Field(default_factory=dict)
    # Etiquetas reales (llegan despues del scoring): <local_root|s3>/<labels_prefix>/<yyyymm>/<file>
    labels_prefix: str = "labels"
    labels_file: str = "etiquetas.csv"

    @model_validator(mode="after")
    def _check_bucket(self) -> DataConfig:
        if self.source == "s3" and not self.bucket:
            raise ValueError("data.source=s3 requiere data.bucket (o variable DATA_BUCKET)")
        return self


class RequerimientosFE(_Base):
    count_by: dict[str, list[str]] = Field(default_factory=dict)
    recent_months: list[int] = Field(default_factory=lambda: [1, 3])


class FeaturesConfig(_Base):
    window_months: int = Field(6, ge=2)
    static_numeric: list[str]
    static_categorical: list[str]
    ordinal_from_categorical: list[str] = Field(default_factory=list)
    series_prefixes: list[str]
    derived_series: dict[str, list[str]] = Field(default_factory=dict)
    keep_raw_series: bool = True
    requerimientos: RequerimientosFE = Field(default_factory=RequerimientosFE)


class SplitConfig(_Base):
    """Particion train / valid / test (fracciones sobre el total).

    train: ajuste de candidatos. valid: seleccion del modelo y ajuste del calibrador.
    test: intocable, se evalua UNA sola vez con el modelo final (reporte + compuerta).
    """

    valid_size: float = Field(0.2, gt=0, lt=1)
    test_size: float = Field(0.2, gt=0, lt=1)
    stratify: bool = True

    @model_validator(mode="after")
    def _fits(self) -> SplitConfig:
        if self.valid_size + self.test_size >= 0.9:
            raise ValueError("split.valid_size + split.test_size debe ser < 0.9")
        return self


class PreprocessingConfig(_Base):
    numeric_imputer: Literal["median", "mean", "most_frequent"] = "median"
    categorical_fill_value: str = "MISSING"
    min_frequency: float | int | None = None


class ModelSpec(_Base):
    enabled: bool = True
    scale: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class SelectionConfig(_Base):
    metric: str = "auc"
    max_overfit_gap: float = 0.05


class EvaluationConfig(_Base):
    # % de la cartera que se contacta (decision de negocio). precision/recall/f1 y la matriz
    # de confusion se calculan sobre ese top, no con un umbral fijo de probabilidad.
    contact_pct: float = Field(20, gt=0, lt=100)
    lift_percentiles: list[int] = Field(default_factory=lambda: [10, 20])
    calibration_bins: int = Field(10, ge=2)


class CalibrationConfig(_Base):
    """Calibracion del modelo elegido sobre valid (los segmentos usan umbrales absolutos)."""

    enabled: bool = True
    method: Literal["isotonic", "sigmoid"] = "sigmoid"  # Platt: sin empates en el corte top k


class TuningConfig(_Base):
    enabled: bool = False
    model: str = "lightgbm"
    n_trials: int = 20
    cv_folds: int = 3
    timeout_seconds: int | None = None
    search_space: dict[str, dict[str, Any]] = Field(default_factory=dict)


class MlflowConfig(_Base):
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "bank-attrition"
    artifact_location: str | None = None
    serialization_format: str = "cloudpickle"
    autolog: bool = True


class GateConfig(_Base):
    metric: str = "test_auc"
    auc_min: float = 0.70
    ks_min: float = 0.30
    max_overfit_gap: float = 0.05
    max_ece: float | None = 0.05  # error de calibracion en test (None = no se exige)
    min_improvement: float = 0.0


class RegistryConfig(_Base):
    model_name: str = "bank-attrition"
    challenger_alias: str = "challenger"
    champion_alias: str = "champion"
    serving_alias: str = "champion"
    # Version fija del registry para la API online Y el batch (env MODEL_VERSION, la inyecta el
    # CD desde config/model.json). Vacio/None = se usa `serving_alias` (comportamiento anterior).
    serving_version: str | None = None
    auto_promote: bool = True
    gate: GateConfig = Field(default_factory=GateConfig)


class SegmentsConfig(_Base):
    alto: float
    medio: float

    @model_validator(mode="after")
    def _order(self) -> SegmentsConfig:
        if not 0 < self.medio < self.alto < 1:
            raise ValueError("Se requiere 0 < segments.medio < segments.alto < 1")
        return self


class ScoringConfig(_Base):
    output: Literal["local", "s3"] = "local"
    local_root: str = "outputs"
    scores_prefix: str = "scores"
    monitoring_prefix: str = "monitoring"
    formats: list[Literal["csv", "parquet"]] = Field(default_factory=lambda: ["csv"])
    n_deciles: int = 10
    segments: SegmentsConfig


class PsiThresholds(_Base):
    alerta: float = 0.10
    critico: float = 0.25


class CloudWatchConfig(_Base):
    enabled: bool = False
    namespace: str = "UTEC/BankAttrition"


class PerformanceConfig(_Base):
    """Criterios de model/concept drift cuando llegan las etiquetas reales (6 meses despues)."""

    max_auc_drop: float = Field(0.05, ge=0)
    max_ks_drop: float = Field(0.08, ge=0)
    min_capture_top20: float = Field(0.50, gt=0, lt=1)
    # |tasa observada - probabilidad media predicha| maxima aceptable (modelo calibrado)
    max_calibration_gap: float = Field(0.05, ge=0)
    # Tasa de fuga por rango de antiguedad: diferencia maxima vs el periodo de control
    tenure_col: str = "ANTIGUEDAD"
    tenure_bands: list[float] = Field(default_factory=lambda: [1, 3, 6, 11])
    max_tenure_rate_diff: float = Field(0.10, ge=0)


class MonitoringConfig(_Base):
    numeric_bins: int = 10
    psi_thresholds: PsiThresholds = Field(default_factory=PsiThresholds)
    epsilon: float = 1e-4
    top_n_report: int = 15
    cloudwatch: CloudWatchConfig = Field(default_factory=CloudWatchConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)


class FeatureStoreConfig(_Base):
    enabled: bool = False
    feature_group_name: str = "bank-attrition-features"
    role_arn: str | None = None
    offline_store_s3_uri: str | None = None
    athena_output_s3_uri: str | None = None
    use_for_training: bool = False
    record_identifier: str = "ID_CORRELATIVO"
    event_time_feature: str = "event_time"
    # Catalogo Glue del offline store (opcional; alinear con sagemaker-feature-store.yaml)
    glue_database: str | None = None
    glue_table: str | None = None


class OfferCondition(_Base):
    feature: str
    op: Literal[">", ">=", "<", "<=", "==", "!="]
    value: float | int | str


class OfferRule(_Base):
    name: str
    oferta: str
    conditions: list[OfferCondition]


class OffersConfig(_Base):
    only_for_segments: list[str] = Field(default_factory=lambda: ["alto", "medio"])
    default: str = "Ninguna"
    rules: list[OfferRule] = Field(default_factory=list)


class Settings(_Base):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    aws: AwsConfig = Field(default_factory=AwsConfig)
    data: DataConfig
    features: FeaturesConfig
    split: SplitConfig = Field(default_factory=SplitConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    models: dict[str, ModelSpec]
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    scoring: ScoringConfig
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    feature_store: FeatureStoreConfig = Field(default_factory=FeatureStoreConfig)
    offers: OffersConfig = Field(default_factory=OffersConfig)


# (variable de entorno, ruta en el dict de configuracion)
ENV_OVERRIDES: list[tuple[str, tuple[str, ...]]] = [
    ("MLFLOW_TRACKING_URI", ("mlflow", "tracking_uri")),
    ("MLFLOW_EXPERIMENT_NAME", ("mlflow", "experiment_name")),
    ("DATA_BUCKET", ("data", "bucket")),
    ("DATA_SOURCE", ("data", "source")),
    ("SCORING_OUTPUT", ("scoring", "output")),
    ("MODEL_NAME", ("registry", "model_name")),
    ("MODEL_ALIAS", ("registry", "serving_alias")),
    ("MODEL_VERSION", ("registry", "serving_version")),
    ("AWS_REGION", ("aws", "region")),
    ("CLOUDWATCH_METRICS_ENABLED", ("monitoring", "cloudwatch", "enabled")),
    ("CLOUDWATCH_NAMESPACE", ("monitoring", "cloudwatch", "namespace")),
    ("FEATURE_STORE_ENABLED", ("feature_store", "enabled")),
    ("FEATURE_GROUP_NAME", ("feature_store", "feature_group_name")),
    ("FEATURE_STORE_ROLE_ARN", ("feature_store", "role_arn")),
]


def _set_in(d: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cur = d
    for key in path[:-1]:
        cur = cur.setdefault(key, {})
    cur[path[-1]] = value


def apply_env_overrides(raw: dict[str, Any], env: dict[str, str] | None = None) -> dict[str, Any]:
    """Aplica overrides de entorno (valores no vacios) sobre el dict crudo de configuracion."""
    env = dict(os.environ) if env is None else env
    for var, path in ENV_OVERRIDES:
        value = env.get(var)
        if value:
            _set_in(raw, path, value)
    return raw


def resolve_config_path(path: str | Path | None = None) -> Path:
    """Prioridad: argumento explicito > ATTRITION_CONFIG > config/config.yaml."""
    return Path(path or os.environ.get("ATTRITION_CONFIG") or DEFAULT_CONFIG_PATH)


def load_config(path: str | Path | None = None, env: dict[str, str] | None = None) -> Settings:
    """Carga el YAML, aplica overrides de entorno y valida con pydantic."""
    cfg_path = resolve_config_path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuracion: {cfg_path}")
    with cfg_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Settings.model_validate(apply_env_overrides(raw, env))
