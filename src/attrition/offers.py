"""Reglas de negocio para sugerir una oferta de retencion (definidas en config)."""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from typing import Any

from attrition.config import OfferRule, OffersConfig

_OPS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def rule_matches(rule: OfferRule, row: Mapping[str, Any]) -> bool:
    """Todas las condiciones deben cumplirse; un valor faltante nunca cumple."""
    for cond in rule.conditions:
        value = row.get(cond.feature)
        if _is_missing(value):
            return False
        try:
            if not _OPS[cond.op](value, cond.value):
                return False
        except TypeError:
            return False
    return True


def suggest_offer(
    row: Mapping[str, Any], segment: str, ocfg: OffersConfig
) -> tuple[str, str | None]:
    """Devuelve (oferta, nombre_regla). Para segmentos no elegibles devuelve el default."""
    if segment not in ocfg.only_for_segments:
        return ocfg.default, None
    for rule in ocfg.rules:
        if rule_matches(rule, row):
            return rule.oferta, rule.name
    return ocfg.default, None
