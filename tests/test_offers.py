import math

from attrition.config import OfferRule
from attrition.offers import rule_matches, suggest_offer


def test_offer_priority_and_segments(cfg):
    o = cfg.offers
    row = {
        "req_n_reclamo_no_procede": 1,
        "req_n_tipo_reclamo": 1,
        "RANG_SDO_PASIVO_MENOS0_ord": 1,
        "FLG_NOMINA": 0,
    }
    offer, rule = suggest_offer(row, "alto", o)
    assert rule == "atencion_preferente" and "preferente" in offer.lower()
    row["req_n_reclamo_no_procede"] = 0
    assert suggest_offer(row, "medio", o)[1] == "beneficio_nomina"
    row["FLG_NOMINA"] = 1
    assert suggest_offer(row, "alto", o)[1] == "tasa_preferencial"
    row["RANG_SDO_PASIVO_MENOS0_ord"] = 9
    row["NRO_ACCES_TOTAL_slope"] = -2.0
    assert suggest_offer(row, "alto", o)[1] == "reenganche_digital"
    # bajo riesgo => ninguna
    assert suggest_offer(row, "bajo", o) == (o.default, None)
    # nada aplica
    none_row = {
        "req_n_reclamo_no_procede": 0,
        "req_n_tipo_reclamo": 0,
        "RANG_SDO_PASIVO_MENOS0_ord": 9,
        "FLG_NOMINA": 1,
        "NRO_ACCES_TOTAL_slope": 1.0,
    }
    assert suggest_offer(none_row, "alto", o) == (o.default, None)


def test_missing_and_type_errors():
    rule = OfferRule(name="r", oferta="o", conditions=[{"feature": "a", "op": ">", "value": 1}])
    assert not rule_matches(rule, {})
    assert not rule_matches(rule, {"a": math.nan})
    assert not rule_matches(rule, {"a": "texto"})
    assert rule_matches(rule, {"a": 2})
