"""Pruebas unitarias para el motor portable uma-predictor."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from uma_predictor import (
    BUILTIN_INPC_MONTHLY,
    OFFICIAL_UMA_HISTORY,
    BanxicoSieProvider,
    BiweeklyObservation,
    CompositeProvider,
    ForecasterResult,
    InegiBieProvider,
    InpcObservation,
    MacroObservation,
    StaticProvider,
    UMAPredictor,
    backtest_uma,
    compute_uma_from_inpc,
    compute_uma_from_yoy,
    compute_yoy_rate,
    default_dataset,
    effective_uma_year_for_date,
    load_inpc_csv,
    load_inpc_json,
    predict_uma,
    simulate_payroll_impact,
)


def test_official_law_formula_matches_all_10_historical_jumps() -> None:
    ds = default_dataset()
    for year in range(2017, 2027):
        prev_uma = OFFICIAL_UMA_HISTORY[year - 1]
        official = OFFICIAL_UMA_HISTORY[year]
        inpc_prev_dec = ds.get_inpc(year - 2, 12)
        inpc_curr_dec = ds.get_inpc(year - 1, 12)

        if inpc_prev_dec is not None and inpc_curr_dec is not None:
            computed = compute_uma_from_inpc(prev_uma.daily, inpc_prev_dec, inpc_curr_dec, year)
        else:
            # Para 2017 (sin INPC dic-2015 en la serie 2016-2026) verificamos desde la tasa oficial.
            assert official.yoy_pct is not None
            computed = compute_uma_from_yoy(prev_uma.daily, official.yoy_pct / 100.0, year)

        assert computed.daily == official.daily, f"Diaria {year}: {computed.daily} != {official.daily}"
        assert computed.monthly == official.monthly, f"Mensual {year}: {computed.monthly} != {official.monthly}"
        assert computed.annual == official.annual, f"Anual {year}: {computed.annual} != {official.annual}"
        assert computed.yoy_pct == official.yoy_pct, f"YoY {year}: {computed.yoy_pct} != {official.yoy_pct}"


def test_builtin_inpc_completeness_and_effective_year() -> None:
    assert len(BUILTIN_INPC_MONTHLY) == 311  # 2001-01 a 2026-11
    ds = default_dataset()
    assert ds.latest_ym() == (2026, 11)
    assert ds.has_core_split() is True
    assert float(compute_yoy_rate(ds.get_inpc(2024, 12), ds.get_inpc(2025, 12))) == pytest.approx(0.0369)
    assert effective_uma_year_for_date(date(2026, 1, 31)) == 2025
    assert effective_uma_year_for_date(date(2026, 2, 1)) == 2026


def test_nowcast_2027_structure_and_reasonable_range() -> None:
    pred = predict_uma(2027, include_impact=True)
    assert pred.target_year == 2027
    assert pred.mode == "nowcast"
    assert pred.observed_months == 11
    assert pred.forecast_months == 1
    assert pred.as_of == "2026-11"
    p10 = pred.scenarios["conservador"].uma_daily
    p50 = pred.scenarios["base"].uma_daily
    p90 = pred.scenarios["estresado"].uma_daily
    assert p10 <= p50 <= p90
    assert 119.0 <= p50 <= 126.0
    assert pred.regime["regime"] in ("anclado", "choque")
    assert set(pred.model_breakdown.keys()) >= {"core_noncore", "seasonal_ar", "ridge_macro"}
    assert "low" in pred.conformal_z and "high" in pred.conformal_z
    assert len(pred.feature_contributions_pct) > 0
    assert pred.payroll_impact is not None
    assert len(pred.payroll_impact.items) >= 8


def test_multi_year_horizon_uncertainty_expands() -> None:
    predictor = UMAPredictor()
    preds = predictor.predict_horizon(2027, years=3)
    assert [p.target_year for p in preds] == [2027, 2028, 2029]
    w1 = preds[0].scenarios["estresado"].uma_daily - preds[0].scenarios["conservador"].uma_daily
    w2 = preds[1].scenarios["estresado"].uma_daily - preds[1].scenarios["conservador"].uma_daily
    w3 = preds[2].scenarios["estresado"].uma_daily - preds[2].scenarios["conservador"].uma_daily
    assert w1 < w2 < w3
    assert preds[1].prev_uma_daily == preds[0].scenarios["base"].uma_daily
    assert preds[2].prev_uma_daily == preds[1].scenarios["base"].uma_daily


def test_consensus_anchor_and_custom_forecaster_plugin() -> None:
    predictor = UMAPredictor()
    base_pred = predictor.predict_year(2027)
    high_cons = predictor.predict_year(2027, consensus_yoy_pct=8.0)
    assert high_cons.consensus_weight > 0
    assert "consensus_anchor" in high_cons.model_breakdown
    assert high_cons.scenarios["base"].uma_daily > base_pred.scenarios["base"].uma_daily

    class FlatHighPlugin:
        name = "flat_high_plugin"

        def fit(self, dataset):
            pass

        def forecast(self, target_months, dataset):
            return ForecasterResult(
                model_name=self.name,
                monthly_log_returns={ym: 0.015 for ym in target_months},
                residual_std=0.002,
            )

    plugin_predictor = UMAPredictor()
    plugin_predictor.register_forecaster(FlatHighPlugin(), weight=1.0)
    p_plug = plugin_predictor.predict_year(2027)
    assert "flat_high_plugin" in p_plug.model_breakdown
    assert p_plug.scenarios["base"].uma_daily > base_pred.scenarios["base"].uma_daily


def test_backtest_walk_forward_no_leakage_and_accuracy() -> None:
    predictor = UMAPredictor()
    report = backtest_uma(predictor, cutoff_months=(1, 6, 10, 11))
    assert report.overall["n"] == 8 * 4  # 2019..2026 x 4 cortes
    by_m = {m.cutoff_month: m for m in report.by_cutoff}
    assert by_m[11].mae_mxn < 0.60, f"MAE nov demasiado alto: {by_m[11].mae_mxn}"
    assert by_m[11].mae_mxn < by_m[1].mae_mxn


def test_loaders_and_providers_with_mock_and_cache(tmp_path: Path) -> None:
    csv_path = tmp_path / "inpc.csv"
    csv_path.write_text("periodo,value\n2026-12,148.900\n", encoding="utf-8")
    obs_csv = load_inpc_csv(csv_path)
    assert len(obs_csv) == 1 and obs_csv[0].ym == (2026, 12) and obs_csv[0].value == 148.9

    json_path = tmp_path / "inpc.json"
    json_path.write_text(json.dumps({"2026-12": 148.912}), encoding="utf-8")
    obs_json = load_inpc_json(json_path)
    assert len(obs_json) == 1 and obs_json[0].value == 148.912

    bmx_cache = tmp_path / "bmx.json"
    bmx_payload = {
        "bmx": {
            "series": [
                {
                    "idSerie": "SP1",
                    "datos": [
                        {"fecha": "01/11/2026", "dato": "148.176"},
                        {"fecha": "01/12/2026", "dato": "148.800"},
                        {"fecha": "01/01/2027", "dato": "N/E"},
                    ],
                }
            ]
        }
    }
    bmx = BanxicoSieProvider(token="fake-token", cache_path=bmx_cache, ttl_seconds=3600)
    with patch.object(bmx, "_http_get_json", return_value=bmx_payload) as mock_get:
        fetched = bmx.fetch()
        assert len(fetched) == 2
        # Lote mensual + lote macro/quincenal = 2 llamadas; segunda lectura sale de cache.
        assert mock_get.call_count == 2
        fetched_cached = bmx.fetch()
        assert len(fetched_cached) == 2
        assert mock_get.call_count == 2

    inegi = InegiBieProvider(token="fake-token")
    inegi_bundle = inegi.parse_bundle(
        {
            "Series": [
                {"INDICADOR": "910392", "OBSERVATIONS": [{"TIME_PERIOD": "2026/11", "OBS_VALUE": "148.176"}]},
                {"INDICADOR": "910393", "OBSERVATIONS": [{"TIME_PERIOD": "2026/11", "OBS_VALUE": "147.072"}]},
                {"INDICADOR": "910396", "OBSERVATIONS": [{"TIME_PERIOD": "2026/11", "OBS_VALUE": "151.503"}]},
                {"INDICADOR": "910420", "OBSERVATIONS": [{"TIME_PERIOD": "2026/23", "OBS_VALUE": "149.754"}]},
            ]
        }
    )
    assert len(inegi_bundle.inpc) == 1
    assert inegi_bundle.inpc[0].ym == (2026, 11)
    assert inegi_bundle.inpc[0].core_value == 147.072
    assert inegi_bundle.inpc[0].non_core_value == 151.503
    assert len(inegi_bundle.biweekly) == 1
    assert inegi_bundle.biweekly[0].key == (2026, 12, 1)
    assert inegi_bundle.biweekly[0].value == 149.754
    assert "/es/0/false/BIE-BISE/2.0/" in inegi._build_url()

    class FailingProvider:
        name = "failing"

        def fetch(self):
            raise RuntimeError("sin red")

    comp = CompositeProvider([FailingProvider(), StaticProvider()])
    merged = comp.fetch()
    assert len(merged) == 311
    assert comp.status()["configured"] is True

    # Verificar force_refresh y reporte de error HTTP sin exponer token.
    import urllib.error

    bmx_err = BanxicoSieProvider(token="secret-xyz-1234", cache_path=bmx_cache, ttl_seconds=3600)
    with patch.object(
        bmx_err,
        "_http_get_json",
        side_effect=urllib.error.HTTPError("https://example.invalid", 401, "Unauthorized", {}, None),
    ):
        fallback_obs = bmx_err.fetch(force_refresh=True)
        assert len(fallback_obs) == 2
        st = bmx_err.status()
        assert st["configured"] is True
        assert "401" in (st["last_error"] or "")
        assert "secret-xyz-1234" not in str(st)

    pred = UMAPredictor(provider=comp)
    s_status = pred.source_status()
    assert s_status["total_observations"] == 311
    assert s_status["has_core_split"] is True
    ref = pred.refresh_data(force_refresh=True)
    assert ref["latest_inpc_ym"] == "2026-11"


def test_biweekly_nowcast_and_auto_consensus_survey() -> None:
    ds = default_dataset()
    # Inyectar 1a quincena de dic-2026 y encuesta Banxico simulada.
    ds.merge_biweekly([
        BiweeklyObservation(year=2025, month=12, fortnight=1, value=142.85),
        BiweeklyObservation(year=2025, month=12, fortnight=2, value=143.23),
        BiweeklyObservation(year=2026, month=12, fortnight=1, value=148.55),
    ])
    ds.merge_macro([
        MacroObservation(year=2026, month=12, consensus_yoy_dec=4.01, consensus_yoy_next_year=3.87)
    ])
    p_base = UMAPredictor().predict_year(2027)
    p_biw = UMAPredictor(dataset=ds).predict_year(2027)
    assert p_biw.biweekly_used is True
    assert p_biw.consensus_source == "banxico_survey_SR14139"
    assert p_biw.consensus_yoy_pct == pytest.approx(4.01)
    # La 1a quincena reduce el ancho de banda respecto al nowcast solo mensual.
    w_base = p_base.scenarios["estresado"].uma_daily - p_base.scenarios["conservador"].uma_daily
    w_biw = p_biw.scenarios["estresado"].uma_daily - p_biw.scenarios["conservador"].uma_daily
    assert w_biw < w_base


def test_official_mode_and_payroll_impact() -> None:
    pred = predict_uma(2026, include_impact=True)
    assert pred.mode == "official"
    assert pred.scenarios["base"].uma_daily == 117.31

    imp = simulate_payroll_impact(117.31, 121.80)
    assert imp.delta_daily_mxn == pytest.approx(4.49)
    tope_diario = imp.items[0]
    assert tope_diario.prev_mxn == pytest.approx(2932.75)
    assert tope_diario.next_mxn == pytest.approx(3045.00)


def test_cli_json_output() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "uma_predictor", "predict", "--year", "2027", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["target_year"] == 2027
    assert "base" in data["scenarios"]
