"""Motor principal portable UMAPredictor (v0.2.0) y simulador de impacto en nomina."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from .backtest import BacktestReport, backtest_uma
from .data import (
    ForecastDataset,
    InpcObservation,
    YearMonth,
    default_dataset,
    next_ym,
    parse_ym,
    ym_to_str,
)
from .law import (
    OFFICIAL_UMA_HISTORY,
    UmaValue,
    compute_uma_from_inpc,
    compute_uma_from_yoy,
    r2,
)
from .linalg import Z_10, Z_90, mean
from .models import (
    BiweeklyNowcastAdjuster,
    ConsensusAnchorModel,
    CoreNonCoreForecaster,
    MonthlyInflationForecaster,
    RegimeVolatilityModel,
    RegimeVolatilityState,
    RidgeMacroForecaster,
    SeasonalARForecaster,
)
from .providers import DataProvider, StaticProvider


@dataclass(frozen=True)
class UMAEngineConfig:
    ensemble_weights: dict[str, float] = field(
        default_factory=lambda: {
            "core_noncore": 0.45,
            "seasonal_ar": 0.30,
            "ridge_macro": 0.25,
        }
    )
    use_consensus_anchor: bool = True
    use_auto_consensus: bool = True
    use_biweekly_nowcast: bool = True
    use_conformal_bands: bool = True
    z_low: float = Z_10
    z_high: float = Z_90


@dataclass(frozen=True)
class UMAScenario:
    label: str
    percentile: str
    yoy_pct: float
    inpc_dec_estimated: float
    uma_daily: float
    uma_monthly: float
    uma_annual: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PayrollImpactItem:
    concept: str
    category: str
    formula: str
    prev_mxn: float
    next_mxn: float
    delta_mxn: float
    delta_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PayrollImpactSummary:
    prev_uma_daily: float
    next_uma_daily: float
    delta_daily_mxn: float
    delta_pct: float
    items: list[PayrollImpactItem]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prev_uma_daily": self.prev_uma_daily,
            "next_uma_daily": self.next_uma_daily,
            "delta_daily_mxn": self.delta_daily_mxn,
            "delta_pct": self.delta_pct,
            "items": [i.to_dict() for i in self.items],
        }


def simulate_payroll_impact(
    prev_uma_daily: float,
    next_uma_daily: float,
) -> PayrollImpactSummary:
    """Calcula el impacto en topes IMSS y exenciones Art. 93 LISR al cambiar la UMA."""
    prev_d = float(prev_uma_daily)
    next_d = float(next_uma_daily)
    prev_monthly = float(r2(prev_d * 30.4))
    next_monthly = float(r2(next_d * 30.4))
    prev_annual = float(r2(prev_monthly * 12))
    next_annual = float(r2(next_monthly * 12))

    specs = (
        ("Tope SBC IMSS diario (25 UMAs)", "IMSS", "25 × UMA diaria", 25.0 * prev_d, 25.0 * next_d),
        ("Tope SBC IMSS mensual (25 UMAs × 30.4)", "IMSS", "25 × UMA mensual", 25.0 * prev_monthly, 25.0 * next_monthly),
        ("Exención Aguinaldo (30 UMAs)", "Art. 93 LISR", "30 × UMA diaria", 30.0 * prev_d, 30.0 * next_d),
        ("Exención Prima Vacacional (15 UMAs)", "Art. 93 LISR", "15 × UMA diaria", 15.0 * prev_d, 15.0 * next_d),
        ("Exención PTU (15 UMAs)", "Art. 93 LISR", "15 × UMA diaria", 15.0 * prev_d, 15.0 * next_d),
        ("Exención Horas Extra / Prima Dom. (5 / 1 UMA)", "Art. 93 LISR", "5 × UMA diaria", 5.0 * prev_d, 5.0 * next_d),
        ("Exención Previsión Social (1 UMA anual)", "Art. 93 LISR", "1 × UMA anual", prev_annual, next_annual),
        ("Tope Previsión Social (7 UMAs anuales)", "Art. 93 LISR", "7 × UMA anual", 7.0 * prev_annual, 7.0 * next_annual),
        ("Exención Indemnización (90 UMAs/año)", "Art. 93 LISR", "90 × UMA diaria", 90.0 * prev_d, 90.0 * next_d),
    )

    items: list[PayrollImpactItem] = []
    for concept, category, formula, p_val, n_val in specs:
        p_r = float(r2(p_val))
        n_r = float(r2(n_val))
        delta = float(r2(n_r - p_r))
        dpct = round(((n_r / p_r) - 1.0) * 100.0, 2) if p_r > 0 else 0.0
        items.append(PayrollImpactItem(concept, category, formula, p_r, n_r, delta, dpct))

    return PayrollImpactSummary(
        prev_uma_daily=float(r2(prev_d)),
        next_uma_daily=float(r2(next_d)),
        delta_daily_mxn=float(r2(next_d - prev_d)),
        delta_pct=round(((next_d / prev_d) - 1.0) * 100.0, 2) if prev_d > 0 else 0.0,
        items=items,
    )


@dataclass(frozen=True)
class UMAPrediction:
    target_year: int
    mode: str  # "official" | "nowcast" | "forecast"
    as_of: str | None
    reference_year: int
    prev_uma_daily: float
    effective_from: str
    effective_until: str
    observed_months: int
    forecast_months: int
    consensus_yoy_pct: float | None
    consensus_weight: float
    regime: dict[str, Any]
    model_breakdown: dict[str, dict[str, Any]]
    feature_contributions_pct: dict[str, float]
    scenarios: dict[str, UMAScenario]
    payroll_impact: PayrollImpactSummary | None = None
    consensus_source: str | None = None
    biweekly_used: bool = False
    macro_features_active: bool = False
    conformal_z: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_year": self.target_year,
            "mode": self.mode,
            "as_of": self.as_of,
            "reference_year": self.reference_year,
            "prev_uma_daily": self.prev_uma_daily,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "observed_months": self.observed_months,
            "forecast_months": self.forecast_months,
            "consensus_yoy_pct": self.consensus_yoy_pct,
            "consensus_weight": self.consensus_weight,
            "consensus_source": self.consensus_source,
            "biweekly_used": self.biweekly_used,
            "macro_features_active": self.macro_features_active,
            "conformal_z": self.conformal_z,
            "regime": self.regime,
            "model_breakdown": self.model_breakdown,
            "feature_contributions_pct": self.feature_contributions_pct,
            "scenarios": {k: v.to_dict() for k, v in self.scenarios.items()},
            "payroll_impact": self.payroll_impact.to_dict() if self.payroll_impact else None,
        }


def _build_scenario(
    label: str,
    percentile: str,
    prev_uma_daily: float,
    inpc_prev_dec: float,
    inpc_dec_est: float,
    target_year: int,
) -> UMAScenario:
    uma: UmaValue = compute_uma_from_inpc(prev_uma_daily, inpc_prev_dec, inpc_dec_est, target_year)
    return UMAScenario(
        label=label,
        percentile=percentile,
        yoy_pct=float(uma.yoy_pct or 0.0),
        inpc_dec_estimated=round(inpc_dec_est, 3),
        uma_daily=uma.daily,
        uma_monthly=uma.monthly,
        uma_annual=uma.annual,
    )


def _horizon_weight(model_name: str, default_w: float, missing_count: int) -> float:
    """Ajusta pesos de los modelos internos segun el horizonte de pronostico."""
    if missing_count <= 3:
        table = {"core_noncore": 0.45, "seasonal_ar": 0.35, "ridge_macro": 0.20}
    elif missing_count <= 12:
        table = {"core_noncore": 0.42, "seasonal_ar": 0.28, "ridge_macro": 0.30}
    else:
        table = {"core_noncore": 0.45, "seasonal_ar": 0.30, "ridge_macro": 0.25}
    return table.get(model_name, default_w)


class UMAPredictor:
    """Fachada portable para predecir la UMA con nowcasting INPC + ensamble modular."""

    def __init__(
        self,
        provider: DataProvider | None = None,
        dataset: ForecastDataset | None = None,
        config: UMAEngineConfig | None = None,
    ) -> None:
        self.config = config or UMAEngineConfig()
        self.provider: DataProvider = provider or StaticProvider()
        self._dataset: ForecastDataset = dataset.copy() if dataset is not None else default_dataset()
        if dataset is None and provider is not None:
            self.refresh_data()
        self._forecasters: list[tuple[MonthlyInflationForecaster, float]] = [
            (CoreNonCoreForecaster(), self.config.ensemble_weights.get("core_noncore", 0.45)),
            (SeasonalARForecaster(), self.config.ensemble_weights.get("seasonal_ar", 0.30)),
            (RidgeMacroForecaster(), self.config.ensemble_weights.get("ridge_macro", 0.25)),
        ]

    @property
    def dataset(self) -> ForecastDataset:
        return self._dataset

    def refresh_data(self, force_refresh: bool = False) -> dict[str, Any]:
        """Consulta al proveedor configurado (incluyendo macro y quincenal) y fusiona."""
        before = len(self._dataset.inpc)
        if hasattr(self.provider, "fetch_bundle"):
            bundle = self.provider.fetch_bundle(force_refresh=force_refresh)
            self._dataset.merge_observations(bundle.inpc)
            self._dataset.merge_macro(bundle.macro)
            self._dataset.merge_biweekly(bundle.biweekly)
        else:
            try:
                obs = self.provider.fetch(force_refresh=force_refresh)
            except TypeError:
                obs = self.provider.fetch()
            self._dataset.merge_observations(obs)
        added = len(self._dataset.inpc) - before
        latest = self._dataset.latest_ym()
        return {
            "added": added,
            "total_observations": len(self._dataset.inpc),
            "latest_inpc_ym": ym_to_str(latest) if latest else None,
            "sources": self.source_status(),
        }

    def source_status(self) -> dict[str, Any]:
        """Devuelve el estado actual de las fuentes INPC/macro/quincenal sin exponer tokens."""
        latest = self._dataset.latest_ym()
        latest_obs = self._dataset.inpc.get(latest) if latest else None
        latest_biw_k = self._dataset.latest_biweekly_key()
        active_sources = sorted({o.source for o in self._dataset.inpc.values()})
        if hasattr(self.provider, "status"):
            raw = self.provider.status()
            provider_list = raw.get("providers") if isinstance(raw.get("providers"), list) else [raw]
        else:
            provider_list = [
                {
                    "name": getattr(self.provider, "name", type(self.provider).__name__),
                    "configured": True,
                    "live": False,
                    "series_or_indicator": None,
                    "series_loaded": [],
                    "last_sync": None,
                    "last_count": len(self._dataset.inpc),
                    "last_error": None,
                }
            ]
        live_connected = any(
            bool(p.get("live")) and bool(p.get("configured")) and int(p.get("last_count") or 0) > 0
            for p in provider_list
        )
        # Encuesta Banxico mas reciente para el siguiente ejercicio y t+2.
        cons_summary: dict[str, dict[str, Any]] = {}
        if latest is not None:
            for yr in (latest[0] + 1, latest[0] + 2):
                found = self._dataset.latest_survey_consensus(yr)
                if found is not None:
                    cons_summary[str(yr)] = {
                        "yoy_pct": found[0],
                        "source": found[1],
                        "survey_ym": found[2],
                    }

        return {
            "latest_inpc_ym": ym_to_str(latest) if latest else None,
            "latest_inpc_value": latest_obs.value if latest_obs else None,
            "latest_inpc_source": latest_obs.source if latest_obs else None,
            "total_observations": len(self._dataset.inpc),
            "macro_observations": len(self._dataset.macro),
            "biweekly_observations": len(self._dataset.biweekly),
            "latest_biweekly": (
                f"{latest_biw_k[0]:04d}-{latest_biw_k[1]:02d}-Q{latest_biw_k[2]}"
                if latest_biw_k
                else None
            ),
            "has_core_split": self._dataset.has_core_split(),
            "latest_banxico_consensus": cons_summary,
            "live_connected": live_connected,
            "active_data_sources": active_sources,
            "providers": provider_list,
        }

    def add_observations(self, obs: Sequence[InpcObservation]) -> None:
        self._dataset.merge_observations(obs)

    def register_forecaster(self, forecaster: MonthlyInflationForecaster, weight: float = 0.25) -> None:
        """Permite conectar un modelo externo (ej. statsmodels, XGBoost, TabPFN)."""
        if weight <= 0:
            raise ValueError("El peso del forecaster debe ser positivo.")
        self._forecasters.append((forecaster, float(weight)))

    def _resolve_prev_uma_daily(self, target_year: int) -> float:
        prev_year = target_year - 1
        if prev_year in OFFICIAL_UMA_HISTORY:
            return OFFICIAL_UMA_HISTORY[prev_year].daily
        latest_official_year = max(OFFICIAL_UMA_HISTORY)
        if prev_year > latest_official_year:
            chain = self.predict_horizon(latest_official_year + 1, years=prev_year - latest_official_year)
            return chain[-1].scenarios["base"].uma_daily
        return OFFICIAL_UMA_HISTORY[min(OFFICIAL_UMA_HISTORY)].daily

    def _predict_single(
        self,
        target_year: int,
        working_ds: ForecastDataset,
        prev_uma_daily: float,
        prev_dec_inpc_override: float | None = None,
        as_of: YearMonth | None = None,
        consensus_yoy_pct: float | None = None,
        include_impact: bool = False,
        force_model: bool = False,
    ) -> tuple[UMAPrediction, float]:
        ref_year = target_year - 1
        base_year = target_year - 2

        official = OFFICIAL_UMA_HISTORY.get(target_year)
        if official is not None and not force_model and as_of is None:
            yoy = float(official.yoy_pct or 0.0)
            prev_dec_inpc = working_ds.get_inpc(base_year, 12) or 100.0
            dec_inpc = working_ds.get_inpc(ref_year, 12) or round(prev_dec_inpc * (1.0 + yoy / 100.0), 3)
            sc = UMAScenario(
                label="Oficial INEGI",
                percentile="Oficial",
                yoy_pct=yoy,
                inpc_dec_estimated=round(dec_inpc, 3),
                uma_daily=official.daily,
                uma_monthly=official.monthly,
                uma_annual=official.annual,
            )
            pred = UMAPrediction(
                target_year=target_year,
                mode="official",
                as_of=ym_to_str(working_ds.latest_ym()) if working_ds.latest_ym() else None,
                reference_year=ref_year,
                prev_uma_daily=prev_uma_daily,
                effective_from=official.effective_from,
                effective_until=official.effective_until,
                observed_months=12,
                forecast_months=0,
                consensus_yoy_pct=None,
                consensus_weight=0.0,
                regime={"regime": "oficial", "shock_probability": 0.0},
                model_breakdown={},
                feature_contributions_pct={},
                scenarios={"conservador": sc, "base": sc, "estresado": sc},
                payroll_impact=simulate_payroll_impact(prev_uma_daily, official.daily) if include_impact else None,
            )
            return pred, dec_inpc

        latest_ym = working_ds.latest_ym()
        if latest_ym is None:
            raise ValueError("El dataset INPC esta vacio.")

        reg_model = RegimeVolatilityModel()
        reg_state: RegimeVolatilityState = reg_model.fit(working_ds)

        obs_months_in_ref = [m for m in working_ds.observed_months_in_year(ref_year) if m <= 12]
        observed_count = len(obs_months_in_ref)
        target_end: YearMonth = (ref_year, 12)

        missing_months: list[YearMonth] = []
        cursor = next_ym(latest_ym)
        while cursor <= target_end:
            missing_months.append(cursor)
            cursor = next_ym(cursor)

        if prev_dec_inpc_override is not None:
            base_dec_inpc = float(prev_dec_inpc_override)
        else:
            existing_base = working_ds.get_inpc(base_year, 12)
            base_dec_inpc = existing_base if existing_base is not None else (working_ds.get_inpc(latest_ym[0], latest_ym[1]) or 100.0)

        latest_inpc = working_ds.get_inpc(latest_ym[0], latest_ym[1]) or base_dec_inpc

        # Ajustar y predecir con todos los forecasters registrados usando pesos por horizonte.
        model_results = []
        total_w = 0.0
        macro_active = False
        for forecaster, base_weight in self._forecasters:
            forecaster.fit(working_ds)
            res = forecaster.forecast(missing_months, working_ds)
            if res.metadata.get("uses_macro") == 1:
                macro_active = True
            w = _horizon_weight(res.model_name, base_weight, len(missing_months))
            model_results.append((res, w))
            total_w += w

        ensemble_monthly_log: dict[YearMonth, float] = {}
        for ym in missing_months:
            ensemble_monthly_log[ym] = (
                sum(res.monthly_log_returns.get(ym, 0.0032) * w for res, w in model_results) / total_w
                if total_w > 0
                else 0.0032
            )

        # Ajuste por 1a quincena publicada (si aplica al primer mes faltante).
        biweekly_used = False
        first_month_var_factor = 1.0
        if self.config.use_biweekly_nowcast and missing_months:
            adj = BiweeklyNowcastAdjuster.estimate_month_log_return(
                missing_months[0],
                latest_inpc,
                working_ds,
            )
            if adj is not None:
                biw_log, var_factor = adj
                ensemble_monthly_log[missing_months[0]] = biw_log
                first_month_var_factor = var_factor
                biweekly_used = True

        # Determinar consenso (manual del usuario o encuesta Banxico automatica si esta disponible).
        eff_consensus: float | None = float(consensus_yoy_pct) if consensus_yoy_pct is not None else None
        consensus_source: str | None = "user_override" if eff_consensus is not None else None
        if eff_consensus is None and self.config.use_auto_consensus and missing_months:
            survey = working_ds.latest_survey_consensus(target_year)
            if survey is not None:
                eff_consensus, consensus_source, _ = survey

        model_breakdown: dict[str, dict[str, Any]] = {}
        feature_contribs: dict[str, float] = {}

        for res, w in model_results:
            m_sum_log = sum(res.monthly_log_returns.get(ym, 0.0) for ym in missing_months)
            if biweekly_used and missing_months:
                m_sum_log = (
                    ensemble_monthly_log[missing_months[0]]
                    + sum(res.monthly_log_returns.get(ym, 0.0) for ym in missing_months[1:])
                )
            m_dec_est = latest_inpc * math.exp(m_sum_log)
            m_uma = compute_uma_from_inpc(prev_uma_daily, base_dec_inpc, m_dec_est, target_year)
            model_breakdown[res.model_name] = {
                "weight": round(w / total_w, 4) if total_w > 0 else 0.0,
                "yoy_pct": float(m_uma.yoy_pct or 0.0),
                "uma_daily": m_uma.daily,
                "residual_std_pct": round(res.residual_std * 100.0, 4),
            }
            if res.feature_contributions:
                feature_contribs = dict(res.feature_contributions)

        consensus_w = 0.0
        if self.config.use_consensus_anchor and eff_consensus is not None and missing_months:
            consensus_w = ConsensusAnchorModel.adaptive_weight(observed_count)
            anchor_map = ConsensusAnchorModel.implied_monthly_returns(
                consensus_yoy_pct=eff_consensus,
                target_year_prev_dec_inpc=base_dec_inpc,
                latest_observed_inpc=latest_inpc,
                missing_months=missing_months,
                dataset=working_ds,
            )
            for idx, ym in enumerate(missing_months):
                if biweekly_used and idx == 0:
                    continue  # Respeta la 1a quincena ya observada.
                ensemble_monthly_log[ym] = (
                    (1.0 - consensus_w) * ensemble_monthly_log[ym]
                    + consensus_w * anchor_map.get(ym, ensemble_monthly_log[ym])
                )
            c_uma = compute_uma_from_yoy(prev_uma_daily, eff_consensus / 100.0, target_year)
            model_breakdown["consensus_anchor"] = {
                "weight": round(consensus_w, 4),
                "yoy_pct": float(c_uma.yoy_pct or round(eff_consensus, 2)),
                "uma_daily": c_uma.daily,
                "residual_std_pct": 0.0,
            }

        cum_log_missing = sum(ensemble_monthly_log.get(ym, 0.0) for ym in missing_months)
        dec_est_base = latest_inpc * math.exp(cum_log_missing)

        sigma_garch = reg_model.cumulative_log_std(len(missing_months), first_month_var_factor=first_month_var_factor)
        if len(model_results) > 1 and missing_months:
            model_sums = [sum(res.monthly_log_returns.get(ym, 0.0) for ym in missing_months) for res, _ in model_results]
            mu_s = mean(model_sums)
            model_disp = math.sqrt(mean([(v - mu_s) ** 2 for v in model_sums]))
        else:
            model_disp = 0.0
        total_sigma = math.sqrt(sigma_garch * sigma_garch + model_disp * model_disp)

        if self.config.use_conformal_bands and missing_months:
            z_lo, z_hi = reg_model.conformal_quantiles()
        else:
            z_lo, z_hi = self.config.z_low, self.config.z_high

        dec_est_low = dec_est_base * math.exp(z_lo * total_sigma)
        dec_est_high = dec_est_base * math.exp(z_hi * total_sigma)

        sc_low = _build_scenario("Conservador (P10)", "P10", prev_uma_daily, base_dec_inpc, dec_est_low, target_year)
        sc_base = _build_scenario("Base (P50)", "P50", prev_uma_daily, base_dec_inpc, dec_est_base, target_year)
        sc_high = _build_scenario("Estresado (P90)", "P90", prev_uma_daily, base_dec_inpc, dec_est_high, target_year)

        mode = "nowcast" if observed_count > 0 else "forecast"
        pred = UMAPrediction(
            target_year=target_year,
            mode=mode,
            as_of=ym_to_str(as_of if as_of is not None else latest_ym),
            reference_year=ref_year,
            prev_uma_daily=float(r2(prev_uma_daily)),
            effective_from=f"{target_year}-02-01",
            effective_until=f"{target_year + 1}-01-31",
            observed_months=observed_count,
            forecast_months=len(missing_months),
            consensus_yoy_pct=round(eff_consensus, 2) if eff_consensus is not None else None,
            consensus_weight=round(consensus_w, 4),
            consensus_source=consensus_source,
            biweekly_used=biweekly_used,
            macro_features_active=macro_active,
            conformal_z={"low": round(z_lo, 4), "high": round(z_hi, 4)},
            regime=reg_state.to_dict(),
            model_breakdown=model_breakdown,
            feature_contributions_pct=feature_contribs,
            scenarios={
                "conservador": sc_low,
                "base": sc_base,
                "estresado": sc_high,
            },
            payroll_impact=simulate_payroll_impact(prev_uma_daily, sc_base.uma_daily) if include_impact else None,
        )
        return pred, dec_est_base

    def predict_year(
        self,
        target_year: int,
        as_of: str | YearMonth | None = None,
        consensus_yoy_pct: float | None = None,
        include_impact: bool = False,
        extra_observations: Sequence[InpcObservation] | None = None,
    ) -> UMAPrediction:
        ds = self._dataset.copy()
        if extra_observations:
            ds.merge_observations(extra_observations)
        cutoff = parse_ym(as_of) if as_of is not None else None
        force_model = cutoff is not None
        if cutoff is not None:
            ds = ds.truncate(cutoff)
        prev_uma = self._resolve_prev_uma_daily(target_year)
        pred, _ = self._predict_single(
            target_year=target_year,
            working_ds=ds,
            prev_uma_daily=prev_uma,
            as_of=cutoff,
            consensus_yoy_pct=consensus_yoy_pct,
            include_impact=include_impact,
            force_model=force_model,
        )
        return pred

    def predict_horizon(
        self,
        start_year: int,
        years: int = 3,
        consensus_yoy_pct: float | None = None,
        include_impact: bool = False,
        as_of: str | YearMonth | None = None,
        extra_observations: Sequence[InpcObservation] | None = None,
    ) -> list[UMAPrediction]:
        n_years = max(1, min(10, int(years)))
        ds = self._dataset.copy()
        if extra_observations:
            ds.merge_observations(extra_observations)
        cutoff = parse_ym(as_of) if as_of is not None else None
        if cutoff is not None:
            ds = ds.truncate(cutoff)

        results: list[UMAPrediction] = []
        prev_uma = (
            OFFICIAL_UMA_HISTORY[start_year - 1].daily
            if (start_year - 1) in OFFICIAL_UMA_HISTORY
            else self._resolve_prev_uma_daily(start_year)
        )
        prev_dec_est: float | None = ds.get_inpc(start_year - 2, 12)

        for idx in range(n_years):
            yr = start_year + idx
            cons = consensus_yoy_pct if idx == 0 else None
            pred, dec_est = self._predict_single(
                target_year=yr,
                working_ds=ds,
                prev_uma_daily=prev_uma,
                prev_dec_inpc_override=prev_dec_est if idx > 0 else None,
                as_of=cutoff,
                consensus_yoy_pct=cons,
                include_impact=include_impact,
                force_model=cutoff is not None or idx > 0,
            )
            results.append(pred)
            prev_uma = pred.scenarios["base"].uma_daily
            prev_dec_est = dec_est

        return results

    def backtest(
        self,
        years: Sequence[int] | None = None,
        cutoff_months: Sequence[int] = (1, 6, 10, 11),
    ) -> BacktestReport:
        return backtest_uma(self, years=years, cutoff_months=cutoff_months)
