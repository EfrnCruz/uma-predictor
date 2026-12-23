"""Modelos predictivos de inflacion mensual (v0.2.0):
- SeasonalARForecaster (AR(3) estacional desestacionalizado)
- CoreNonCoreForecaster (descomposicion Subyacente + No Subyacente)
- RidgeMacroForecaster (Ridge explicable + covariables macro FIX/Tasa/Subyacente)
- BiweeklyNowcastAdjuster (integracion de 1a quincena INPC)
- RegimeVolatilityModel (GMM/EM + GARCH(1,1))
- ConformalCalibration (bandas asimetricas calibradas sobre residuales historicos)
- ConsensusAnchorModel (encuesta Banxico con peso adaptativo)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Protocol, Sequence

from .data import ForecastDataset, YearMonth, next_ym, prev_ym
from .linalg import RidgeSolution, Z_10, Z_90, clamp, mean, solve_ridge, std, variance


@dataclass
class ForecasterResult:
    model_name: str
    monthly_log_returns: dict[YearMonth, float]
    residual_std: float
    feature_contributions: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, float | int | str] = field(default_factory=dict)


class MonthlyInflationForecaster(Protocol):
    name: str

    def fit(self, dataset: ForecastDataset) -> None:
        ...

    def forecast(self, target_months: Sequence[YearMonth], dataset: ForecastDataset) -> ForecasterResult:
        ...


def compute_seasonal_profile(
    returns_by_ym: dict[YearMonth, float],
    shrinkage: float = 2.5,
    half_life_years: float = 12.0,
) -> tuple[float, dict[int, float]]:
    """Media y estacionalidad mensual con ponderacion exponencial por recencia."""
    items = sorted(returns_by_ym.items())
    if not items:
        return 0.0032, {m: 0.0 for m in range(1, 13)}
    max_y = items[-1][0][0]
    decay = math.log(2.0) / max(3.0, half_life_years)

    def _w(year: int) -> float:
        return math.exp(-decay * max(0, max_y - year))

    w_sum = sum(_w(y) for (y, _), _ in items)
    global_mean = sum(_w(y) * v for (y, _), v in items) / max(w_sum, 1e-9)

    seasonal: dict[int, float] = {}
    for m in range(1, 13):
        m_items = [(y, v) for (y, mo), v in items if mo == m]
        if not m_items:
            seasonal[m] = 0.0
        else:
            wm_sum = sum(_w(y) for y, _ in m_items)
            dev_sum = sum(_w(y) * (v - global_mean) for y, v in m_items)
            seasonal[m] = dev_sum / (wm_sum + shrinkage)

    s_avg = mean(list(seasonal.values()))
    seasonal = {m: v - s_avg for m, v in seasonal.items()}
    return global_mean, seasonal


class _SingleSeriesSeasonalAR:
    """Auxiliar interno de AR(p) estacional regularizado con amortiguamiento multi-ano."""

    def __init__(self, ar_order: int = 3, ridge_lambda: float = 4.0, l1_cap: float = 0.88) -> None:
        self.ar_order = max(1, int(ar_order))
        self.ridge_lambda = float(ridge_lambda)
        self.l1_cap = float(l1_cap)
        self.global_mean: float = 0.0032
        self.seasonal: dict[int, float] = {m: 0.0 for m in range(1, 13)}
        self.weights: tuple[float, ...] = ()
        self.intercept: float = 0.0
        self.residual_std: float = 0.0030
        self.last_deseas: dict[YearMonth, float] = {}

    def fit_series(self, series: list[tuple[YearMonth, float]]) -> None:
        returns_by_ym = dict(series)
        self.global_mean, self.seasonal = compute_seasonal_profile(returns_by_ym)
        deseas: dict[YearMonth, float] = {
            ym: r - self.global_mean - self.seasonal[ym[1]]
            for ym, r in series
        }
        self.last_deseas = deseas

        x_rows: list[list[float]] = []
        y_vals: list[float] = []
        for ym, d_val in series:
            lags = [deseas.get(prev_ym(ym, k)) for k in range(1, self.ar_order + 1)]
            if any(v is None for v in lags):
                continue
            x_rows.append([float(v) for v in lags])  # type: ignore[arg-type]
            y_vals.append(d_val)

        if len(x_rows) < max(12, self.ar_order + 4):
            self.weights = (0.25,) + (0.0,) * (self.ar_order - 1)
            self.intercept = 0.0
            self.residual_std = max(0.0020, std(list(deseas.values())) if deseas else 0.0030)
            return

        sol = solve_ridge(x_rows, y_vals, lam=self.ridge_lambda, fit_intercept=False)
        weights = list(sol.weights)
        l1_norm = sum(abs(w) for w in weights)
        if l1_norm >= self.l1_cap:
            scale = self.l1_cap / l1_norm
            weights = [w * scale for w in weights]
        self.weights = tuple(weights)
        self.intercept = sol.intercept
        residuals = [
            y - sum(w * x for w, x in zip(self.weights, row))
            for row, y in zip(x_rows, y_vals)
        ]
        self.residual_std = max(0.0014, std(residuals))

    def forecast_series(
        self,
        target_months: Sequence[YearMonth],
        target_monthly_anchor: float | None = None,
    ) -> dict[YearMonth, float]:
        if not target_months:
            return {}
        history = dict(self.last_deseas)
        preds: dict[YearMonth, float] = {}
        ordered = sorted(set(target_months))
        target_set = set(ordered)

        start_ym = next_ym(max(history.keys())) if history else ordered[0]
        end_ym = ordered[-1]
        cursor = start_ym
        step = 0
        while cursor <= end_ym:
            step += 1
            lags = [history.get(prev_ym(cursor, k), 0.0) for k in range(1, self.ar_order + 1)]
            d_hat = self.intercept + sum(w * v for w, v in zip(self.weights, lags))
            # En horizontes > 12m, amortiguar suavemente hacia la media/meta de equilibrio.
            mean_step = self.global_mean
            if target_monthly_anchor is not None and step > 12:
                blend = 1.0 - math.exp(-(step - 12) / 14.0)
                mean_step = (1.0 - blend) * self.global_mean + blend * target_monthly_anchor
            d_hat = clamp(d_hat, -0.015, 0.018)
            history[cursor] = d_hat
            if cursor in target_set:
                preds[cursor] = clamp(mean_step + self.seasonal[cursor[1]] + d_hat, -0.012, 0.025)
            cursor = next_ym(cursor)
        return preds


class SeasonalARForecaster:
    """Modelo #46 (SARIMA/AR estacional) sobre log-retornos mensuales del INPC general."""

    def __init__(self, ar_order: int = 3, ridge_lambda: float = 4.0, name: str = "seasonal_ar") -> None:
        self.name = name
        self.ar_order = max(1, int(ar_order))
        self.ridge_lambda = float(ridge_lambda)
        self._model = _SingleSeriesSeasonalAR(ar_order=self.ar_order, ridge_lambda=self.ridge_lambda)

    def fit(self, dataset: ForecastDataset) -> None:
        self._model.fit_series(dataset.monthly_log_returns())

    def forecast(self, target_months: Sequence[YearMonth], dataset: ForecastDataset) -> ForecasterResult:
        # Meta de equilibrio anual ~3.5% -> ~0.287% mensual en log.
        anchor = math.log(1.035) / 12.0
        preds = self._model.forecast_series(target_months, target_monthly_anchor=anchor)
        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns=preds,
            residual_std=self._model.residual_std,
            metadata={
                "ar_order": self.ar_order,
                "global_monthly_mean_pct": round(self._model.global_mean * 100, 4),
            },
        )


class CoreNonCoreForecaster:
    """Descomposicion estructural: INPC Subyacente (persistente) + No Subyacente (estacional/volatil)."""

    def __init__(self, name: str = "core_noncore") -> None:
        self.name = name
        self._active_split = False
        self._w_core = 0.755
        self._core_ar = _SingleSeriesSeasonalAR(ar_order=3, ridge_lambda=4.0, l1_cap=0.88)
        self._noncore_ar = _SingleSeriesSeasonalAR(ar_order=1, ridge_lambda=10.0, l1_cap=0.60)
        self._fallback = SeasonalARForecaster(name=name)
        self._residual_std = 0.0028

    def fit(self, dataset: ForecastDataset) -> None:
        if not dataset.has_core_split(min_months=36):
            self._active_split = False
            self._fallback.fit(dataset)
            self._residual_std = self._fallback._model.residual_std
            return

        self._active_split = True
        head_map = dict(dataset.monthly_log_returns())
        core_series = dataset.component_log_returns("core")
        nc_series = dataset.component_log_returns("non_core")
        core_map = dict(core_series)
        nc_map = dict(nc_series)

        # Estimar peso efectivo de la canasta (w_core) con ventana reciente de hasta 60 meses.
        common = sorted(set(head_map) & set(core_map) & set(nc_map))[-60:]
        if len(common) >= 18:
            num = 0.0
            den = 0.0
            for ym in common:
                diff = core_map[ym] - nc_map[ym]
                num += (head_map[ym] - nc_map[ym]) * diff
                den += diff * diff
            self._w_core = clamp(num / den, 0.68, 0.84) if den > 1e-10 else 0.755
        else:
            self._w_core = 0.755

        self._core_ar.fit_series(core_series)
        self._noncore_ar.fit_series(nc_series)

        # Error combinado en los ultimos 60 meses.
        comb_resids = []
        for ym in common:
            recon = self._w_core * core_map[ym] + (1.0 - self._w_core) * nc_map[ym]
            comb_resids.append(head_map[ym] - recon)
        var_core = self._core_ar.residual_std ** 2
        var_nc = self._noncore_ar.residual_std ** 2
        var_recon = variance(comb_resids, ddof=1) if len(comb_resids) >= 6 else 0.0
        self._residual_std = max(
            0.0014,
            math.sqrt((self._w_core ** 2) * var_core + ((1.0 - self._w_core) ** 2) * var_nc + var_recon),
        )

    def forecast(self, target_months: Sequence[YearMonth], dataset: ForecastDataset) -> ForecasterResult:
        if not self._active_split:
            return self._fallback.forecast(target_months, dataset)
        anchor = math.log(1.035) / 12.0
        p_core = self._core_ar.forecast_series(target_months, target_monthly_anchor=anchor)
        p_nc = self._noncore_ar.forecast_series(target_months, target_monthly_anchor=anchor)
        combined = {
            ym: clamp(self._w_core * p_core[ym] + (1.0 - self._w_core) * p_nc[ym], -0.012, 0.025)
            for ym in sorted(set(target_months))
        }
        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns=combined,
            residual_std=self._residual_std,
            metadata={
                "split_active": 1,
                "w_core": round(self._w_core, 4),
            },
        )


class RidgeMacroForecaster:
    """Modelo #3 (Ridge desestacionalizado) con contribuciones explicables y decaimiento macro."""

    CANDIDATE_LAMBDAS = (5.0, 15.0, 45.0, 120.0)

    def __init__(self, name: str = "ridge_macro") -> None:
        self.name = name
        self._sol: RidgeSolution | None = None
        self._feature_names: tuple[str, ...] = ()
        self._global_mean: float = 0.0032
        self._seasonal: dict[int, float] = {m: 0.0 for m in range(1, 13)}
        self._residual_std: float = 0.0028
        self._use_macro: bool = False
        self._use_core: bool = False
        self._deseas_hist: dict[YearMonth, float] = {}
        self._returns_hist: dict[YearMonth, float] = {}
        self._core_hist: dict[YearMonth, float] = {}
        self._last_macro: dict[str, float] = {}

    def _build_features(
        self,
        ym: YearMonth,
        deseas_by_ym: dict[YearMonth, float],
        returns_by_ym: dict[YearMonth, float],
        core_by_ym: dict[YearMonth, float],
        dataset: ForecastDataset,
        use_macro: bool,
        use_core: bool,
        override_macro: dict[str, float] | None = None,
    ) -> list[float] | None:
        l1 = deseas_by_ym.get(prev_ym(ym, 1))
        l2 = deseas_by_ym.get(prev_ym(ym, 2))
        l3 = deseas_by_ym.get(prev_ym(ym, 3))
        if l1 is None or l2 is None or l3 is None:
            return None
        yoy_terms = [returns_by_ym.get(prev_ym(ym, k)) for k in range(1, 13)]
        if any(v is None for v in yoy_terms):
            return None
        yoy_12m = sum(v for v in yoy_terms if v is not None)
        ma3 = (l1 + l2 + l3) / 3.0
        feats = [l1, l2, l3, ma3, yoy_12m]
        if use_core:
            c_terms = [core_by_ym.get(prev_ym(ym, k)) for k in range(1, 13)]
            core_yoy = sum(v for v in c_terms if v is not None) if all(v is not None for v in c_terms) else yoy_12m
            feats.append(core_yoy)
        if use_macro:
            if override_macro is not None:
                fx_chg_2m = override_macro.get("fx_chg_2m", 0.0)
                fx_chg_6m = override_macro.get("fx_chg_6m", 0.0)
                rate = override_macro.get("policy_rate", 7.0)
            else:
                m_p2 = dataset.macro.get(prev_ym(ym, 2))
                m_p4 = dataset.macro.get(prev_ym(ym, 4))
                m_p6 = dataset.macro.get(prev_ym(ym, 6))
                fx_chg_2m = self._last_macro.get("fx_chg_2m", 0.0)
                if m_p2 and m_p4 and m_p2.fx_usd_mxn and m_p4.fx_usd_mxn and m_p4.fx_usd_mxn > 0:
                    fx_chg_2m = math.log(m_p2.fx_usd_mxn / m_p4.fx_usd_mxn)
                fx_chg_6m = self._last_macro.get("fx_chg_6m", 0.0)
                if m_p2 and m_p6 and m_p2.fx_usd_mxn and m_p6.fx_usd_mxn and m_p6.fx_usd_mxn > 0:
                    fx_chg_6m = math.log(m_p2.fx_usd_mxn / m_p6.fx_usd_mxn)
                rate = (
                    m_p2.policy_rate
                    if m_p2 and m_p2.policy_rate is not None
                    else self._last_macro.get("policy_rate", 7.0)
                )
            feats.extend([fx_chg_2m, fx_chg_6m, rate])
        return feats

    def fit(self, dataset: ForecastDataset) -> None:
        series = dataset.monthly_log_returns()
        returns_by_ym = dict(series)
        core_by_ym = dict(dataset.component_log_returns("core"))
        self._global_mean, self._seasonal = compute_seasonal_profile(returns_by_ym)
        deseas_by_ym = {
            ym: r - self._global_mean - self._seasonal[ym[1]]
            for ym, r in series
        }
        self._deseas_hist = deseas_by_ym
        self._returns_hist = returns_by_ym
        self._core_hist = core_by_ym
        self._use_core = len(core_by_ym) >= 36
        macro_count = sum(1 for m in dataset.macro.values() if m.fx_usd_mxn is not None or m.policy_rate is not None)
        self._use_macro = macro_count >= 36

        names = [
            "deseas_rezago_1m",
            "deseas_rezago_2m",
            "deseas_rezago_3m",
            "deseas_media_3m",
            "inercia_anual",
        ]
        if self._use_core:
            names.append("subyacente_anual")
        if self._use_macro:
            names.extend(["tipo_cambio_2m", "tipo_cambio_6m", "tasa_objetivo"])
        self._feature_names = tuple(names)

        self._last_macro = {}
        if self._use_macro:
            for ym in sorted(dataset.macro):
                mc = dataset.macro[ym]
                if mc.policy_rate is not None:
                    self._last_macro["policy_rate"] = mc.policy_rate
                mp2 = dataset.macro.get(prev_ym(ym, 2))
                mp4 = dataset.macro.get(prev_ym(ym, 4))
                if mc.fx_usd_mxn and mp2 and mp2.fx_usd_mxn and mp2.fx_usd_mxn > 0:
                    self._last_macro["fx_chg_2m"] = math.log(mc.fx_usd_mxn / mp2.fx_usd_mxn)
                if mc.fx_usd_mxn and mp4 and mp4.fx_usd_mxn and mp4.fx_usd_mxn > 0:
                    self._last_macro["fx_chg_6m"] = math.log(mc.fx_usd_mxn / mp4.fx_usd_mxn)

        start_macro_ym = min(
            (ym for ym, m in dataset.macro.items() if m.fx_usd_mxn is not None or m.policy_rate is not None),
            default=None,
        )
        x_rows: list[list[float]] = []
        y_vals: list[float] = []
        for ym, d_val in deseas_by_ym.items():
            if self._use_macro and start_macro_ym is not None and ym < next_ym(start_macro_ym, 6):
                continue
            row = self._build_features(ym, deseas_by_ym, returns_by_ym, core_by_ym, dataset, self._use_macro, self._use_core)
            if row is not None:
                x_rows.append(row)
                y_vals.append(d_val)

        if len(x_rows) < 24 and self._use_macro:
            self._use_macro = False
            self._feature_names = tuple(n for n in self._feature_names if n not in ("tipo_cambio_2m", "tipo_cambio_6m", "tasa_objetivo"))
            x_rows, y_vals = [], []
            for ym, d_val in deseas_by_ym.items():
                row = self._build_features(ym, deseas_by_ym, returns_by_ym, core_by_ym, dataset, False, self._use_core)
                if row is not None:
                    x_rows.append(row)
                    y_vals.append(d_val)

        if len(x_rows) < 20:
            self._sol = None
            self._residual_std = max(0.0020, std(list(deseas_by_ym.values())) if deseas_by_ym else 0.0028)
            return

        best_lam = self.CANDIDATE_LAMBDAS[1]
        best_mse = float("inf")
        val_size = min(18, max(8, len(x_rows) // 5))
        split = len(x_rows) - val_size
        if split >= 20:
            x_tr, y_tr = x_rows[:split], y_vals[:split]
            x_va, y_va = x_rows[split:], y_vals[split:]
            for lam in self.CANDIDATE_LAMBDAS:
                cand = solve_ridge(x_tr, y_tr, lam=lam, fit_intercept=True)
                mse = mean([(yt - cand.predict(xt)) ** 2 for xt, yt in zip(x_va, y_va)])
                if mse < best_mse:
                    best_mse = mse
                    best_lam = lam

        self._sol = solve_ridge(x_rows, y_vals, lam=best_lam, fit_intercept=True)
        residuals = [yt - self._sol.predict(xt) for xt, yt in zip(x_rows, y_vals)]
        self._residual_std = max(0.0014, std(residuals))

    def forecast(self, target_months: Sequence[YearMonth], dataset: ForecastDataset) -> ForecasterResult:
        if not target_months:
            return ForecasterResult(self.name, {}, self._residual_std)
        ordered_targets = sorted(set(target_months))
        target_set = set(ordered_targets)
        deseas_hist = dict(self._deseas_hist)
        ret_hist = dict(self._returns_hist)
        core_hist = dict(self._core_hist)
        preds: dict[YearMonth, float] = {}
        contrib_acc: dict[str, float] = {k: 0.0 for k in self._feature_names}
        contrib_count = 0

        orig_fx2 = self._last_macro.get("fx_chg_2m", 0.0)
        orig_fx6 = self._last_macro.get("fx_chg_6m", 0.0)
        orig_rate = self._last_macro.get("policy_rate", 7.0)
        anchor = math.log(1.035) / 12.0

        start_ym = next_ym(max(deseas_hist.keys())) if deseas_hist else ordered_targets[0]
        end_ym = ordered_targets[-1]
        cursor = start_ym
        step = 0
        while cursor <= end_ym:
            step += 1
            override_macro = None
            if self._use_macro:
                fx_decay = 0.45 ** max(0, step - 1)
                rate_blend = 1.0 - math.exp(-step / 10.0)
                override_macro = {
                    "fx_chg_2m": orig_fx2 * fx_decay,
                    "fx_chg_6m": orig_fx6 * fx_decay,
                    "policy_rate": (1.0 - rate_blend) * orig_rate + rate_blend * 7.0,
                }
            if self._sol is None:
                d_hat = 0.0
            else:
                feats = self._build_features(
                    cursor,
                    deseas_hist,
                    ret_hist,
                    core_hist,
                    dataset,
                    self._use_macro,
                    self._use_core,
                    override_macro=override_macro,
                )
                if feats is None:
                    d_hat = 0.0
                else:
                    d_hat = self._sol.predict(feats)
                    if cursor in target_set:
                        step_contrib = self._sol.contributions(feats, self._feature_names)
                        for k, v in step_contrib.items():
                            contrib_acc[k] = contrib_acc.get(k, 0.0) + v
                        contrib_count += 1
            # Amortigua la desviacion desestacionalizada en pasos futuros para evitar deriva acumulada.
            d_hat = clamp(d_hat * (0.90 ** max(0, step - 1)), -0.015, 0.018)
            mean_step = self._global_mean
            if step > 12:
                bl = 1.0 - math.exp(-(step - 12) / 14.0)
                mean_step = (1.0 - bl) * self._global_mean + bl * anchor
            r_hat = clamp(mean_step + self._seasonal[cursor[1]] + d_hat, -0.012, 0.025)
            deseas_hist[cursor] = d_hat
            ret_hist[cursor] = r_hat
            if cursor not in core_hist:
                core_hist[cursor] = r_hat
            if cursor in target_set:
                preds[cursor] = r_hat
            cursor = next_ym(cursor)

        avg_contribs = (
            {k: round((v / contrib_count) * 100.0, 4) for k, v in contrib_acc.items()}
            if contrib_count > 0
            else {}
        )
        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns=preds,
            residual_std=self._residual_std,
            feature_contributions=avg_contribs,
            metadata={
                "selected_lambda": self._sol.lam if self._sol else 0.0,
                "uses_macro": 1 if self._use_macro else 0,
                "uses_core": 1 if self._use_core else 0,
            },
        )


class BiweeklyNowcastAdjuster:
    """Ajusta el log-retorno mensual cuando ya se publico la 1a quincena (SP8664)."""

    @staticmethod
    def estimate_month_log_return(
        ym: YearMonth,
        prev_monthly_inpc: float,
        dataset: ForecastDataset,
    ) -> tuple[float, float] | None:
        """Devuelve (log_return_estimado, factor_varianza) o None si no hay quincenal nuevo."""
        if prev_monthly_inpc <= 0:
            return None
        q1 = dataset.biweekly.get((ym[0], ym[1], 1))
        q2 = dataset.biweekly.get((ym[0], ym[1], 2))
        if q1 is None:
            return None
        if q2 is not None:
            avg_month = (q1.value + q2.value) / 2.0
            return (math.log(avg_month / prev_monthly_inpc), 0.10)

        # Estima la 2a quincena usando la relacion historica Q2/Q1 del mismo mes calendario.
        ratios: list[float] = []
        for (by, bm, bf), obs1 in dataset.biweekly.items():
            if bf != 1 or bm != ym[1] or by == ym[0]:
                continue
            obs2 = dataset.biweekly.get((by, bm, 2))
            if obs2 is not None and obs1.value > 0:
                ratios.append(obs2.value / obs1.value)
        q2_factor = mean(ratios) if ratios else 1.0018
        q2_est = q1.value * clamp(q2_factor, 0.992, 1.012)
        est_monthly = (q1.value + q2_est) / 2.0
        # Al conocer la 1a quincena, la varianza restante del mes cae drasticamente (~25%).
        return (clamp(math.log(est_monthly / prev_monthly_inpc), -0.015, 0.025), 0.25)


@dataclass(frozen=True)
class RegimeVolatilityState:
    regime: str  # "anclado" | "choque"
    shock_probability: float
    anchored_mean_pct: float
    shock_mean_pct: float
    monthly_garch_std_pct: float
    latest_yoy_pct: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _gaussian_pdf(x: float, mu: float, sigma: float) -> float:
    s = max(sigma, 1e-4)
    z = (x - mu) / s
    return math.exp(-0.5 * z * z) / (s * math.sqrt(2.0 * math.pi))


class RegimeVolatilityModel:
    """GMM 1D via EM (#30/#31) para regimen inflacionario + recursion GARCH(1,1) para volatilidad."""

    def __init__(self, alpha: float = 0.15, beta: float = 0.75) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._base_monthly_var: float = 0.0026 ** 2
        self._latest_sigma: float = 0.0026
        self._z_scores: list[float] = []
        self._state = RegimeVolatilityState(
            regime="anclado",
            shock_probability=0.15,
            anchored_mean_pct=3.8,
            shock_mean_pct=6.5,
            monthly_garch_std_pct=0.26,
            latest_yoy_pct=3.8,
        )

    @property
    def state(self) -> RegimeVolatilityState:
        return self._state

    def fit(self, dataset: ForecastDataset) -> RegimeVolatilityState:
        yoy_vals = [v for _, v in dataset.yoy_series()]
        ret_series = dataset.monthly_log_returns()
        returns_by_ym = dict(ret_series)
        global_mean, seasonal = compute_seasonal_profile(returns_by_ym)

        resids = [r - global_mean - seasonal[ym[1]] for ym, r in ret_series]
        self._z_scores = []
        if len(resids) >= 12:
            uncond_var = max(0.0017 ** 2, variance(resids, ddof=1))
            omega = max(1e-7, (1.0 - self.alpha - self.beta) * uncond_var)
            sig2 = uncond_var
            for e in resids:
                sigma_t = max(0.0015, math.sqrt(sig2))
                self._z_scores.append(e / sigma_t)
                sig2 = omega + self.alpha * (e * e) + self.beta * sig2
            self._base_monthly_var = uncond_var
            self._latest_sigma = clamp(math.sqrt(sig2), 0.0016, 0.0085)
        else:
            self._base_monthly_var = 0.0026 ** 2
            self._latest_sigma = 0.0026

        if len(yoy_vals) < 16:
            latest_yoy = yoy_vals[-1] if yoy_vals else 0.038
            self._state = RegimeVolatilityState(
                regime="choque" if latest_yoy > 0.055 else "anclado",
                shock_probability=0.75 if latest_yoy > 0.055 else 0.15,
                anchored_mean_pct=3.8,
                shock_mean_pct=6.5,
                monthly_garch_std_pct=round(self._latest_sigma * 100.0, 4),
                latest_yoy_pct=round(latest_yoy * 100.0, 2),
            )
            return self._state

        sorted_y = sorted(yoy_vals)
        mu1 = sorted_y[len(sorted_y) // 3]
        mu2 = sorted_y[(2 * len(sorted_y)) // 3]
        if abs(mu2 - mu1) < 0.005:
            mu1 -= 0.006
            mu2 += 0.012
        s1 = max(0.006, std(yoy_vals) * 0.6)
        s2 = max(0.008, std(yoy_vals) * 0.8)
        pi1, pi2 = 0.70, 0.30

        for _ in range(30):
            resp1: list[float] = []
            resp2: list[float] = []
            for x in yoy_vals:
                p1 = pi1 * _gaussian_pdf(x, mu1, s1)
                p2 = pi2 * _gaussian_pdf(x, mu2, s2)
                denom = p1 + p2
                r1 = (p1 / denom) if denom > 1e-18 else 0.5
                resp1.append(r1)
                resp2.append(1.0 - r1)
            n1 = max(1e-6, sum(resp1))
            n2 = max(1e-6, sum(resp2))
            n = float(len(yoy_vals))
            pi1 = clamp(n1 / n, 0.05, 0.95)
            pi2 = 1.0 - pi1
            mu1 = sum(r * x for r, x in zip(resp1, yoy_vals)) / n1
            mu2 = sum(r * x for r, x in zip(resp2, yoy_vals)) / n2
            s1 = max(0.005, math.sqrt(sum(r * (x - mu1) ** 2 for r, x in zip(resp1, yoy_vals)) / n1))
            s2 = max(0.006, math.sqrt(sum(r * (x - mu2) ** 2 for r, x in zip(resp2, yoy_vals)) / n2))

        if mu1 > mu2:
            mu1, mu2 = mu2, mu1
            s1, s2 = s2, s1
            pi1, pi2 = pi2, pi1

        latest_yoy = yoy_vals[-1]
        p1_now = pi1 * _gaussian_pdf(latest_yoy, mu1, s1)
        p2_now = pi2 * _gaussian_pdf(latest_yoy, mu2, s2)
        p_shock = (p2_now / (p1_now + p2_now)) if (p1_now + p2_now) > 1e-18 else (1.0 if latest_yoy > 0.055 else 0.0)
        regime = "choque" if p_shock >= 0.5 else "anclado"

        self._state = RegimeVolatilityState(
            regime=regime,
            shock_probability=round(p_shock, 4),
            anchored_mean_pct=round(mu1 * 100.0, 2),
            shock_mean_pct=round(mu2 * 100.0, 2),
            monthly_garch_std_pct=round(self._latest_sigma * 100.0, 4),
            latest_yoy_pct=round(latest_yoy * 100.0, 2),
        )
        return self._state

    def conformal_quantiles(self) -> tuple[float, float]:
        """Cuantiles asimetricos P10/P90 calibrados con residuales estandarizados (Conformal)."""
        scores = sorted(self._z_scores[-120:])
        n = len(scores)
        if n < 30:
            return (Z_10, Z_90)
        idx_lo = max(0, min(n - 1, int(math.floor(0.10 * (n + 1))) - 1))
        idx_hi = max(0, min(n - 1, int(math.ceil(0.90 * (n + 1))) - 1))
        emp_lo = clamp(scores[idx_lo], -2.2, -0.75)
        emp_hi = clamp(scores[idx_hi], 0.75, 2.2)
        # Shrinkage leve hacia los cuantiles gaussianos para evitar ruido de cola.
        w_emp = min(0.65, n / 120.0)
        z_lo = w_emp * emp_lo + (1.0 - w_emp) * Z_10
        z_hi = w_emp * emp_hi + (1.0 - w_emp) * Z_90
        return (round(z_lo, 4), round(z_hi, 4))

    def cumulative_log_std(
        self,
        horizon_months: int,
        first_month_var_factor: float = 1.0,
    ) -> float:
        """Desviacion estandar acumulada en log-INPC para `horizon_months` meses faltantes."""
        h = max(0, int(horizon_months))
        if h == 0:
            return 0.0
        omega = max(1e-7, (1.0 - self.alpha - self.beta) * self._base_monthly_var)
        sig2 = self._latest_sigma ** 2
        total_var = 0.0
        persistence = self.alpha + self.beta
        for i in range(h):
            sig2 = omega + persistence * sig2
            total_var += sig2 * (first_month_var_factor if i == 0 else 1.0)
        autocorr_mult = 1.0 + 0.30 * (min(max(h - 1, 0), 6) / 6.0)
        regime_mult = 1.0 + 0.15 * self._state.shock_probability
        return math.sqrt(total_var) * autocorr_mult * regime_mult


class ConsensusAnchorModel:
    """Convierte una expectativa de cierre anual (ej. encuesta Banxico) en log-retornos mensuales."""

    @staticmethod
    def implied_monthly_returns(
        consensus_yoy_pct: float,
        target_year_prev_dec_inpc: float,
        latest_observed_inpc: float,
        missing_months: Sequence[YearMonth],
        dataset: ForecastDataset,
    ) -> dict[YearMonth, float]:
        if not missing_months or target_year_prev_dec_inpc <= 0 or latest_observed_inpc <= 0:
            return {}
        target_dec_inpc = target_year_prev_dec_inpc * (1.0 + (consensus_yoy_pct / 100.0))
        required_total_log = math.log(target_dec_inpc / latest_observed_inpc)

        returns_by_ym = dict(dataset.monthly_log_returns())
        _, seasonal = compute_seasonal_profile(returns_by_ym)
        n = len(missing_months)
        mean_seasonal = mean([seasonal[m] for _, m in missing_months])
        base_step = required_total_log / n
        return {
            ym: clamp(base_step + (seasonal[ym[1]] - mean_seasonal), -0.015, 0.025)
            for ym in missing_months
        }

    @staticmethod
    def adaptive_weight(observed_months_in_ref_year: int) -> float:
        """Peso adaptativo calibrado: mayor en ene-jun (info prospectiva), minimo en oct-nov."""
        if observed_months_in_ref_year <= 2:
            return 0.65
        if observed_months_in_ref_year <= 6:
            return 0.50
        if observed_months_in_ref_year <= 9:
            return 0.20
        return 0.04
