"""Modelos predictivos de inflacion mensual (SARIMA/AR estacional, Ridge explicable, GMM+GARCH)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Protocol, Sequence

from .data import ForecastDataset, YearMonth, next_ym, prev_ym, ym_to_str
from .linalg import RidgeSolution, clamp, mean, solve_ridge, std, variance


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
) -> tuple[float, dict[int, float]]:
    """Calcula media global y efecto estacional suavizado por mes calendario (1..12)."""
    all_vals = list(returns_by_ym.values())
    if not all_vals:
        return 0.0033, {m: 0.0 for m in range(1, 13)}
    global_mean = mean(all_vals)
    seasonal: dict[int, float] = {}
    for m in range(1, 13):
        vals = [v for (y, mo), v in returns_by_ym.items() if mo == m]
        # Shrinkage bayesiano suave hacia 0 para evitar ruido cuando hay pocos anos.
        if not vals:
            seasonal[m] = 0.0
        else:
            dev_sum = sum(v - global_mean for v in vals)
            seasonal[m] = dev_sum / (len(vals) + shrinkage)
    # Centrar para que la suma anual de efectos estacionales sea exactamente 0.
    s_avg = mean(list(seasonal.values()))
    seasonal = {m: v - s_avg for m, v in seasonal.items()}
    return global_mean, seasonal


class SeasonalARForecaster:
    """Modelo #46 (SARIMA/AR estacional) sobre log-retornos mensuales del INPC."""

    def __init__(self, ar_order: int = 3, ridge_lambda: float = 4.0, name: str = "seasonal_ar") -> None:
        self.name = name
        self.ar_order = max(1, int(ar_order))
        self.ridge_lambda = float(ridge_lambda)
        self._global_mean: float = 0.0033
        self._seasonal: dict[int, float] = {m: 0.0 for m in range(1, 13)}
        self._weights: tuple[float, ...] = ()
        self._intercept: float = 0.0
        self._residual_std: float = 0.0030
        self._last_deseas: dict[YearMonth, float] = {}

    def fit(self, dataset: ForecastDataset) -> None:
        series = dataset.monthly_log_returns()
        returns_by_ym = dict(series)
        self._global_mean, self._seasonal = compute_seasonal_profile(returns_by_ym)

        deseas: dict[YearMonth, float] = {
            ym: r - self._global_mean - self._seasonal[ym[1]]
            for ym, r in series
        }
        self._last_deseas = deseas

        x_rows: list[list[float]] = []
        y_vals: list[float] = []
        for ym, d_val in series:
            lags = [deseas.get(prev_ym(ym, k)) for k in range(1, self.ar_order + 1)]
            if any(v is None for v in lags):
                continue
            x_rows.append([float(v) for v in lags])  # type: ignore[arg-type]
            y_vals.append(d_val)

        if len(x_rows) < max(12, self.ar_order + 4):
            self._weights = (0.25,) + (0.0,) * (self.ar_order - 1)
            self._intercept = 0.0
            self._residual_std = max(0.0020, std(list(deseas.values())) if deseas else 0.0030)
            return

        sol = solve_ridge(x_rows, y_vals, lam=self.ridge_lambda, fit_intercept=False)
        weights = list(sol.weights)
        l1_norm = sum(abs(w) for w in weights)
        if l1_norm >= 0.90:
            scale = 0.88 / l1_norm
            weights = [w * scale for w in weights]
        self._weights = tuple(weights)
        self._intercept = sol.intercept

        residuals = [
            y - sum(w * x for w, x in zip(self._weights, row))
            for row, y in zip(x_rows, y_vals)
        ]
        self._residual_std = max(0.0015, std(residuals))

    def forecast(self, target_months: Sequence[YearMonth], dataset: ForecastDataset) -> ForecasterResult:
        if not target_months:
            return ForecasterResult(self.name, {}, self._residual_std)
        history = dict(self._last_deseas)
        preds: dict[YearMonth, float] = {}
        ordered_targets = sorted(set(target_months))

        # Asegurar continuidad desde el ultimo mes observado hasta el ultimo target.
        start_ym = next_ym(max(history.keys())) if history else ordered_targets[0]
        end_ym = ordered_targets[-1]
        cursor = start_ym
        while cursor <= end_ym:
            lags = [history.get(prev_ym(cursor, k), 0.0) for k in range(1, self.ar_order + 1)]
            d_hat = self._intercept + sum(w * v for w, v in zip(self._weights, lags))
            d_hat = clamp(d_hat, -0.015, 0.018)
            history[cursor] = d_hat
            if cursor in ordered_targets:
                r_hat = self._global_mean + self._seasonal[cursor[1]] + d_hat
                preds[cursor] = clamp(r_hat, -0.012, 0.025)
            cursor = next_ym(cursor)

        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns=preds,
            residual_std=self._residual_std,
            metadata={
                "ar_order": self.ar_order,
                "global_monthly_mean_pct": round(self._global_mean * 100, 4),
            },
        )


class RidgeMacroForecaster:
    """Modelo #3 (Ridge regularizado) con contribuciones aditivas explicables estilo #20 (EBM)."""

    CANDIDATE_LAMBDAS = (1.0, 4.0, 12.0, 36.0)

    def __init__(self, name: str = "ridge_macro") -> None:
        self.name = name
        self._sol: RidgeSolution | None = None
        self._feature_names: tuple[str, ...] = ()
        self._residual_std: float = 0.0030
        self._fallback_mean: float = 0.0033
        self._use_macro: bool = False
        self._returns_hist: dict[YearMonth, float] = {}
        self._last_macro: dict[str, float] = {}

    def _build_features(
        self,
        ym: YearMonth,
        returns_by_ym: dict[YearMonth, float],
        dataset: ForecastDataset,
        use_macro: bool,
    ) -> list[float] | None:
        l1 = returns_by_ym.get(prev_ym(ym, 1))
        l2 = returns_by_ym.get(prev_ym(ym, 2))
        l3 = returns_by_ym.get(prev_ym(ym, 3))
        l12 = returns_by_ym.get(prev_ym(ym, 12))
        if l1 is None or l2 is None or l3 is None or l12 is None:
            return None
        ma3 = (l1 + l2 + l3) / 3.0
        # Inflacion interanual aproximada (log) de los 12 meses previos hasta t-1.
        yoy_terms = [returns_by_ym.get(prev_ym(ym, k)) for k in range(1, 13)]
        yoy_12m = sum(v for v in yoy_terms if v is not None) if all(v is not None for v in yoy_terms) else l12 * 12.0
        angle = 2.0 * math.pi * (ym[1] - 1) / 12.0
        feats = [
            l1,
            l2,
            l3,
            l12,
            ma3,
            yoy_12m,
            math.sin(angle),
            math.cos(angle),
            math.sin(2.0 * angle),
            math.cos(2.0 * angle),
        ]
        if use_macro:
            m_prev = dataset.macro.get(prev_ym(ym, 1))
            m_prev2 = dataset.macro.get(prev_ym(ym, 2))
            fx_chg = 0.0
            if m_prev and m_prev2 and m_prev.fx_usd_mxn and m_prev2.fx_usd_mxn and m_prev2.fx_usd_mxn > 0:
                fx_chg = math.log(m_prev.fx_usd_mxn / m_prev2.fx_usd_mxn)
            else:
                fx_chg = self._last_macro.get("fx_chg", 0.0)
            rate = (
                m_prev.policy_rate
                if m_prev and m_prev.policy_rate is not None
                else self._last_macro.get("policy_rate", 0.0)
            )
            feats.extend([fx_chg, rate])
        return feats

    def fit(self, dataset: ForecastDataset) -> None:
        series = dataset.monthly_log_returns()
        returns_by_ym = dict(series)
        self._returns_hist = returns_by_ym
        self._fallback_mean = mean([r for _, r in series]) if series else 0.0033
        self._use_macro = dataset.has_macro_features()

        base_names = (
            "rezago_1m",
            "rezago_2m",
            "rezago_3m",
            "estacional_12m",
            "media_movil_3m",
            "inercia_anual",
            "armonica_sin12",
            "armonica_cos12",
            "armonica_sin6",
            "armonica_cos6",
        )
        self._feature_names = base_names + (("tipo_cambio_chg", "tasa_objetivo") if self._use_macro else ())

        if self._use_macro:
            for ym in sorted(dataset.macro):
                m_curr = dataset.macro[ym]
                if m_curr.policy_rate is not None:
                    self._last_macro["policy_rate"] = m_curr.policy_rate
                m_p = dataset.macro.get(prev_ym(ym, 1))
                if m_curr.fx_usd_mxn and m_p and m_p.fx_usd_mxn and m_p.fx_usd_mxn > 0:
                    self._last_macro["fx_chg"] = math.log(m_curr.fx_usd_mxn / m_p.fx_usd_mxn)

        x_rows: list[list[float]] = []
        y_vals: list[float] = []
        for ym, r_val in series:
            row = self._build_features(ym, returns_by_ym, dataset, self._use_macro)
            if row is not None:
                x_rows.append(row)
                y_vals.append(r_val)

        if len(x_rows) < 20:
            self._sol = None
            self._residual_std = max(0.0020, std([r for _, r in series]) if series else 0.0030)
            return

        # Seleccion temporal de lambda (sin fuga aleatoria).
        best_lam = self.CANDIDATE_LAMBDAS[1]
        best_mse = float("inf")
        val_size = min(12, max(6, len(x_rows) // 5))
        split = len(x_rows) - val_size
        if split >= 15:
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
        self._residual_std = max(0.0015, std(residuals))

    def forecast(self, target_months: Sequence[YearMonth], dataset: ForecastDataset) -> ForecasterResult:
        if not target_months:
            return ForecasterResult(self.name, {}, self._residual_std)
        ordered_targets = sorted(set(target_months))
        history = dict(self._returns_hist)
        preds: dict[YearMonth, float] = {}
        contrib_acc: dict[str, float] = {k: 0.0 for k in self._feature_names}
        contrib_count = 0

        start_ym = next_ym(max(history.keys())) if history else ordered_targets[0]
        end_ym = ordered_targets[-1]
        cursor = start_ym
        while cursor <= end_ym:
            if self._sol is None:
                r_hat = self._fallback_mean
            else:
                feats = self._build_features(cursor, history, dataset, self._use_macro)
                if feats is None:
                    r_hat = self._fallback_mean
                else:
                    r_hat = self._sol.predict(feats)
                    if cursor in ordered_targets:
                        step_contrib = self._sol.contributions(feats, self._feature_names)
                        for k, v in step_contrib.items():
                            contrib_acc[k] = contrib_acc.get(k, 0.0) + v
                        contrib_count += 1
            r_hat = clamp(r_hat, -0.012, 0.025)
            history[cursor] = r_hat
            if cursor in ordered_targets:
                preds[cursor] = r_hat
            cursor = next_ym(cursor)

        avg_contribs: dict[str, float] = {}
        if contrib_count > 0:
            avg_contribs = {
                k: round((v / contrib_count) * 100.0, 4)
                for k, v in contrib_acc.items()
            }

        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns=preds,
            residual_std=self._residual_std,
            feature_contributions=avg_contribs,
            metadata={
                "selected_lambda": self._sol.lam if self._sol else 0.0,
                "uses_macro": 1 if self._use_macro else 0,
            },
        )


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
        self._base_monthly_var: float = 0.0028 ** 2
        self._latest_sigma: float = 0.0028
        self._state = RegimeVolatilityState(
            regime="anclado",
            shock_probability=0.15,
            anchored_mean_pct=3.8,
            shock_mean_pct=6.8,
            monthly_garch_std_pct=0.28,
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

        # Residuales mensuales para GARCH(1,1).
        resids = [r - global_mean - seasonal[ym[1]] for ym, r in ret_series]
        if len(resids) >= 12:
            uncond_var = max(0.0018 ** 2, variance(resids, ddof=1))
            omega = max(1e-7, (1.0 - self.alpha - self.beta) * uncond_var)
            sig2 = uncond_var
            for e in resids:
                sig2 = omega + self.alpha * (e * e) + self.beta * sig2
            self._base_monthly_var = uncond_var
            self._latest_sigma = clamp(math.sqrt(sig2), 0.0018, 0.0085)
        else:
            self._base_monthly_var = 0.0028 ** 2
            self._latest_sigma = 0.0028

        # GMM de 2 componentes via EM sobre YoY movil.
        if len(yoy_vals) < 16:
            latest_yoy = yoy_vals[-1] if yoy_vals else 0.038
            self._state = RegimeVolatilityState(
                regime="choque" if latest_yoy > 0.055 else "anclado",
                shock_probability=0.75 if latest_yoy > 0.055 else 0.15,
                anchored_mean_pct=3.8,
                shock_mean_pct=6.8,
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
            # E-step
            resp1: list[float] = []
            resp2: list[float] = []
            for x in yoy_vals:
                p1 = pi1 * _gaussian_pdf(x, mu1, s1)
                p2 = pi2 * _gaussian_pdf(x, mu2, s2)
                denom = p1 + p2
                if denom <= 1e-18:
                    r1 = 0.5
                else:
                    r1 = p1 / denom
                resp1.append(r1)
                resp2.append(1.0 - r1)
            # M-step
            n1 = max(1e-6, sum(resp1))
            n2 = max(1e-6, sum(resp2))
            n = float(len(yoy_vals))
            pi1 = clamp(n1 / n, 0.05, 0.95)
            pi2 = 1.0 - pi1
            mu1 = sum(r * x for r, x in zip(resp1, yoy_vals)) / n1
            mu2 = sum(r * x for r, x in zip(resp2, yoy_vals)) / n2
            s1 = max(0.005, math.sqrt(sum(r * (x - mu1) ** 2 for r, x in zip(resp1, yoy_vals)) / n1))
            s2 = max(0.006, math.sqrt(sum(r * (x - mu2) ** 2 for r, x in zip(resp2, yoy_vals)) / n2))

        # Ordenar para que componente 1 sea "anclado" y 2 sea "choque".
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

    def cumulative_log_std(self, horizon_months: int) -> float:
        """Desviacion estandar acumulada en log-INPC para `horizon_months` meses faltantes."""
        h = max(0, int(horizon_months))
        if h == 0:
            return 0.0
        omega = max(1e-7, (1.0 - self.alpha - self.beta) * self._base_monthly_var)
        sig2 = self._latest_sigma ** 2
        total_var = 0.0
        persistence = self.alpha + self.beta
        for _ in range(h):
            sig2 = omega + persistence * sig2
            total_var += sig2
        # Ajuste leve por autocorrelacion de residuales en horizontes largos y regimen de choque.
        autocorr_mult = 1.0 + 0.35 * (min(max(h - 1, 0), 6) / 6.0)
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
        """Peso adaptativo: mas alto al inicio del ano, menor conforme ya se conocen meses reales."""
        if observed_months_in_ref_year <= 2:
            return 0.35
        if observed_months_in_ref_year <= 6:
            return 0.25
        if observed_months_in_ref_year <= 9:
            return 0.18
        return 0.10
