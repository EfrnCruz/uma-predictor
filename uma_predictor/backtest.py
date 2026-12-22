"""Validacion historica walk-forward sin fuga de futuro (centavos de UMA)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Sequence

from .law import OFFICIAL_UMA_HISTORY
from .linalg import mean

if TYPE_CHECKING:
    from .engine import UMAPredictor


@dataclass(frozen=True)
class BacktestRow:
    target_year: int
    cutoff_ym: str
    cutoff_month: int
    actual_daily: float
    pred_p10: float
    pred_p50: float
    pred_p90: float
    error_mxn: float  # pred_p50 - actual
    abs_error_mxn: float
    inside_p10_p90: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestCutoffMetrics:
    cutoff_month: int
    n: int
    mae_mxn: float
    rmse_mxn: float
    max_abs_error_mxn: float
    bias_mxn: float
    p10_p90_coverage_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestReport:
    years: list[int]
    cutoff_months: list[int]
    overall: dict[str, float | int]
    by_cutoff: list[BacktestCutoffMetrics]
    rows: list[BacktestRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "years": self.years,
            "cutoff_months": self.cutoff_months,
            "overall": self.overall,
            "by_cutoff": [m.to_dict() for m in self.by_cutoff],
            "rows": [r.to_dict() for r in self.rows],
        }


def _summarize_rows(rows: Sequence[BacktestRow]) -> tuple[float, float, float, float, float]:
    if not rows:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    errors = [r.error_mxn for r in rows]
    abs_errors = [r.abs_error_mxn for r in rows]
    mae = mean(abs_errors)
    rmse = math.sqrt(mean([e * e for e in errors]))
    max_err = max(abs_errors)
    bias = mean(errors)
    cov = (sum(1 for r in rows if r.inside_p10_p90) / len(rows)) * 100.0
    return (round(mae, 4), round(rmse, 4), round(max_err, 4), round(bias, 4), round(cov, 1))


def backtest_uma(
    predictor: UMAPredictor,
    years: Sequence[int] | None = None,
    cutoff_months: Sequence[int] = (1, 6, 10, 11),
) -> BacktestReport:
    """Evalua predicciones pasadas truncando estrictamente la serie en cada mes de corte."""
    eval_years = list(years) if years is not None else list(range(2019, max(OFFICIAL_UMA_HISTORY) + 1))
    cutoffs = sorted(set(int(m) for m in cutoff_months if 1 <= int(m) <= 12))
    rows: list[BacktestRow] = []

    for y in eval_years:
        official = OFFICIAL_UMA_HISTORY.get(y)
        if official is None or (y - 1) not in OFFICIAL_UMA_HISTORY:
            continue
        ref_year = y - 1
        for m in cutoffs:
            as_of = (ref_year, m)
            pred = predictor.predict_year(y, as_of=as_of)
            p10 = pred.scenarios["conservador"].uma_daily
            p50 = pred.scenarios["base"].uma_daily
            p90 = pred.scenarios["estresado"].uma_daily
            err = round(p50 - official.daily, 2)
            abs_err = round(abs(err), 2)
            inside = p10 <= official.daily <= p90
            rows.append(
                BacktestRow(
                    target_year=y,
                    cutoff_ym=f"{ref_year:04d}-{m:02d}",
                    cutoff_month=m,
                    actual_daily=official.daily,
                    pred_p10=p10,
                    pred_p50=p50,
                    pred_p90=p90,
                    error_mxn=err,
                    abs_error_mxn=abs_err,
                    inside_p10_p90=inside,
                )
            )

    by_cutoff: list[BacktestCutoffMetrics] = []
    for m in cutoffs:
        sub = [r for r in rows if r.cutoff_month == m]
        if not sub:
            continue
        mae, rmse, max_err, bias, cov = _summarize_rows(sub)
        by_cutoff.append(
            BacktestCutoffMetrics(
                cutoff_month=m,
                n=len(sub),
                mae_mxn=mae,
                rmse_mxn=rmse,
                max_abs_error_mxn=max_err,
                bias_mxn=bias,
                p10_p90_coverage_pct=cov,
            )
        )

    o_mae, o_rmse, o_max, o_bias, o_cov = _summarize_rows(rows)
    return BacktestReport(
        years=eval_years,
        cutoff_months=cutoffs,
        overall={
            "n": len(rows),
            "mae_mxn": o_mae,
            "rmse_mxn": o_rmse,
            "max_abs_error_mxn": o_max,
            "bias_mxn": o_bias,
            "p10_p90_coverage_pct": o_cov,
        },
        by_cutoff=by_cutoff,
        rows=rows,
    )
