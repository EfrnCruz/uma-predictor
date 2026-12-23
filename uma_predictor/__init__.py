"""Motor portable de prediccion de UMA (Mexico) sin dependencias obligatorias."""
from __future__ import annotations

from typing import Sequence

from .backtest import BacktestCutoffMetrics, BacktestReport, BacktestRow, backtest_uma
from .data import (
    BUILTIN_INPC_MONTHLY,
    BiweeklyObservation,
    ForecastDataset,
    InpcObservation,
    MacroObservation,
    default_dataset,
    load_inpc_csv,
    load_inpc_json,
)
from .engine import (
    PayrollImpactItem,
    PayrollImpactSummary,
    UMAEngineConfig,
    UMAPrediction,
    UMAPredictor,
    UMAScenario,
    simulate_payroll_impact,
)
from .law import (
    OFFICIAL_UMA_HISTORY,
    UmaValue,
    compute_uma_from_inpc,
    compute_uma_from_yoy,
    compute_yoy_rate,
    effective_uma_year_for_date,
    get_official_history,
    get_official_uma,
)
from .models import (
    BiweeklyNowcastAdjuster,
    ConsensusAnchorModel,
    CoreNonCoreForecaster,
    ForecasterResult,
    MonthlyInflationForecaster,
    RegimeVolatilityModel,
    RegimeVolatilityState,
    RidgeMacroForecaster,
    SeasonalARForecaster,
)
from .providers import (
    BanxicoSieProvider,
    CompositeProvider,
    DataProvider,
    FileProvider,
    InegiBieProvider,
    ProviderBundle,
    StaticProvider,
)

__version__ = "0.2.1"


def predict_uma(
    target_year: int,
    *,
    as_of: str | tuple[int, int] | None = None,
    consensus_yoy_pct: float | None = None,
    include_impact: bool = False,
    provider: DataProvider | None = None,
    extra_observations: Sequence[InpcObservation] | None = None,
) -> UMAPrediction:
    """Funcion de conveniencia para predecir la UMA de un ejercicio en una sola llamada."""
    predictor = UMAPredictor(provider=provider)
    return predictor.predict_year(
        target_year=target_year,
        as_of=as_of,
        consensus_yoy_pct=consensus_yoy_pct,
        include_impact=include_impact,
        extra_observations=extra_observations,
    )


__all__ = [
    "__version__",
    "OFFICIAL_UMA_HISTORY",
    "UmaValue",
    "compute_yoy_rate",
    "compute_uma_from_yoy",
    "compute_uma_from_inpc",
    "effective_uma_year_for_date",
    "get_official_uma",
    "get_official_history",
    "BUILTIN_INPC_MONTHLY",
    "InpcObservation",
    "BiweeklyObservation",
    "MacroObservation",
    "ForecastDataset",
    "default_dataset",
    "load_inpc_csv",
    "load_inpc_json",
    "ProviderBundle",
    "DataProvider",
    "StaticProvider",
    "FileProvider",
    "BanxicoSieProvider",
    "InegiBieProvider",
    "CompositeProvider",
    "ForecasterResult",
    "MonthlyInflationForecaster",
    "SeasonalARForecaster",
    "CoreNonCoreForecaster",
    "RidgeMacroForecaster",
    "BiweeklyNowcastAdjuster",
    "RegimeVolatilityModel",
    "RegimeVolatilityState",
    "ConsensusAnchorModel",
    "UMAEngineConfig",
    "UMAScenario",
    "UMAPrediction",
    "PayrollImpactItem",
    "PayrollImpactSummary",
    "simulate_payroll_impact",
    "UMAPredictor",
    "BacktestRow",
    "BacktestCutoffMetrics",
    "BacktestReport",
    "backtest_uma",
    "predict_uma",
]
