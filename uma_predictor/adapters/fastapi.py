"""Adaptador FastAPI opcional (importacion perezosa de fastapi y pydantic)."""

from typing import Any

from ..data import InpcObservation
from ..engine import UMAPredictor
from ..law import get_official_history


def create_uma_router(
    prefix: str = "/api/uma-predictor",
    predictor: UMAPredictor | None = None,
):
    """Devuelve un `APIRouter` listo para montar en cualquier app FastAPI."""
    try:
        from fastapi import APIRouter, HTTPException, Query
        from pydantic import BaseModel, ConfigDict, Field
    except ImportError as exc:
        raise ImportError(
            "Para usar el adaptador FastAPI instala el extra: pip install 'uma-predictor[fastapi]'"
        ) from exc

    engine = predictor or UMAPredictor()
    router = APIRouter(prefix=prefix, tags=["uma-predictor"])

    class ExtraInpcItem(BaseModel):
        model_config = ConfigDict(extra="forbid")
        year: int = Field(ge=2010, le=2100)
        month: int = Field(ge=1, le=12)
        value: float = Field(gt=0)
        core_value: float | None = Field(default=None, gt=0)

    class PredictRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        target_year: int = Field(ge=2017, le=2050)
        horizon: int = Field(default=1, ge=1, le=10)
        consensus_yoy_pct: float | None = Field(default=None, ge=-5.0, le=40.0)
        as_of: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
        include_impact: bool = Field(default=True)
        extra_inpc: list[ExtraInpcItem] = Field(default_factory=list)

    @router.get("/history")
    def uma_history() -> dict[str, Any]:
        return {
            "latest_inpc_ym": (
                f"{engine.dataset.latest_ym()[0]:04d}-{engine.dataset.latest_ym()[1]:02d}"
                if engine.dataset.latest_ym()
                else None
            ),
            "history": [u.to_dict() for u in get_official_history()],
        }

    @router.get("/predict/{year}")
    def uma_predict_get(
        year: int,
        horizon: int = Query(default=1, ge=1, le=10),
        consensus_yoy_pct: float | None = Query(default=None, ge=-5.0, le=40.0),
        as_of: str | None = Query(default=None),
        include_impact: bool = Query(default=True),
    ) -> dict[str, Any]:
        if year < 2017 or year > 2050:
            raise HTTPException(status_code=400, detail="Ejercicio fuera de rango valido (2017-2050).")
        try:
            preds = engine.predict_horizon(
                start_year=year,
                years=horizon,
                consensus_yoy_pct=consensus_yoy_pct,
                include_impact=include_impact,
                as_of=as_of,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "start_year": year,
            "horizon": len(preds),
            "predictions": [p.to_dict() for p in preds],
        }

    @router.post("/predict")
    def uma_predict_post(payload: PredictRequest) -> dict[str, Any]:
        extra = [
            InpcObservation(
                year=it.year,
                month=it.month,
                value=it.value,
                core_value=it.core_value,
                source="request",
            )
            for it in payload.extra_inpc
        ]
        try:
            preds = engine.predict_horizon(
                start_year=payload.target_year,
                years=payload.horizon,
                consensus_yoy_pct=payload.consensus_yoy_pct,
                include_impact=payload.include_impact,
                as_of=payload.as_of,
                extra_observations=extra or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "start_year": payload.target_year,
            "horizon": len(preds),
            "predictions": [p.to_dict() for p in preds],
        }

    @router.get("/backtest")
    def uma_backtest(
        cutoff_months: str = Query(default="1,6,10,11"),
    ) -> dict[str, Any]:
        try:
            cutoffs = [int(x.strip()) for x in cutoff_months.split(",") if x.strip()]
            if not cutoffs or any(m < 1 or m > 12 for m in cutoffs):
                raise ValueError("cutoff_months debe contener meses entre 1 y 12.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return engine.backtest(cutoff_months=cutoffs).to_dict()

    @router.get("/sources")
    def uma_sources() -> dict[str, Any]:
        return engine.source_status()

    @router.post("/sources/refresh")
    def uma_sources_refresh() -> dict[str, Any]:
        return engine.refresh_data(force_refresh=True)

    return router
