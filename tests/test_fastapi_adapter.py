"""Pruebas portatiles del adaptador FastAPI (se omiten si no esta instalado el extra)."""
from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from uma_predictor.adapters.fastapi import create_uma_router


def test_fastapi_router_endpoints() -> None:
    app = fastapi.FastAPI()
    app.include_router(create_uma_router(prefix="/api/uma-predictor"))
    client = TestClient(app)

    r_hist = client.get("/api/uma-predictor/history")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["history"]) >= 11

    r_get = client.get("/api/uma-predictor/predict/2027?horizon=2&include_impact=true")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["horizon"] == 2
    assert body["predictions"][0]["payroll_impact"] is not None

    r_post = client.post(
        "/api/uma-predictor/predict",
        json={
            "target_year": 2027,
            "horizon": 1,
            "consensus_yoy_pct": 3.9,
            "include_impact": False,
            "extra_inpc": [{"year": 2026, "month": 12, "value": 148.95}],
        },
    )
    assert r_post.status_code == 200
    pred = r_post.json()["predictions"][0]
    assert pred["observed_months"] == 12
    assert pred["forecast_months"] == 0

    r_bt = client.get("/api/uma-predictor/backtest?cutoff_months=1,6,10,11")
    assert r_bt.status_code == 200
    assert r_bt.json()["overall"]["n"] == 32

    r_src = client.get("/api/uma-predictor/sources")
    assert r_src.status_code == 200
    assert r_src.json()["total_observations"] >= 311

    r_ref = client.post("/api/uma-predictor/sources/refresh")
    assert r_ref.status_code == 200
    assert "sources" in r_ref.json()
