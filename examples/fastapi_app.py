"""Microservicio minimo FastAPI usando uma-predictor.

Ejecutar con:
    pip install "uma-predictor[fastapi]" uvicorn
    uvicorn examples.fastapi_app:app --reload
"""
from fastapi import FastAPI

from uma_predictor.adapters.fastapi import create_uma_router

app = FastAPI(title="UMA Predictor API", version="0.1.0")
app.include_router(create_uma_router(prefix="/api/uma-predictor"))
