# Changelog

Todos los cambios relevantes de `uma-predictor` se documentan en este archivo.

## [0.1.1] - 2026-12-22

### Agregado
- Trazabilidad de fuentes (`status()` sin exponer tokens) en `StaticProvider`, `FileProvider`, `BanxicoSieProvider`, `InegiBieProvider` y `CompositeProvider`.
- Soporte de `fetch(force_refresh=True)` para omitir caché TTL y reporte claro de errores HTTP/red/timeout.
- `UMAPredictor.source_status()` y `refresh_data(force_refresh=...)` con resumen estructurado.
- Endpoints opcionales `GET /sources` y `POST /sources/refresh` en el adaptador FastAPI.

## [0.1.0] - 2026-12-22

### Agregado
- Motor portable sin dependencias obligatorias (`dependencies = []`, Python 3.11+).
- Cálculo determinístico exacto del **Art. 4 de la Ley UMA** usando `Decimal` (`ROUND_HALF_UP`) e histórico oficial INEGI 2016–2026.
- Serie oficial bundled del INPC mensual INEGI (`2016-01` a `2026-11`, base 2.ª quincena de julio 2018 = 100).
- Proveedores de datos extensibles: `StaticProvider`, `FileProvider` (CSV/JSON), `BanxicoSieProvider` (`SP1`), `InegiBieProvider` (`910392`) con caché TTL y `CompositeProvider` con fallback offline.
- Ensamble econométrico en Python puro:
  - `SeasonalARForecaster` (AR(3) desestacionalizado con estabilidad estricta).
  - `RidgeMacroForecaster` (Ridge con selección temporal de `λ` y contribuciones aditivas explicables).
  - `RegimeVolatilityModel` (GMM de 2 componentes vía EM `anclado`/`choque` + recursión GARCH(1,1)).
  - `ConsensusAnchorModel` (ancla opcional de expectativas anuales con peso adaptativo).
- Simulador de impacto en nómina (`simulate_payroll_impact`: tope 25 UMAs IMSS y exenciones Art. 93 LISR).
- Validación histórica *walk-forward* sin fuga temporal (`backtest_uma`).
- CLI (`uma-predict` / `python -m uma_predictor`) con subcomandos `predict`, `backtest`, `history` e `impact`.
- Adaptador opcional FastAPI (`uma_predictor.adapters.fastapi.create_uma_router`).
