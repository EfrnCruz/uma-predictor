# Changelog

Todos los cambios relevantes de `uma-predictor` se documentan en este archivo.

## [0.2.1] - 2026-12-23

### Mejorado
- **`RidgeMacroForecaster` desestacionalizado:** predice log-retornos sin estacionalidad fija con perfil exacto de 12 meses, mayor regularización (`λ ∈ {5, 15, 45, 120}`), decaimiento exponencial de choques cambiarios FIX (`0.45^(step-1)`) y reversión suave de tasa objetivo hacia `7.0%`. MAE individual en backtest en vivo reducido de `\$0.738` a `\$0.576` MXN.
- **Pesos calibrados por horizonte:** ajuste de `ConsensusAnchorModel.adaptive_weight` (`0.65` ene–feb, `0.50` mar–jun, `0.20` jul–sep, `0.04` oct–nov) y `_horizon_weight` para aprovechar la ventaja de la encuesta Banxico en cortes tempranos y la ventaja de `CoreNonCore + SeasonalAR` en oct–nov.
- **`InegiBieProvider` multi-indicador (`BIE-BISE` v2.0):** incorpora `910392` (INPC general), `910393` (subyacente), `910396` (no subyacente) y `910420` (INPC quincenal) con código nacional `0` según el constructor oficial del INEGI.
- **Documentación oficial de APIs y tokens en `README.md`:** enlaces directos verificados para generar tokens gratuitos en Banxico SIE e INEGI, sintaxis exacta, límites de cuota, tablas de series/indicadores y benchmarks actualizados.

## [0.2.0] - 2026-12-22

### Agregado
- Serie histórica oficial integrada ampliada a **311 meses (`2001-01` a `2026-11`)** con desglose **General (`SP1`)**, **Subyacente (`SP74625`)** y **No Subyacente (`SP74630`)** en `_builtin_history.py`.
- **`CoreNonCoreForecaster`**: pronostica por separado el componente subyacente (AR(3) persistente) y no subyacente (AR(1) estacional) y recombina con peso efectivo estimado dinámicamente.
- **`BiweeklyNowcastAdjuster`**: integra automáticamente la **1.ª quincena del INPC (`SP8664`)** cuando está publicada, reduciendo la varianza del mes en curso.
- **`BanxicoSieProvider` multi-serie (`ProviderBundle`)**: descarga en lote `SP1`, `SP74625`, `SP74630`, `SR14139` (mediana encuesta cierre año `t`), `SR14146` (cierre año `t+1`), `SF61745` (tasa objetivo), `SF43718` (tipo de cambio FIX) y `SP8664` (INPC quincenal).
- **`RidgeMacroForecaster` mejorado**: incorpora inflación subyacente anual rezagada, variación cambiaria FIX (`2m`/`6m`) y tasa objetivo Banxico cuando existen datos macro suficientes.
- **`ConformalCalibration`**: cuantiles asimétricos P10/P90 calibrados sobre residuales estandarizados históricos *walk-forward*.
- Pesos dinámicos por horizonte (`1–3m`, `4–12m`, `>12m`) y amortiguamiento exponencial multi-año hacia meta de equilibrio (`3.5%`).
- Auto-consenso desde la Encuesta de Especialistas de Banxico (`SR14139`/`SR14146`) con trazabilidad `consensus_source`.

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
