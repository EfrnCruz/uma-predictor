# `uma-predictor`

[![CI](https://github.com/EfrnCruz/uma-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/EfrnCruz/uma-predictor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib)-176e60.svg)](pyproject.toml)

Biblioteca Python sin dependencias externas obligatorias para proyectar la **Unidad de Medida y Actualización (UMA)** en México mediante *nowcasting* del Índice Nacional de Precios al Consumidor (INPC), un ensamble econométrico explicable y la aplicación determinística del **Artículo 4 de la Ley para Determinar el Valor de la UMA**.

* **Cero dependencias obligatorias:** núcleo implementado únicamente con la biblioteca estándar de Python (`>= 3.11`).
* **Precisión normativa:** aritmética decimal (`ROUND_HALF_UP`) validada al centavo frente al histórico oficial 2016–2026 del INEGI.
* **Offline por defecto:** incluye la serie mensual oficial del INPC (`2016-01` a `2026-11`) y admite conectores opcionales a Banxico SIE, INEGI BIE o archivos CSV/JSON.
* **Integración modular:** API Python, interfaz de línea de comandos (`uma-predict`) y adaptador opcional para FastAPI.

---

## Metodología

La serie anual de la UMA inició en 2016 (11 observaciones oficiales hasta 2026), un tamaño insuficiente para ajustar modelos estadísticos o de aprendizaje automático directamente sobre ella.

Conforme al **Artículo 4 de la Ley para Determinar el Valor de la UMA**, el cálculo oficial es determinístico:

$$\text{UMA}_{\text{diaria},\, t} = \operatorname{round}_2\!\left(\text{UMA}_{\text{diaria},\, t-1} \times \left(1 + \operatorname{round}_4\!\left(\frac{\text{INPC}_{\text{dic } t-1}}{\text{INPC}_{\text{dic } t-2}} - 1\right)\right)\right)$$

$$\text{UMA}_{\text{mensual}} = \operatorname{round}_2\!\left(\text{UMA}_{\text{diaria}} \times 30.4\right) \qquad \text{UMA}_{\text{anual}} = \operatorname{round}_2\!\left(\text{UMA}_{\text{mensual}} \times 12\right)$$

En consecuencia, el motor desacopla el problema en dos etapas:

1. **Pronóstico del INPC faltante:** estima únicamente los log-retornos mensuales pendientes hasta diciembre del año inmediato anterior (*nowcasting* intra-anual o proyección multi-ejercicio).
2. **Capa legal determinística:** convierte el INPC estimado de diciembre en valores diario, mensual y anual de la UMA conforme a las reglas de redondeo de la ley.

---

## Arquitectura y modelos

```mermaid
flowchart LR
    A["Fuentes INPC\n(Integrada / CSV / JSON /\nBanxico SIE / INEGI BIE)"] --> B["ForecastDataset\n(corte temporal estricto)"]
    B --> C1["SeasonalARForecaster\n(AR(3) estacional)"]
    B --> C2["RidgeMacroForecaster\n(Ridge + contribuciones)"]
    B --> C3["Forecasters externos\n(protocolo plug-in)"]
    B --> D["RegimeVolatilityModel\n(GMM/EM + GARCH(1,1))"]
    E["Expectativa anual\n(opcional)"] --> F["ConsensusAnchorModel\n(peso adaptativo)"]
    C1 --> G["Ensamble ponderado\nINPC diciembre"]
    C2 --> G
    C3 --> G
    F --> G
    D --> H["Bandas P10 / P50 / P90"]
    G --> I["Capa legal Art. 4\n(Decimal ROUND_HALF_UP)"]
    H --> I
    I --> J["Escenarios UMA\n+ impacto IMSS / Art. 93 LISR"]
```

| Componente | Descripción técnica |
| :--- | :--- |
| `SeasonalARForecaster` | Modelo AR(3) sobre log-retornos mensuales desestacionalizados con suavizado bayesiano por mes calendario y acotamiento de estabilidad. |
| `RidgeMacroForecaster` | Regresión Ridge con estandarización interna, selección temporal de `λ` y desglose aditivo de contribuciones por variable (rezagos, media móvil trimestral, inercia anual, armónicos estacionales y covariables macro opcionales). |
| `RegimeVolatilityModel` | Mezcla gaussiana (GMM) de 2 componentes estimada vía EM (`anclado` / `choque`) junto con recursión GARCH(1,1) para calcular los percentiles P10 (*conservador*), P50 (*base*) y P90 (*estresado*). |
| `ConsensusAnchorModel` | Incorpora opcionalmente una expectativa externa de inflación anual (p. ej. mediana de encuestas de especialistas) con un peso adaptativo que decrece conforme avanza el año observado. |
| `simulate_payroll_impact` | Calcula la variación absoluta y porcentual en el tope diario/mensual SBC IMSS (25 UMAs) y en exenciones de la LISR (Art. 93: aguinaldo, prima vacacional, PTU, horas extra, prima dominical, previsión social 1/7 UMAs anuales e indemnización). |

---

## Instalación

Requiere **Python 3.11+**.

```bash
# Paquete base (cero dependencias externas)
pip install git+https://github.com/EfrnCruz/uma-predictor.git

# Con adaptador opcional para FastAPI
pip install "uma-predictor[fastapi] @ git+https://github.com/EfrnCruz/uma-predictor.git"

# Instalación editable para desarrollo
git clone https://github.com/EfrnCruz/uma-predictor.git
cd uma-predictor
pip install -e ".[dev]"
```

---

## Uso en Python

### Predicción puntual (offline)

```python
from uma_predictor import predict_uma

pred = predict_uma(2027, include_impact=True)
for key in ("conservador", "base", "estresado"):
    sc = pred.scenarios[key]
    print(f"{sc.label}: INPC +{sc.yoy_pct:.2f}% -> ${sc.uma_daily:.2f}/día (${sc.uma_annual:,.2f}/año)")
```

### Proyección multi-año y ancla de consenso

```python
from uma_predictor import UMAPredictor

predictor = UMAPredictor()
horizon = predictor.predict_horizon(2027, years=3, consensus_yoy_pct=3.80, include_impact=True)
for p in horizon:
    print(
        p.target_year,
        p.mode,
        p.scenarios["conservador"].uma_daily,
        p.scenarios["base"].uma_daily,
        p.scenarios["estresado"].uma_daily,
    )
```

### Proveedores en vivo con caché TTL y respaldo offline

`CompositeProvider` fusiona múltiples fuentes en orden de prioridad. En caso de ausencia de tokens, fallo de red o respuesta HTTP de error, mantiene respaldo automático sobre la serie local y expone el diagnóstico mediante `source_status()`.

```python
from uma_predictor import (
    BanxicoSieProvider,
    CompositeProvider,
    InegiBieProvider,
    StaticProvider,
    UMAPredictor,
)

provider = CompositeProvider([
    BanxicoSieProvider(cache_path="cache/banxico_sp1.json"),  # lee BANXICO_TOKEN
    InegiBieProvider(cache_path="cache/inegi_910392.json"),   # lee INEGI_TOKEN
    StaticProvider(),                                         # serie oficial integrada
])
predictor = UMAPredictor(provider=provider)

# Actualización forzada omitiendo el TTL de caché
summary = predictor.refresh_data(force_refresh=True)
status = predictor.source_status()
```

Para series almacenadas en archivos locales (CSV o JSON con columnas `periodo,value` o `year,month,value`), está disponible `FileProvider("inpc.csv")`.

### Extensión con modelos externos

Cualquier objeto que implemente el protocolo `MonthlyInflationForecaster` (`fit(dataset)` y `forecast(target_months, dataset) -> ForecasterResult`) puede integrarse al ensamble:

```python
from uma_predictor import ForecasterResult, UMAPredictor

class ExternalModel:
    name = "external_model"

    def fit(self, dataset) -> None:
        ...

    def forecast(self, target_months, dataset) -> ForecasterResult:
        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns={ym: 0.0033 for ym in target_months},
            residual_std=0.0025,
        )

predictor = UMAPredictor()
predictor.register_forecaster(ExternalModel(), weight=0.30)
```

---

## Adaptador FastAPI

El submodulo `uma_predictor.adapters.fastapi` importa `fastapi` y `pydantic` de forma diferida para mantener el núcleo libre de dependencias:

```python
from fastapi import FastAPI
from uma_predictor.adapters.fastapi import create_uma_router

app = FastAPI()
app.include_router(create_uma_router(prefix="/api/uma-predictor"))
```

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/history` | Histórico oficial de la UMA (2016–2026) y último mes de INPC disponible. |
| `GET` | `/predict/{year}` | Predicción puntual o multi-año (`horizon`, `consensus_yoy_pct`, `as_of`, `include_impact`). |
| `POST` | `/predict` | Predicción *stateless* con observaciones `extra_inpc` opcionales en el cuerpo JSON. |
| `GET` | `/backtest` | Evaluación *walk-forward* (`cutoff_months`, por defecto `1,6,10,11`). |
| `GET` | `/sources` | Estado de los proveedores de INPC (sin exponer tokens). |
| `POST` | `/sources/refresh` | Sincronización forzada de las fuentes configuradas (`force_refresh=True`). |

Ejemplos completos disponibles en [`examples/quickstart.py`](examples/quickstart.py) y [`examples/fastapi_app.py`](examples/fastapi_app.py).

---

## Interfaz de línea de comandos (CLI)

```bash
# Pronóstico 2027-2028 con impacto en nómina
uma-predict predict --year 2027 --horizon 2 --impact

# Salida estructurada en JSON con ancla de consenso
uma-predict predict --year 2027 --consensus 3.8 --json

# Backtest walk-forward
uma-predict backtest --cutoffs 1,6,10,11

# Histórico oficial UMA (2016–2026)
uma-predict history

# Comparativa de impacto entre dos valores de UMA
uma-predict impact --prev 117.31 --next 122.17
```

También ejecutable mediante `python -m uma_predictor <subcomando>`.

---

## Validación histórica (*Walk-Forward*, 2019–2026)

La evaluación trunca estrictamente el conjunto de datos en `(Y-1, m)` antes de entrenar el ensamble y estimar GMM/GARCH para cada ejercicio objetivo `Y` y mes de corte `m`, evitando fuga de información futura.

| Mes de corte (`Y-1`) | N | MAE (MXN) | RMSE (MXN) | Error máx. | Sesgo | Cobertura P10–P90 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Enero (mes 1) | 8 | \$1.288 | \$1.557 | \$2.80 | -\$0.045 | 75.0% |
| Junio (mes 6) | 8 | \$0.606 | \$0.715 | \$1.15 | -\$0.069 | 87.5% |
| Octubre (mes 10) | 8 | \$0.338 | \$0.383 | \$0.74 | +\$0.015 | 87.5% |
| Noviembre (mes 11) | 8 | \$0.135 | \$0.181 | \$0.35 | +\$0.080 | 100.0% |
| **Global** | **32** | **\$0.592** | **\$0.883** | **\$2.80** | **-\$0.005** | **87.5%** |

El conjunto de evaluación incluye el episodio inflacionario 2021–2022. En corte noviembre, el error medio absoluto es de **\$0.135 MXN** y la cobertura empírica supera el intervalo nominal del 80%.

---

## Histórico oficial de referencia (INEGI 2016–2026)

| Año | Diaria | Mensual | Anual | Variación INPC |
| :---: | :---: | :---: | :---: | :---: |
| 2026 | \$117.31 | \$3,566.22 | \$42,794.64 | +3.69% |
| 2025 | \$113.14 | \$3,439.46 | \$41,273.52 | +4.21% |
| 2024 | \$108.57 | \$3,300.53 | \$39,606.36 | +4.66% |
| 2023 | \$103.74 | \$3,153.70 | \$37,844.40 | +7.82% |
| 2022 | \$96.22 | \$2,925.09 | \$35,101.08 | +7.36% |
| 2021 | \$89.62 | \$2,724.45 | \$32,693.40 | +3.15% |
| 2020 | \$86.88 | \$2,641.15 | \$31,693.80 | +2.83% |
| 2019 | \$84.49 | \$2,568.50 | \$30,822.00 | +4.83% |
| 2018 | \$80.60 | \$2,450.24 | \$29,402.88 | +6.77% |
| 2017 | \$75.49 | \$2,294.90 | \$27,538.80 | +3.36% |
| 2016 | \$73.04 | \$2,220.42 | \$26,645.04 | Base |

La serie mensual integrada del INPC (`2016-01` a `2026-11`, base segunda quincena de julio de 2018 = 100) se almacena en [`uma_predictor/data.py`](uma_predictor/data.py).

---

## Seguridad y privacidad

* Operación **100% local y sin red** salvo cuando se habilita explícitamente `BanxicoSieProvider` o `InegiBieProvider`.
* Sin telemetría ni persistencia automática de credenciales.
* Las variables `BANXICO_TOKEN` e `INEGI_TOKEN` no se incluyen en logs ni en las respuestas de `status()`.

## Aviso legal

Las salidas generadas por `uma-predictor` corresponden a estimaciones estadísticas para fines de análisis y planeación presupuestal. El único valor legalmente vigente de la UMA es el publicado oficialmente por el **INEGI** en el **Diario Oficial de la Federación (DOF)** en enero de cada año (aplicable a partir del 1 de febrero).

## Licencia

Distribuido bajo la licencia [MIT](LICENSE).
