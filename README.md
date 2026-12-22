# `uma-predictor`

[![CI](https://github.com/EfrnCruz/uma-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/EfrnCruz/uma-predictor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib)-176e60.svg)](pyproject.toml)

Motor Python **100% portable, modular y sin dependencias externas obligatorias** para proyectar la **Unidad de Medida y Actualización (UMA)** en México mediante *nowcasting* del INPC, ensamble econométrico explicable y aplicación exacta del **Artículo 4 de la Ley para Determinar el Valor de la UMA**.

Diseñado para integrarse fácilmente en sistemas de nómina, ERP, tableros financieros, APIs FastAPI o scripts de planeación presupuestal.

---

## ¿Por qué no predecir la UMA directamente?

La UMA se creó en 2016: solo existen **11 datos anuales oficiales** (2016–2026). Entrenar modelos de Machine Learning sobre 11 puntos provoca sobreajuste severo e ignora la regla legal.

De acuerdo con el **Art. 4 de la Ley para Determinar el Valor de la UMA**, su cálculo es **100% determinístico**:

$$\text{UMA}_{\text{diaria},\, t} = \operatorname{round}_2\!\left(\text{UMA}_{\text{diaria},\, t-1} \times \left(1 + \operatorname{round}_4\!\left(\frac{\text{INPC}_{\text{dic } t-1}}{\text{INPC}_{\text{dic } t-2}} - 1\right)\right)\right)$$

$$\text{UMA}_{\text{mensual}} = \operatorname{round}_2\!\left(\text{UMA}_{\text{diaria}} \times 30.4\right) \qquad \text{UMA}_{\text{anual}} = \operatorname{round}_2\!\left(\text{UMA}_{\text{mensual}} \times 12\right)$$

Por eso, `uma-predictor` **no adivina la UMA**: predice únicamente los meses faltantes del **INPC** hasta diciembre del año previo (*nowcasting*) y aplica la fórmula legal exacta con `Decimal` (`ROUND_HALF_UP`).

---

## Arquitectura

```mermaid
flowchart LR
    A["Fuentes INPC\n(Bundled / CSV / JSON /\nBanxico SIE / INEGI BIE)"] --> B["Dataset Mensual\n(truncate anti-fuga)"]
    B --> C1["SeasonalARForecaster\n(AR(3) estacional)"]
    B --> C2["RidgeMacroForecaster\n(Ridge + contribuciones)"]
    B --> C3["Plugin externo\n(statsmodels / XGBoost / TabPFN)"]
    B --> D["RegimeVolatilityModel\n(GMM/EM + GARCH(1,1))"]
    E["Expectativa anual\n(opcional, ej. Banxico)"] --> F["ConsensusAnchorModel\n(peso adaptativo)"]
    C1 --> G["Ensamble ponderado\nINPC diciembre"]
    C2 --> G
    C3 --> G
    F --> G
    D --> H["Incertidumbre P10/P50/P90"]
    G --> I["Capa legal Art. 4\n(Decimal ROUND_HALF_UP)"]
    H --> I
    I --> J["Escenarios UMA\n+ Impacto Nomina IMSS / LISR"]
```

### Componentes incluidos (100% `stdlib`)
* **`SeasonalARForecaster`**: AR(3) sobre log-retornos mensuales desestacionalizados con suavizado bayesiano de la estacionalidad mexicana y garantía estricta de estabilidad.
* **`RidgeMacroForecaster`**: Regresión Ridge con estandarización interna, selección temporal de `λ` y contribuciones aditivas explicables por variable (rezagos, media móvil 3m, inercia anual, armónicos estacionales y macro opcional).
* **`RegimeVolatilityModel`**: Modelo de Mezcla Gaussiana (GMM) de 2 componentes vía EM (`anclado` / `choque`) combinado con recursión **GARCH(1,1)** para calibrar los escenarios **Conservador (P10)**, **Base (P50)** y **Estresado (P90)**.
* **`ConsensusAnchorModel`**: Ancla opcional con la mediana de expectativas de cierre anual (p. ej. Encuesta Banxico), con peso adaptativo que disminuye conforme se conocen más meses reales del año.
* **`simulate_payroll_impact`**: Cuantifica automáticamente el cambio en MXN y % sobre el **tope SBC IMSS (25 UMAs)** y exenciones del **Art. 93 LISR** (aguinaldo, prima vacacional, PTU, horas extra, prima dominical, previsión social 1/7 UMAs anuales e indemnización).

---

## Instalación

```bash
# Directo desde GitHub (cero dependencias externas)
pip install git+https://github.com/EfrnCruz/uma-predictor.git

# Con adaptador opcional para FastAPI
pip install "uma-predictor[fastapi] @ git+https://github.com/EfrnCruz/uma-predictor.git"

# Desarrollo local editable
git clone https://github.com/EfrnCruz/uma-predictor.git
cd uma-predictor
pip install -e ".[dev]"
```

Requiere **Python 3.11+**.

---

## Uso rápido en Python

### 1. Nowcast inmediato (100% offline)

```python
from uma_predictor import predict_uma

pred = predict_uma(2027, include_impact=True)
for key in ("conservador", "base", "estresado"):
    sc = pred.scenarios[key]
    print(f"{sc.label}: INPC +{sc.yoy_pct:.2f}% -> ${sc.uma_daily:.2f}/día (${sc.uma_annual:,.2f}/año)")
```

### 2. Con ancla de consenso y proyección multi-año

```python
from uma_predictor import UMAPredictor

predictor = UMAPredictor()
horizon = predictor.predict_horizon(2027, years=3, consensus_yoy_pct=3.80, include_impact=True)
for p in horizon:
    print(p.target_year, p.mode, p.scenarios["conservador"].uma_daily, p.scenarios["base"].uma_daily, p.scenarios["estresado"].uma_daily)
```

### 3. Datos en vivo desde Banxico SIE o INEGI BIE (con caché TTL y fallback offline)

```python
from uma_predictor import (
    BanxicoSieProvider,
    CompositeProvider,
    InegiBieProvider,
    StaticProvider,
    UMAPredictor,
)

provider = CompositeProvider([
    BanxicoSieProvider(cache_path="cache/banxico_inpc.json"),  # lee env BANXICO_TOKEN
    InegiBieProvider(cache_path="cache/inegi_inpc.json"),      # lee env INEGI_TOKEN
    StaticProvider(),                                          # fallback offline garantizado
])
predictor = UMAPredictor(provider=provider)
```

> También puedes cargar datos propios desde archivos CSV o JSON con `FileProvider("mi_inpc.csv")` (columnas `periodo,value` o `year,month,value`).

### 4. Conectar tu propio modelo plug-in (`statsmodels`, `xgboost`, `tabpfn`, etc.)

```python
from uma_predictor import ForecasterResult, UMAPredictor

class MiModeloExterno:
    name = "mi_modelo"

    def fit(self, dataset):
        ...

    def forecast(self, target_months, dataset):
        return ForecasterResult(
            model_name=self.name,
            monthly_log_returns={ym: 0.0033 for ym in target_months},
            residual_std=0.0025,
        )

predictor = UMAPredictor()
predictor.register_forecaster(MiModeloExterno(), weight=0.30)
```

### 5. Montar como API REST en FastAPI (2 líneas)

```python
from fastapi import FastAPI
from uma_predictor.adapters.fastapi import create_uma_router

app = FastAPI()
app.include_router(create_uma_router(prefix="/api/uma-predictor"))
```

Endpoints expuestos:
* `GET /api/uma-predictor/history` — Histórico oficial INEGI y último mes de INPC disponible.
* `GET /api/uma-predictor/predict/{year}?horizon=1&consensus_yoy_pct=3.8&as_of=YYYY-MM&include_impact=true`
* `POST /api/uma-predictor/predict` — Predicción *stateless* aceptando `extra_inpc` en el payload JSON.
* `GET /api/uma-predictor/backtest?cutoff_months=1,6,10,11`

Consulta los scripts completos en [`examples/quickstart.py`](examples/quickstart.py) y [`examples/fastapi_app.py`](examples/fastapi_app.py).

---

## Uso por línea de comandos (CLI)

```bash
# Pronóstico 2027-2028 con tabla de impacto en nómina
uma-predict predict --year 2027 --horizon 2 --impact

# Salida JSON para pipelines o scripts
uma-predict predict --year 2027 --consensus 3.8 --json

# Backtest walk-forward sin fuga temporal
uma-predict backtest --cutoffs 1,6,10,11

# Histórico oficial UMA (2016–2026)
uma-predict history

# Simular impacto entre dos valores de UMA
uma-predict impact --prev 117.31 --next 122.17
```

*(También disponible como `python -m uma_predictor ...`.)*

---

## Validación histórica (*Walk-Forward*, 2019–2026)

Para evitar cualquier fuga de información futura, en cada año objetivo `Y` y mes de corte `m` del año `Y-1` el dataset se trunca estrictamente en `(Y-1, m)` antes de entrenar los modelos y ajustar GMM/GARCH.

| Mes de corte (`Y-1`) | N | MAE (MXN) | RMSE (MXN) | Error máx. | Sesgo | Cobertura P10–P90 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Enero (mes 1) | 8 | \$1.288 | \$1.557 | \$2.80 | -\$0.045 | 75.0% |
| Junio (mes 6) | 8 | \$0.606 | \$0.715 | \$1.15 | -\$0.069 | 87.5% |
| Octubre (mes 10) | 8 | \$0.338 | \$0.383 | \$0.74 | +\$0.015 | 87.5% |
| Noviembre (mes 11) | 8 | \$0.135 | \$0.181 | \$0.35 | +\$0.080 | 100.0% |
| **Global** | **32** | **\$0.592** | **\$0.883** | **\$2.80** | **-\$0.005** | **87.5%** |

*Nota: incluso incluyendo los choques inflacionarios de 2021–2022, el error medio en corte noviembre es de apenas **13.5 centavos de UMA** con cobertura empírica superior al 80% nominal.*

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

La serie mensual bundled del INPC (`2016-01` a `2026-11`, base segunda quincena de julio 2018 = 100) se encuentra en [`uma_predictor/data.py`](uma_predictor/data.py).

---

## Privacidad y seguridad

* **100% offline por defecto:** sin telemetría ni tráfico de red a menos que configures explícitamente `BanxicoSieProvider` o `InegiBieProvider`.
* Los tokens (`BANXICO_TOKEN`, `INEGI_TOKEN`) se leen únicamente desde variables de entorno o parámetros explícitos y nunca se escriben en disco ni en logs.

## Aviso legal

Las proyecciones generadas por `uma-predictor` son estimaciones estadísticas con fines de planeación y presupuestación. El único valor legalmente vinculante de la UMA es el que publica oficialmente el **INEGI** en el **Diario Oficial de la Federación (DOF)** en enero de cada año (vigente a partir del 1 de febrero).

## Licencia

Distribuido bajo la licencia [MIT](LICENSE).
