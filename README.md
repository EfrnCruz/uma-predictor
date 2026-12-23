# `uma-predictor`

[![CI](https://github.com/EfrnCruz/uma-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/EfrnCruz/uma-predictor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib)-176e60.svg)](pyproject.toml)

Biblioteca Python sin dependencias externas obligatorias para proyectar la **Unidad de Medida y Actualización (UMA)** en México mediante *nowcasting* del Índice Nacional de Precios al Consumidor (INPC), descomposición subyacente/no subyacente, covariables macroeconómicas opcionales, calibración *Conformal* y aplicación determinística del **Artículo 4 de la Ley para Determinar el Valor de la UMA**.

* **Cero dependencias obligatorias:** núcleo implementado únicamente con la biblioteca estándar de Python (`>= 3.11`).
* **Precisión normativa:** aritmética decimal (`ROUND_HALF_UP`) validada al centavo frente al histórico oficial 2016–2026 del INEGI.
* **Histórico integrado ampliado (2001–2026):** 311 meses oficiales de INPC general (`SP1`), subyacente (`SP74625`) y no subyacente (`SP74630`), sin requerir red ni credenciales.
* **Conectores oficiales multi-serie:**
  * **Banxico SIE API v1:** `SP1`, `SP74625`, `SP74630`, `SP8664` (quincenal), `SF61745` (tasa objetivo), `SF43718` (tipo de cambio FIX), `SR14139` y `SR14146` (Encuesta de Especialistas).
  * **INEGI BIE-BISE v2.0:** `910392` (general), `910393` (subyacente), `910396` (no subyacente) y `910420` (quincenal).
* **Integración modular:** API Python, interfaz de línea de comandos (`uma-predict`) y adaptador opcional para FastAPI.

---

## Metodología

La serie anual de la UMA inició en 2016 (11 observaciones oficiales hasta 2026), un tamaño insuficiente para ajustar modelos estadísticos o de aprendizaje automático directamente sobre ella.

Conforme al **Artículo 4 de la Ley para Determinar el Valor de la UMA**, el cálculo oficial es determinístico:

$$
\text{UMA}_{\text{diaria},\, t} = \mathrm{round}_2\left(\text{UMA}_{\text{diaria},\, t-1} \times \left(1 + \mathrm{round}_4\left(\frac{\text{INPC}_{\text{dic } t-1}}{\text{INPC}_{\text{dic } t-2}} - 1\right)\right)\right)
$$

$$
\text{UMA}_{\text{mensual}} = \mathrm{round}_2\left(\text{UMA}_{\text{diaria}} \times 30.4\right) \qquad \text{UMA}_{\text{anual}} = \mathrm{round}_2\left(\text{UMA}_{\text{mensual}} \times 12\right)
$$

El motor desacopla el cálculo en dos etapas:

1. **Pronóstico del INPC faltante:** estima únicamente los log-retornos mensuales pendientes hasta diciembre del año inmediato anterior (*nowcasting* intra-anual con ajuste automático por primera quincena, o proyección multi-ejercicio).
2. **Capa legal determinística:** convierte el INPC estimado de diciembre en valores diario, mensual y anual de la UMA conforme a las reglas de redondeo de la ley.

---

## Arquitectura y modelos (`v0.2.1`)

```mermaid
flowchart LR
    A["Fuentes oficiales\n(Integrada 2001-2026 / CSV / JSON /\nBanxico SIE v1 / INEGI BIE-BISE v2.0)"] --> B["ForecastDataset\n(INPC + Macro + Quincenal)"]
    B --> C1["CoreNonCoreForecaster\n(Subyacente + No Subyacente)"]
    B --> C2["SeasonalARForecaster\n(AR(3) estacional)"]
    B --> C3["RidgeMacroForecaster\n(Ridge desestacionalizado +\nFIX / Tasa / Core)"]
    B --> C4["Forecasters externos\n(protocolo plug-in)"]
    B --> Q["BiweeklyNowcastAdjuster\n(1a quincena SP8664 / 910420)"]
    B --> D["RegimeVolatilityModel\n(GMM/EM + GARCH(1,1) +\nConformal P10/P90)"]
    E["Encuesta Banxico\n(SR14139 / SR14146)"] --> F["ConsensusAnchorModel\n(peso calibrado por mes)"]
    C1 --> G["Ensamble ponderado\npor horizonte"]
    C2 --> G
    C3 --> G
    C4 --> G
    Q --> G
    F --> G
    D --> H["Bandas asimétricas\nP10 / P50 / P90"]
    G --> I["Capa legal Art. 4\n(Decimal ROUND_HALF_UP)"]
    H --> I
    I --> J["Escenarios UMA\n+ impacto IMSS / Art. 93 LISR"]
```

| Componente | Descripción técnica |
| :--- | :--- |
| `CoreNonCoreForecaster` | Pronostica por separado el componente subyacente (AR(3) persistente) y el no subyacente (AR(1) estacional con reversión rápida) y los recombina con ponderador efectivo estimado sobre los últimos 60 meses. |
| `SeasonalARForecaster` | Modelo AR(3) sobre log-retornos mensuales del INPC general desestacionalizados con ponderación exponencial por recencia y amortiguamiento multi-año hacia equilibrio (`3.5%`). |
| `RidgeMacroForecaster` | Regresión Ridge sobre log-retornos **desestacionalizados** con perfil exacto de 12 meses, selección temporal de `λ ∈ {5, 15, 45, 120}`, contribuciones aditivas explicables, decaimiento exponencial de choques cambiarios FIX (`0.45^(k-1)`) y reversión suave de la tasa objetivo hacia `7.0%`. |
| `BiweeklyNowcastAdjuster` | Cuando el primer mes pendiente cuenta con la 1.ª quincena publicada (`SP8664` en Banxico o `910420` en INEGI), estima la 2.ª quincena con el cociente estacional histórico del mismo mes y reduce la varianza de ese mes. |
| `RegimeVolatilityModel` | Mezcla gaussiana (GMM) de 2 componentes estimada vía EM (`anclado` / `choque`), recursión GARCH(1,1) y cuantiles asimétricos calibrados con *Conformal Prediction* sobre residuales estandarizados. |
| `ConsensusAnchorModel` | Incorpora automáticamente la mediana de la Encuesta de Especialistas de Banxico (`SR14139` / `SR14146`) o un valor manual externo, con pesos calibrados por avance del año (`0.65` ene–feb, `0.50` mar–jun, `0.20` jul–sep, `0.04` oct–nov). |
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

## APIs oficiales y obtención de tokens

El motor funciona de forma autónoma sin red con el histórico integrado `2001-01` a `2026-11`. Para sincronización en vivo (nuevos cierres mensuales, dato quincenal oportuno, tasa objetivo, tipo de cambio FIX y encuesta de expectativas), ambas instituciones ofrecen **tokens gratuitos** mediante registro por correo electrónico.

### 1. Banco de México — SIE API v1

* **Solicitud de token gratuito (64 caracteres):** https://www.banxico.org.mx/SieAPIRest/service/v1/token
* **Documentación oficial:** https://www.banxico.org.mx/SieAPIRest/service/v1/
* **Especificación Swagger:** https://www.banxico.org.mx/SieAPIRest/swagger/index.html
* **Catálogo interactivo de series:** https://www.banxico.org.mx/SieAPIRest/service/v1/doc/catalogoSeries
* **Límites de consulta oficiales:** https://www.banxico.org.mx/SieAPIRest/service/v1/doc/limiteConsultas
  * **Consulta oportuna:** hasta 80 peticiones por minuto y 40,000 por día calendario (hora CDMX).
  * **Consulta histórica / por rango:** hasta 200 peticiones cada 5 minutos y 10,000 por día calendario.
  * Máximo **20 series por petición** (se envía en cabecera HTTP `Bmx-Token`, requiere **TLS 1.3**).
* **Variable de entorno:** `BANXICO_TOKEN`

| Serie SIE | Periodicidad | Descripción |
| :--- | :--- | :--- |
| `SP1` | Mensual | INPC índice general |
| `SP74625` | Mensual | INPC subyacente |
| `SP74630` | Mensual | INPC no subyacente |
| `SP8664` | Quincenal | INPC índice general quincenal |
| `SF61745` | Diaria (cierre mensual) | Tasa objetivo de Banxico |
| `SF43718` | Diaria (promedio mensual) | Tipo de cambio FIX (MXN/USD) |
| `SR14139` | Mensual | Encuesta de Especialistas: mediana de inflación general al cierre del año en curso (`t`) |
| `SR14146` | Mensual | Encuesta de Especialistas: mediana de inflación general al cierre del siguiente año (`t+1`) |

### 2. INEGI — API del Banco de Indicadores (`BIE-BISE` v2.0)

* **Solicitud de token gratuito:** https://www.inegi.org.mx/app/desarrolladores/generatoken/Usuarios/token_Verify.aspx
* **Documentación y constructor de consultas:** https://www.inegi.org.mx/servicios/api-indicadores/
* **Sintaxis oficial v2.0 utilizada (`BIE-BISE`, cobertura nacional `0`):**
  ```text
  https://www.inegi.org.mx/app/api/indicadores/desarrolladores/jsonxml/INDICATOR/910392,910393,910396,910420/es/0/false/BIE-BISE/2.0/<TOKEN>?type=json
  ```
* **Variable de entorno:** `INEGI_TOKEN`

| Indicador BIE-BISE | Periodicidad | Descripción (Canasta 2024, base 2.ª qna. jul. 2018 = 100) |
| :--- | :--- | :--- |
| `910392` | Mensual | INPC índice general |
| `910393` | Mensual | INPC subyacente total |
| `910396` | Mensual | INPC no subyacente total |
| `910420` | Quincenal | INPC índice general quincenal |

> El identificador legado `628194` ya no aparece en la versión actualizada del constructor `BIE-BISE` (2024); `InegiBieProvider` utiliza los identificadores vigentes `910392`/`910393`/`910396`/`910420`.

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

```python
from uma_predictor import (
    BanxicoSieProvider,
    CompositeProvider,
    InegiBieProvider,
    StaticProvider,
    UMAPredictor,
)

provider = CompositeProvider([
    BanxicoSieProvider(cache_path="cache/banxico_bundle.json"),  # lee BANXICO_TOKEN
    InegiBieProvider(cache_path="cache/inegi_bundle.json"),      # lee INEGI_TOKEN
    StaticProvider(),                                            # serie oficial integrada 2001-2026
])
predictor = UMAPredictor(provider=provider)

summary = predictor.refresh_data(force_refresh=True)
status = predictor.source_status()
```

Para series almacenadas en archivos locales (CSV o JSON con columnas `periodo,value` o `year,month,value`, más `core_value` y `non_core_value` opcionales), está disponible `FileProvider("inpc.csv")`.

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

El submódulo `uma_predictor.adapters.fastapi` importa `fastapi` y `pydantic` de forma diferida para mantener el núcleo libre de dependencias:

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
| `GET` | `/sources` | Estado de proveedores, series macro/quincenal y encuesta Banxico vigente (sin exponer tokens). |
| `POST` | `/sources/refresh` | Sincronización forzada de las fuentes configuradas (`force_refresh=True`). |

Ejemplos completos disponibles en [`examples/quickstart.py`](examples/quickstart.py) y [`examples/fastapi_app.py`](examples/fastapi_app.py).

---

## Interfaz de línea de comandos (CLI)

```bash
# Pronóstico 2027-2029 con impacto en nómina
uma-predict predict --year 2027 --horizon 3 --impact

# Salida estructurada en JSON con ancla de consenso
uma-predict predict --year 2027 --consensus 3.8 --json

# Backtest walk-forward
uma-predict backtest --cutoffs 1,6,10,11

# Histórico oficial UMA (2016–2026)
uma-predict history

# Comparativa de impacto entre dos valores de UMA
uma-predict impact --prev 117.31 --next 122.12
```

También ejecutable mediante `python -m uma_predictor <subcomando>`.

---

## Validación histórica (*Walk-Forward*, 2019–2026)

La evaluación trunca estrictamente `inpc`, `macro` y `biweekly` en `(Y-1, m)` antes de entrenar el ensamble y estimar GMM/GARCH y cuantiles *Conformal* para cada ejercicio objetivo `Y` y mes de corte `m`, evitando fuga de información futura.

### Comparativa frente a la Encuesta de Especialistas de Banxico (`SR14139`)

| Mes de corte (`Y-1`) | Encuesta Banxico (`SR14139`) | `v0.2.1` Offline (2001–2026) | `v0.2.1` Live (Banxico completo) | Cobertura P10–P90 (Live) |
| :--- | :---: | :---: | :---: | :---: |
| Enero (mes 1) | \$1.151 | \$1.205 | **\$1.146** | 75.0% |
| Junio (mes 6) | \$0.480 | \$0.554 | \$0.485 | **100.0%** |
| Octubre (mes 10) | \$0.344 | \$0.319 | **\$0.315** | 87.5% |
| Noviembre (mes 11) | \$0.225 | **\$0.144** | **\$0.144** | 87.5% |
| **Global (32 cortes)** | — | **\$0.555** | **\$0.523** | **87.5%** |

* **Nota sobre cortes tempranos (enero):** los dos mayores errores absolutos de todo el periodo corresponden a choques exógenos no observables en enero (`2021-01` post-pandemia y `2022-01` choque de materias primas/energía); en los 6 ejercicios restantes el MAE de enero es inferior a \$0.50 MXN.
* **Corte 1.ª quincena de diciembre (`SP8664` Q1, publicada ~23 dic):** al incorporar el dato quincenal real, el MAE histórico 2019–2026 desciende a **\$0.085 MXN** (error máximo **\$0.17 MXN**).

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

La serie mensual integrada del INPC (`2001-01` a `2026-11`, base segunda quincena de julio de 2018 = 100) se almacena en [`uma_predictor/_builtin_history.py`](uma_predictor/_builtin_history.py).

---

## Seguridad y privacidad

* Operación **100% local y sin red** salvo cuando se habilita explícitamente `BanxicoSieProvider` o `InegiBieProvider`.
* Sin telemetría ni persistencia automática de credenciales.
* Las variables `BANXICO_TOKEN` e `INEGI_TOKEN` no se incluyen en logs ni en las respuestas de `status()`.

## Aviso legal

Las salidas generadas por `uma-predictor` corresponden a estimaciones estadísticas para fines de análisis y planeación presupuestal. El único valor legalmente vigente de la UMA es el publicado oficialmente por el **INEGI** en el **Diario Oficial de la Federación (DOF)** en enero de cada año (aplicable a partir del 1 de febrero).

## Licencia

Distribuido bajo la licencia [MIT](LICENSE).
