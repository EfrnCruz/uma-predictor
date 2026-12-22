"""Reglas legales oficiales (Art. 4 Ley para Determinar el Valor de la UMA)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

CENT = Decimal("0.01")
RATE_Q = Decimal("0.0001")
MONTHLY_FACTOR = Decimal("30.4")
MONTHS_PER_YEAR = Decimal("12")


def _to_decimal(value: float | int | Decimal | str) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def r2(value: float | int | Decimal | str) -> Decimal:
    """Redondeo comercial a 2 decimales (ROUND_HALF_UP)."""
    return _to_decimal(value).quantize(CENT, rounding=ROUND_HALF_UP)


def r4(value: float | int | Decimal | str) -> Decimal:
    """Redondeo comercial a 4 decimales (tasa YoY INPC publicada por INEGI)."""
    return _to_decimal(value).quantize(RATE_Q, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class UmaValue:
    year: int
    daily: float
    monthly: float
    annual: float
    yoy_pct: float | None
    effective_from: str
    effective_until: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_yoy_rate(
    inpc_prev_dec: float | int | Decimal | str,
    inpc_curr_dec: float | int | Decimal | str,
) -> Decimal:
    """Calcula la variacion porcentual interanual redondeada a 4 decimales (ej. 0.0369 = 3.69%)."""
    prev_d = _to_decimal(inpc_prev_dec)
    curr_d = _to_decimal(inpc_curr_dec)
    if prev_d <= 0:
        raise ValueError("El INPC previo debe ser positivo.")
    return r4((curr_d / prev_d) - Decimal("1"))


def compute_uma_from_yoy(
    prev_daily: float | int | Decimal | str,
    yoy_rate: float | int | Decimal | str,
    year: int,
) -> UmaValue:
    """Aplica el Art. 4 de la Ley UMA usando la tasa YoY de diciembre del ano previo."""
    rate_4 = r4(yoy_rate)
    prev_d = _to_decimal(prev_daily)
    daily = r2(prev_d * (Decimal("1") + rate_4))
    monthly = r2(daily * MONTHLY_FACTOR)
    # Importante: la Ley multiplica el valor mensual YA redondeado por 12.
    annual = r2(monthly * MONTHS_PER_YEAR)
    return UmaValue(
        year=year,
        daily=float(daily),
        monthly=float(monthly),
        annual=float(annual),
        yoy_pct=float(r2(rate_4 * Decimal("100"))),
        effective_from=f"{year}-02-01",
        effective_until=f"{year + 1}-01-31",
    )


def compute_uma_from_inpc(
    prev_daily: float | int | Decimal | str,
    inpc_prev_dec: float | int | Decimal | str,
    inpc_curr_dec: float | int | Decimal | str,
    year: int,
) -> UmaValue:
    """Calcula la UMA del ejercicio `year` a partir de los INPC de diciembre de year-2 y year-1."""
    yoy_rate = compute_yoy_rate(inpc_prev_dec, inpc_curr_dec)
    return compute_uma_from_yoy(prev_daily, yoy_rate, year)


def effective_uma_year_for_date(d: date) -> int:
    """En enero aplica la UMA del ejercicio previo (vigente hasta el 31 de enero)."""
    if d.month == 1 and d.year > 2016:
        return d.year - 1
    return d.year


OFFICIAL_UMA_HISTORY: dict[int, UmaValue] = {
    2016: UmaValue(2016, 73.04, 2220.42, 26645.04, None, "2016-01-28", "2017-01-31"),
    2017: UmaValue(2017, 75.49, 2294.90, 27538.80, 3.36, "2017-02-01", "2018-01-31"),
    2018: UmaValue(2018, 80.60, 2450.24, 29402.88, 6.77, "2018-02-01", "2019-01-31"),
    2019: UmaValue(2019, 84.49, 2568.50, 30822.00, 4.83, "2019-02-01", "2020-01-31"),
    2020: UmaValue(2020, 86.88, 2641.15, 31693.80, 2.83, "2020-02-01", "2021-01-31"),
    2021: UmaValue(2021, 89.62, 2724.45, 32693.40, 3.15, "2021-02-01", "2022-01-31"),
    2022: UmaValue(2022, 96.22, 2925.09, 35101.08, 7.36, "2022-02-01", "2023-01-31"),
    2023: UmaValue(2023, 103.74, 3153.70, 37844.40, 7.82, "2023-02-01", "2024-01-31"),
    2024: UmaValue(2024, 108.57, 3300.53, 39606.36, 4.66, "2024-02-01", "2025-01-31"),
    2025: UmaValue(2025, 113.14, 3439.46, 41273.52, 4.21, "2025-02-01", "2026-01-31"),
    2026: UmaValue(2026, 117.31, 3566.22, 42794.64, 3.69, "2026-02-01", "2027-01-31"),
}


def get_official_uma(year: int) -> UmaValue | None:
    """Devuelve el registro oficial de la UMA para `year`, o None si aun no esta publicado."""
    return OFFICIAL_UMA_HISTORY.get(year)


def get_official_history() -> list[UmaValue]:
    """Devuelve el historico oficial ordenado ascendentemente por ejercicio."""
    return [OFFICIAL_UMA_HISTORY[y] for y in sorted(OFFICIAL_UMA_HISTORY)]
