"""Estructuras de datos, serie historica INPC INEGI y cargadores CSV/JSON."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

YearMonth = tuple[int, int]


def next_ym(ym: YearMonth, steps: int = 1) -> YearMonth:
    total = ym[0] * 12 + (ym[1] - 1) + steps
    return (total // 12, (total % 12) + 1)


def prev_ym(ym: YearMonth, steps: int = 1) -> YearMonth:
    return next_ym(ym, -steps)


def ym_to_str(ym: YearMonth) -> str:
    return f"{ym[0]:04d}-{ym[1]:02d}"


def parse_ym(value: str | YearMonth) -> YearMonth:
    if isinstance(value, tuple):
        y, m = int(value[0]), int(value[1])
    else:
        raw = value.strip()
        parts = raw.split("-")
        if len(parts) < 2:
            raise ValueError(f"Periodo invalido '{value}'. Usa formato YYYY-MM.")
        y, m = int(parts[0]), int(parts[1])
    if not (1990 <= y <= 2150 and 1 <= m <= 12):
        raise ValueError(f"Periodo fuera de rango: {y:04d}-{m:02d}")
    return (y, m)


@dataclass(frozen=True)
class InpcObservation:
    year: int
    month: int
    value: float
    core_value: float | None = None
    source: str = "inegi_bundled"

    @property
    def ym(self) -> YearMonth:
        return (self.year, self.month)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MacroObservation:
    year: int
    month: int
    fx_usd_mxn: float | None = None
    policy_rate: float | None = None
    consensus_yoy_dec: float | None = None

    @property
    def ym(self) -> YearMonth:
        return (self.year, self.month)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# INPC mensual oficial INEGI (base: 2a quincena de julio 2018 = 100), 2016-01 a 2026-11.
_BUILTIN_INPC_BY_YEAR: dict[int, tuple[float, ...]] = {
    2016: (89.386, 89.778, 89.910, 89.625, 89.226, 89.324, 89.557, 89.809, 90.358, 90.906, 91.617, 92.039),
    2017: (93.604, 94.145, 94.722, 94.839, 94.725, 94.964, 95.323, 95.794, 96.094, 96.698, 97.695, 98.273),
    2018: (98.795, 99.171, 99.492, 99.155, 98.994, 99.376, 99.909, 100.492, 100.917, 101.440, 102.303, 103.020),
    2019: (103.108, 103.079, 103.476, 103.531, 103.233, 103.299, 103.687, 103.670, 103.942, 104.503, 105.346, 105.934),
    2020: (106.447, 106.889, 106.838, 105.755, 106.162, 106.743, 107.444, 107.867, 108.114, 108.774, 108.856, 109.271),
    2021: (110.210, 110.907, 111.824, 112.190, 112.419, 113.018, 113.682, 113.899, 114.601, 115.561, 116.884, 117.308),
    2022: (118.002, 118.981, 120.159, 120.809, 121.022, 122.044, 122.948, 123.803, 124.571, 125.276, 125.997, 126.478),
    2023: (127.336, 128.046, 128.389, 128.363, 128.084, 128.214, 128.832, 129.545, 130.120, 130.609, 131.445, 132.373),
    2024: (133.555, 133.681, 134.065, 134.336, 134.087, 134.594, 136.003, 136.013, 136.080, 136.828, 137.424, 137.949),
    2025: (138.343, 138.726, 139.161, 139.620, 140.012, 140.405, 140.780, 140.867, 141.197, 141.708, 142.645, 143.042),
    2026: (143.588, 144.307, 145.544, 145.831, 145.527, 145.131, 145.169, 145.462, 146.075, 147.026, 148.176),
}

BUILTIN_INPC_MONTHLY: tuple[InpcObservation, ...] = tuple(
    InpcObservation(year=year, month=idx, value=val, source="inegi_bundled")
    for year in sorted(_BUILTIN_INPC_BY_YEAR)
    for idx, val in enumerate(_BUILTIN_INPC_BY_YEAR[year], start=1)
)


@dataclass
class ForecastDataset:
    inpc: dict[YearMonth, InpcObservation] = field(default_factory=dict)
    macro: dict[YearMonth, MacroObservation] = field(default_factory=dict)

    def copy(self) -> ForecastDataset:
        return ForecastDataset(inpc=dict(self.inpc), macro=dict(self.macro))

    def merge_observations(self, obs: Iterable[InpcObservation]) -> None:
        for item in obs:
            if item.value is None or item.value <= 0 or math.isnan(item.value):
                continue
            self.inpc[item.ym] = item

    def merge_macro(self, obs: Iterable[MacroObservation]) -> None:
        for item in obs:
            self.macro[item.ym] = item

    def truncate(self, max_ym: YearMonth) -> ForecastDataset:
        """Devuelve una copia sin observaciones posteriores a `max_ym` (anti fuga temporal)."""
        return ForecastDataset(
            inpc={ym: o for ym, o in self.inpc.items() if ym <= max_ym},
            macro={ym: m for ym, m in self.macro.items() if ym <= max_ym},
        )

    def sorted_yms(self) -> list[YearMonth]:
        return sorted(self.inpc.keys())

    def latest_ym(self) -> YearMonth | None:
        if not self.inpc:
            return None
        return max(self.inpc.keys())

    def get_inpc(self, year: int, month: int) -> float | None:
        item = self.inpc.get((year, month))
        return item.value if item is not None else None

    def monthly_log_returns(self) -> list[tuple[YearMonth, float]]:
        """Serie ordenada de log-retornos mensuales: ln(INPC_t / INPC_{t-1})."""
        result: list[tuple[YearMonth, float]] = []
        for ym in self.sorted_yms():
            p_ym = prev_ym(ym)
            curr = self.inpc.get(ym)
            prev = self.inpc.get(p_ym)
            if curr is not None and prev is not None and prev.value > 0 and curr.value > 0:
                result.append((ym, math.log(curr.value / prev.value)))
        return result

    def yoy_series(self) -> list[tuple[YearMonth, float]]:
        """Serie ordenada de inflacion interanual (en decimal, ej. 0.0369)."""
        result: list[tuple[YearMonth, float]] = []
        for ym in self.sorted_yms():
            yoy_ym = (ym[0] - 1, ym[1])
            curr = self.inpc.get(ym)
            prev = self.inpc.get(yoy_ym)
            if curr is not None and prev is not None and prev.value > 0:
                result.append((ym, (curr.value / prev.value) - 1.0))
        return result

    def observed_months_in_year(self, year: int) -> list[int]:
        return sorted(m for (y, m) in self.inpc if y == year)

    def has_macro_features(self) -> bool:
        return any(
            m.fx_usd_mxn is not None or m.policy_rate is not None
            for m in self.macro.values()
        )


def default_dataset() -> ForecastDataset:
    """Construye el dataset base con el historico oficial bundled 2016-01 a 2026-11."""
    ds = ForecastDataset()
    ds.merge_observations(BUILTIN_INPC_MONTHLY)
    return ds


def load_inpc_csv(path: str | Path, source: str = "csv") -> list[InpcObservation]:
    """Carga observaciones INPC desde CSV con columnas `year,month,value` o `periodo,value`."""
    p = Path(path)
    out: list[InpcObservation] = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            norm = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            if "periodo" in norm and norm["periodo"]:
                y, m = parse_ym(norm["periodo"])
            elif "date" in norm and norm["date"]:
                y, m = parse_ym(norm["date"])
            else:
                y = int(norm["year"])
                m = int(norm["month"])
            val_raw = norm.get("value") or norm.get("inpc") or norm.get("valor")
            if val_raw is None or val_raw == "":
                continue
            val = float(val_raw)
            core_raw = norm.get("core_value") or norm.get("subyacente")
            core_val = float(core_raw) if core_raw not in (None, "") else None
            out.append(InpcObservation(year=y, month=m, value=val, core_value=core_val, source=source))
    return out


def load_inpc_json(path: str | Path, source: str = "json") -> list[InpcObservation]:
    """Carga observaciones INPC desde JSON (lista de objetos o dict {'YYYY-MM': valor})."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    out: list[InpcObservation] = []
    if isinstance(payload, dict):
        items = payload.get("observations") or payload.get("data")
        if isinstance(items, list):
            payload = items
        else:
            for k, v in payload.items():
                y, m = parse_ym(k)
                out.append(InpcObservation(year=y, month=m, value=float(v), source=source))
            return out
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            if "periodo" in item:
                y, m = parse_ym(str(item["periodo"]))
            else:
                y = int(item["year"])
                m = int(item["month"])
            val = float(item.get("value", item.get("inpc")))
            core = item.get("core_value")
            out.append(
                InpcObservation(
                    year=y,
                    month=m,
                    value=val,
                    core_value=float(core) if core is not None else None,
                    source=str(item.get("source") or source),
                )
            )
    return out
