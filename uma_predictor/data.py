"""Estructuras de datos, serie historica INPC 2001-2026 y cargadores CSV/JSON."""
from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ._builtin_history import BUILTIN_INPC_RECORDS

YearMonth = tuple[int, int]
BiweeklyKey = tuple[int, int, int]  # (year, month, fortnight: 1 | 2)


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
    non_core_value: float | None = None
    source: str = "inegi_bundled"

    @property
    def ym(self) -> YearMonth:
        return (self.year, self.month)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BiweeklyObservation:
    year: int
    month: int
    fortnight: int  # 1 o 2
    value: float
    source: str = "banxico_sie"

    @property
    def key(self) -> BiweeklyKey:
        return (self.year, self.month, self.fortnight)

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
    consensus_yoy_dec: float | None = None       # SR14139: cierre ano t
    consensus_yoy_next_year: float | None = None  # SR14146: cierre ano t+1

    @property
    def ym(self) -> YearMonth:
        return (self.year, self.month)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# INPC mensual oficial INEGI / Banxico SIE (base: 2a quincena de julio 2018 = 100),
# 2001-01 a 2026-11 (general, subyacente y no subyacente).
BUILTIN_INPC_MONTHLY: tuple[InpcObservation, ...] = tuple(
    InpcObservation(
        year=year,
        month=month,
        value=general,
        core_value=core,
        non_core_value=non_core,
        source="inegi_bundled",
    )
    for year, month, general, core, non_core in BUILTIN_INPC_RECORDS
)


@dataclass
class ForecastDataset:
    inpc: dict[YearMonth, InpcObservation] = field(default_factory=dict)
    macro: dict[YearMonth, MacroObservation] = field(default_factory=dict)
    biweekly: dict[BiweeklyKey, BiweeklyObservation] = field(default_factory=dict)

    def copy(self) -> ForecastDataset:
        return ForecastDataset(
            inpc=dict(self.inpc),
            macro=dict(self.macro),
            biweekly=dict(self.biweekly),
        )

    def merge_observations(self, obs: Iterable[InpcObservation]) -> None:
        for item in obs:
            if item.value is None or item.value <= 0 or math.isnan(item.value):
                continue
            existing = self.inpc.get(item.ym)
            if existing is not None:
                # Preserva subyacente/no subyacente existentes si la nueva observacion no los incluye.
                core = item.core_value if item.core_value is not None else existing.core_value
                non_core = item.non_core_value if item.non_core_value is not None else existing.non_core_value
                self.inpc[item.ym] = InpcObservation(
                    year=item.year,
                    month=item.month,
                    value=item.value,
                    core_value=core,
                    non_core_value=non_core,
                    source=item.source,
                )
            else:
                self.inpc[item.ym] = item

    def merge_macro(self, obs: Iterable[MacroObservation]) -> None:
        for item in obs:
            existing = self.macro.get(item.ym)
            if existing is not None:
                self.macro[item.ym] = MacroObservation(
                    year=item.year,
                    month=item.month,
                    fx_usd_mxn=item.fx_usd_mxn if item.fx_usd_mxn is not None else existing.fx_usd_mxn,
                    policy_rate=item.policy_rate if item.policy_rate is not None else existing.policy_rate,
                    consensus_yoy_dec=item.consensus_yoy_dec if item.consensus_yoy_dec is not None else existing.consensus_yoy_dec,
                    consensus_yoy_next_year=(
                        item.consensus_yoy_next_year
                        if item.consensus_yoy_next_year is not None
                        else existing.consensus_yoy_next_year
                    ),
                )
            else:
                self.macro[item.ym] = item

    def merge_biweekly(self, obs: Iterable[BiweeklyObservation]) -> None:
        for item in obs:
            if item.value is None or item.value <= 0 or math.isnan(item.value):
                continue
            if item.fortnight not in (1, 2):
                continue
            self.biweekly[item.key] = item

    def truncate(self, max_ym: YearMonth) -> ForecastDataset:
        """Devuelve una copia sin observaciones posteriores a `max_ym` (anti fuga temporal)."""
        return ForecastDataset(
            inpc={ym: o for ym, o in self.inpc.items() if ym <= max_ym},
            macro={ym: m for ym, m in self.macro.items() if ym <= max_ym},
            biweekly={k: b for k, b in self.biweekly.items() if (k[0], k[1]) <= max_ym},
        )

    def sorted_yms(self) -> list[YearMonth]:
        return sorted(self.inpc.keys())

    def latest_ym(self) -> YearMonth | None:
        return max(self.inpc.keys()) if self.inpc else None

    def latest_biweekly_key(self) -> BiweeklyKey | None:
        return max(self.biweekly.keys()) if self.biweekly else None

    def get_inpc(self, year: int, month: int) -> float | None:
        item = self.inpc.get((year, month))
        return item.value if item is not None else None

    def get_core(self, year: int, month: int) -> float | None:
        item = self.inpc.get((year, month))
        return item.core_value if item is not None else None

    def get_non_core(self, year: int, month: int) -> float | None:
        item = self.inpc.get((year, month))
        return item.non_core_value if item is not None else None

    def has_core_split(self, min_months: int = 36) -> bool:
        count = sum(
            1 for o in self.inpc.values()
            if o.core_value is not None and o.core_value > 0 and o.non_core_value is not None and o.non_core_value > 0
        )
        return count >= min_months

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

    def component_log_returns(self, component: str) -> list[tuple[YearMonth, float]]:
        """Log-retornos mensuales para 'core' (subyacente) o 'non_core' (no subyacente)."""
        getter = (lambda o: o.core_value) if component == "core" else (lambda o: o.non_core_value)
        result: list[tuple[YearMonth, float]] = []
        for ym in self.sorted_yms():
            curr = self.inpc.get(ym)
            prev = self.inpc.get(prev_ym(ym))
            if curr is None or prev is None:
                continue
            cv = getter(curr)
            pv = getter(prev)
            if cv is not None and pv is not None and cv > 0 and pv > 0:
                result.append((ym, math.log(cv / pv)))
        return result

    def yoy_series(self) -> list[tuple[YearMonth, float]]:
        """Serie ordenada de inflacion interanual (en decimal, ej. 0.0369)."""
        result: list[tuple[YearMonth, float]] = []
        for ym in self.sorted_yms():
            curr = self.inpc.get(ym)
            prev = self.inpc.get((ym[0] - 1, ym[1]))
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

    def latest_biweekly_for_month(self, year: int, month: int) -> BiweeklyObservation | None:
        q2 = self.biweekly.get((year, month, 2))
        if q2 is not None:
            return q2
        return self.biweekly.get((year, month, 1))

    def latest_survey_consensus(self, target_year: int) -> tuple[float, str, str] | None:
        """Obtiene la mediana mas reciente de la Encuesta Banxico para `target_year`.

        Retorna (yoy_pct, source_id, survey_ym) o None si no hay encuesta compatible.
        Recuerda que la UMA `target_year` se calcula con el INPC de diciembre de `target_year - 1`.
        """
        ref_year = target_year - 1
        for ym in sorted(self.macro.keys(), reverse=True):
            m = self.macro[ym]
            if ym[0] == ref_year and m.consensus_yoy_dec is not None:
                return (float(m.consensus_yoy_dec), "banxico_survey_SR14139", ym_to_str(ym))
            if ym[0] == ref_year - 1 and m.consensus_yoy_next_year is not None:
                return (float(m.consensus_yoy_next_year), "banxico_survey_SR14146", ym_to_str(ym))
        return None


def default_dataset() -> ForecastDataset:
    """Construye el dataset base con el historico oficial bundled 2001-01 a 2026-11."""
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
            non_core_raw = norm.get("non_core_value") or norm.get("no_subyacente")
            out.append(
                InpcObservation(
                    year=y,
                    month=m,
                    value=val,
                    core_value=float(core_raw) if core_raw not in (None, "") else None,
                    non_core_value=float(non_core_raw) if non_core_raw not in (None, "") else None,
                    source=source,
                )
            )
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
            non_core = item.get("non_core_value")
            out.append(
                InpcObservation(
                    year=y,
                    month=m,
                    value=val,
                    core_value=float(core) if core is not None else None,
                    non_core_value=float(non_core) if non_core is not None else None,
                    source=str(item.get("source") or source),
                )
            )
    return out
