"""Proveedores multi-serie INPC/macro/quincenal con cache TTL y trazabilidad sin tokens."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

from .data import (
    BUILTIN_INPC_MONTHLY,
    BiweeklyObservation,
    InpcObservation,
    MacroObservation,
    load_inpc_csv,
    load_inpc_json,
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class ProviderBundle:
    inpc: list[InpcObservation] = field(default_factory=list)
    macro: list[MacroObservation] = field(default_factory=list)
    biweekly: list[BiweeklyObservation] = field(default_factory=list)


class DataProvider(Protocol):
    name: str

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        ...

    def status(self) -> dict[str, Any]:
        ...


class StaticProvider:
    """Proveedor deterministico en memoria (serie oficial integrada 2001-2026)."""

    def __init__(self, observations: Sequence[InpcObservation] | None = None, name: str = "static") -> None:
        self.name = name
        self._observations = list(observations) if observations is not None else list(BUILTIN_INPC_MONTHLY)
        self._last_count = len(self._observations)

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        self._last_count = len(self._observations)
        return list(self._observations)

    def fetch_bundle(self, force_refresh: bool = False) -> ProviderBundle:
        return ProviderBundle(inpc=self.fetch(force_refresh=force_refresh))

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": True,
            "live": False,
            "series_or_indicator": "INPC general/subyacente/no subyacente (2001-2026 integrada)",
            "series_loaded": ["SP1", "SP74625", "SP74630"],
            "last_sync": None,
            "last_count": self._last_count,
            "last_error": None,
        }


class FileProvider:
    """Carga observaciones INPC desde un archivo CSV o JSON local."""

    def __init__(self, path: str | Path, name: str = "file") -> None:
        self.name = name
        self.path = Path(path)
        self._last_sync: str | None = None
        self._last_count = 0
        self._last_error: str | None = None

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        if not self.path.is_file():
            self._last_error = "Archivo no encontrado."
            self._last_count = 0
            return []
        try:
            suffix = self.path.suffix.lower()
            obs = load_inpc_json(self.path, source=self.name) if suffix == ".json" else load_inpc_csv(self.path, source=self.name)
            self._last_sync = _utc_iso()
            self._last_count = len(obs)
            self._last_error = None
            return obs
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._last_error = f"Error al leer archivo: {exc}"
            return []

    def fetch_bundle(self, force_refresh: bool = False) -> ProviderBundle:
        return ProviderBundle(inpc=self.fetch(force_refresh=force_refresh))

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": self.path.is_file(),
            "live": False,
            "series_or_indicator": self.path.name,
            "series_loaded": [],
            "last_sync": self._last_sync,
            "last_count": self._last_count,
            "last_error": self._last_error,
        }


class _CachedHttpProvider:
    """Base con cache JSON local en disco, TTL y trazabilidad sin exponer tokens."""

    def __init__(self, cache_path: str | Path | None, ttl_seconds: int, timeout: float) -> None:
        self.cache_path = Path(cache_path) if cache_path else None
        self.ttl_seconds = max(0, int(ttl_seconds))
        self.timeout = float(timeout)
        self._last_sync: str | None = None
        self._last_count: int = 0
        self._last_error: str | None = None
        self._series_loaded: list[str] = []

    def _read_bundle_cache(self, allow_stale: bool = False) -> ProviderBundle | None:
        if not self.cache_path or not self.cache_path.is_file():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            ts = float(payload.get("fetched_at", 0.0))
            if not allow_stale and (time.time() - ts) > self.ttl_seconds:
                return None
            inpc = [
                InpcObservation(
                    year=int(it["year"]),
                    month=int(it["month"]),
                    value=float(it["value"]),
                    core_value=float(it["core_value"]) if it.get("core_value") is not None else None,
                    non_core_value=float(it["non_core_value"]) if it.get("non_core_value") is not None else None,
                    source=str(it.get("source") or "cache"),
                )
                for it in (payload.get("observations") or [])
            ]
            macro = [
                MacroObservation(
                    year=int(it["year"]),
                    month=int(it["month"]),
                    fx_usd_mxn=float(it["fx_usd_mxn"]) if it.get("fx_usd_mxn") is not None else None,
                    policy_rate=float(it["policy_rate"]) if it.get("policy_rate") is not None else None,
                    consensus_yoy_dec=float(it["consensus_yoy_dec"]) if it.get("consensus_yoy_dec") is not None else None,
                    consensus_yoy_next_year=(
                        float(it["consensus_yoy_next_year"]) if it.get("consensus_yoy_next_year") is not None else None
                    ),
                )
                for it in (payload.get("macro") or [])
            ]
            biweekly = [
                BiweeklyObservation(
                    year=int(it["year"]),
                    month=int(it["month"]),
                    fortnight=int(it["fortnight"]),
                    value=float(it["value"]),
                    source=str(it.get("source") or "cache"),
                )
                for it in (payload.get("biweekly") or [])
            ]
            if ts > 0:
                self._last_sync = datetime.fromtimestamp(ts, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            self._last_count = len(inpc)
            self._series_loaded = list(payload.get("series_loaded") or [])
            return ProviderBundle(inpc=inpc, macro=macro, biweekly=biweekly)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_bundle_cache(self, bundle: ProviderBundle, series_loaded: list[str]) -> None:
        if not self.cache_path or not bundle.inpc:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "fetched_at": time.time(),
                "series_loaded": series_loaded,
                "observations": [o.to_dict() for o in bundle.inpc],
                "macro": [m.to_dict() for m in bundle.macro],
                "biweekly": [b.to_dict() for b in bundle.biweekly],
            }
            self.cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _http_get_json(self, url: str, headers: dict[str, str] | None = None) -> dict:
        req = urllib.request.Request(url, headers=headers or {"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    @staticmethod
    def _format_http_error(exc: Exception) -> str:
        if isinstance(exc, urllib.error.HTTPError):
            if exc.code in (401, 403):
                return f"Token invalido o no autorizado (HTTP {exc.code})."
            return f"Error HTTP {exc.code} al consultar la API oficial."
        if isinstance(exc, TimeoutError):
            return "Tiempo de espera agotado al consultar la API."
        if isinstance(exc, urllib.error.URLError):
            return "No fue posible conectar con la API (sin red o host inaccesible)."
        return "Respuesta inesperada de la API oficial."


def _parse_bmx_date(raw: str) -> tuple[int, int, int] | None:
    parts = raw.strip().split("/")
    if len(parts) != 3:
        return None
    try:
        day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
        if 1990 <= year <= 2150 and 1 <= month <= 12 and 1 <= day <= 31:
            return (year, month, day)
    except ValueError:
        return None
    return None


class BanxicoSieProvider(_CachedHttpProvider):
    """Conector multi-serie a la API SIE de Banxico.

    Series descargadas por defecto:
    - Mensuales: SP1 (INPC general), SP74625 (Subyacente), SP74630 (No subyacente),
      SR14139 (Mediana encuesta cierre ano t), SR14146 (Mediana encuesta cierre ano t+1).
    - Macro/Quincenal: SF61745 (Tasa objetivo diaria -> cierre mensual),
      SF43718 (Tipo de cambio FIX diario -> promedio mensual), SP8664 (INPC quincenal).
    """

    name = "banxico_sie"
    DEFAULT_SERIES = "SP1"
    MONTHLY_BATCH = ("SP1", "SP74625", "SP74630", "SR14139", "SR14146")
    HIGH_FREQ_BATCH = ("SF61745", "SF43718", "SP8664")

    def __init__(
        self,
        token: str | None = None,
        series_id: str = DEFAULT_SERIES,
        start_date: str = "2001-01-01",
        macro_start_date: str = "2014-01-01",
        end_date: str | None = None,
        cache_path: str | Path | None = None,
        ttl_seconds: int = 86400,
        timeout: float = 15.0,
        include_extended: bool = True,
    ) -> None:
        super().__init__(cache_path=cache_path, ttl_seconds=ttl_seconds, timeout=timeout)
        self._token = (token if token is not None else os.environ.get("BANXICO_TOKEN", "")).strip()
        self.series_id = series_id
        self.start_date = start_date
        self.macro_start_date = macro_start_date
        self.end_date = end_date
        self.include_extended = include_extended

    def _build_url(self, series_ids: str | Sequence[str], start_date: str | None = None) -> str:
        s_str = series_ids if isinstance(series_ids, str) else ",".join(series_ids)
        sd = start_date or self.start_date
        end = self.end_date or "9999-12-31"
        return f"https://www.banxico.org.mx/SieAPIRest/service/v1/series/{s_str}/datos/{sd}/{end}"

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": bool(self._token),
            "live": True,
            "series_or_indicator": (
                "SP1,SP74625,SP74630,SP8664,SF61745,SF43718,SR14139,SR14146"
                if self.include_extended
                else self.series_id
            ),
            "series_loaded": list(self._series_loaded),
            "last_sync": self._last_sync,
            "last_count": self._last_count,
            "last_error": self._last_error,
        }

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        return self.fetch_bundle(force_refresh=force_refresh).inpc

    def fetch_bundle(self, force_refresh: bool = False) -> ProviderBundle:
        if not force_refresh:
            cached = self._read_bundle_cache(allow_stale=False)
            if cached is not None:
                self._last_error = None
                return cached
        if not self._token:
            self._last_error = None
            return self._read_bundle_cache(allow_stale=True) or ProviderBundle()

        headers = {"Bmx-Token": self._token, "Accept": "application/json"}
        try:
            monthly_ids = self.MONTHLY_BATCH if self.include_extended else (self.series_id,)
            monthly_payload = self._http_get_json(self._build_url(monthly_ids, self.start_date), headers=headers)
            bundle = self.parse_bundle(monthly_payload)
            loaded = sorted({s.get("idSerie", "") for s in ((monthly_payload.get("bmx") or {}).get("series") or []) if s.get("datos")})

            if self.include_extended:
                try:
                    hf_payload = self._http_get_json(
                        self._build_url(self.HIGH_FREQ_BATCH, self.macro_start_date),
                        headers=headers,
                    )
                    hf_bundle = self.parse_bundle(hf_payload)
                    bundle = _merge_bundles(bundle, hf_bundle)
                    loaded.extend(
                        s.get("idSerie", "")
                        for s in ((hf_payload.get("bmx") or {}).get("series") or [])
                        if s.get("datos")
                    )
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
                    # Conserva al menos el lote mensual principal.
                    pass

            loaded = sorted({x for x in loaded if x})
            self._series_loaded = loaded
            self._write_bundle_cache(bundle, loaded)
            self._last_sync = _utc_iso()
            self._last_count = len(bundle.inpc)
            self._last_error = None
            return bundle
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError) as exc:
            self._last_error = self._format_http_error(exc)
            return self._read_bundle_cache(allow_stale=True) or ProviderBundle()

    def parse_response(self, payload: dict) -> list[InpcObservation]:
        return self.parse_bundle(payload).inpc

    def parse_bundle(self, payload: dict) -> ProviderBundle:
        series_list = ((payload.get("bmx") or {}).get("series")) or []
        general: dict[tuple[int, int], float] = {}
        core: dict[tuple[int, int], float] = {}
        non_core: dict[tuple[int, int], float] = {}
        cons_t: dict[tuple[int, int], float] = {}
        cons_t1: dict[tuple[int, int], float] = {}
        rate_last: dict[tuple[int, int], tuple[int, float]] = {}
        fx_vals: dict[tuple[int, int], list[float]] = defaultdict(list)
        biweekly: list[BiweeklyObservation] = []

        for s in series_list:
            sid = str(s.get("idSerie") or "").strip().upper()
            for item in s.get("datos") or []:
                dato = str(item.get("dato") or "").strip().replace(",", "")
                if not dato or dato.upper() == "N/E":
                    continue
                d_parts = _parse_bmx_date(str(item.get("fecha") or ""))
                if d_parts is None:
                    continue
                year, month, day = d_parts
                try:
                    val = float(dato)
                except ValueError:
                    continue
                if sid == self.series_id.upper() or sid == "SP1":
                    if val > 0:
                        general[(year, month)] = val
                elif sid == "SP74625":
                    if val > 0:
                        core[(year, month)] = val
                elif sid == "SP74630":
                    if val > 0:
                        non_core[(year, month)] = val
                elif sid == "SR14139":
                    cons_t[(year, month)] = val
                elif sid == "SR14146":
                    cons_t1[(year, month)] = val
                elif sid == "SF61745":
                    prev = rate_last.get((year, month))
                    if prev is None or day >= prev[0]:
                        rate_last[(year, month)] = (day, val)
                elif sid == "SF43718":
                    if val > 0:
                        fx_vals[(year, month)].append(val)
                elif sid == "SP8664":
                    if val > 0:
                        fortnight = 1 if day <= 10 else 2
                        biweekly.append(
                            BiweeklyObservation(year=year, month=month, fortnight=fortnight, value=val, source=self.name)
                        )

        inpc_obs = [
            InpcObservation(
                year=y,
                month=m,
                value=general[(y, m)],
                core_value=core.get((y, m)),
                non_core_value=non_core.get((y, m)),
                source=self.name,
            )
            for (y, m) in sorted(general.keys())
        ]

        macro_yms = sorted(set(cons_t) | set(cons_t1) | set(rate_last) | set(fx_vals))
        macro_obs = [
            MacroObservation(
                year=y,
                month=m,
                fx_usd_mxn=(round(sum(fx_vals[(y, m)]) / len(fx_vals[(y, m)]), 4) if (y, m) in fx_vals else None),
                policy_rate=(rate_last[(y, m)][1] if (y, m) in rate_last else None),
                consensus_yoy_dec=cons_t.get((y, m)),
                consensus_yoy_next_year=cons_t1.get((y, m)),
            )
            for (y, m) in macro_yms
        ]

        return ProviderBundle(inpc=inpc_obs, macro=macro_obs, biweekly=biweekly)


class InegiBieProvider(_CachedHttpProvider):
    """Conector multi-indicador a la API del Banco de Indicadores de INEGI (BIE-BISE v2.0).

    Indicadores oficiales actualizados (Canasta 2024, base 2a quincena de julio 2018 = 100):
    - 910392: INPC indice general mensual
    - 910393: INPC subyacente total mensual
    - 910396: INPC no subyacente total mensual
    - 910420: INPC indice general quincenal
    """

    name = "inegi_bie"
    DEFAULT_INDICATOR = "910392"
    MONTHLY_INDICATORS = ("910392", "910393", "910396")
    BIWEEKLY_INDICATOR = "910420"

    def __init__(
        self,
        token: str | None = None,
        indicator_id: str = DEFAULT_INDICATOR,
        geo_code: str = "0",
        cache_path: str | Path | None = None,
        ttl_seconds: int = 86400,
        timeout: float = 15.0,
        include_extended: bool = True,
    ) -> None:
        super().__init__(cache_path=cache_path, ttl_seconds=ttl_seconds, timeout=timeout)
        self._token = (token if token is not None else os.environ.get("INEGI_TOKEN", "")).strip()
        self.indicator_id = indicator_id
        self.geo_code = str(geo_code or "0").strip()
        self.include_extended = include_extended

    def _build_url(self, indicator_ids: str | Sequence[str] | None = None) -> str:
        if indicator_ids is None:
            ids = (
                ",".join((*self.MONTHLY_INDICATORS, self.BIWEEKLY_INDICATOR))
                if self.include_extended
                else self.indicator_id
            )
        elif isinstance(indicator_ids, str):
            ids = indicator_ids
        else:
            ids = ",".join(indicator_ids)
        return (
            "https://www.inegi.org.mx/app/api/indicadores/desarrolladores/jsonxml/INDICATOR/"
            f"{ids}/es/{self.geo_code}/false/BIE-BISE/2.0/{self._token}?type=json"
        )

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": bool(self._token),
            "live": True,
            "series_or_indicator": (
                ",".join((*self.MONTHLY_INDICATORS, self.BIWEEKLY_INDICATOR))
                if self.include_extended
                else self.indicator_id
            ),
            "series_loaded": list(self._series_loaded),
            "last_sync": self._last_sync,
            "last_count": self._last_count,
            "last_error": self._last_error,
        }

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        return self.fetch_bundle(force_refresh=force_refresh).inpc

    def fetch_bundle(self, force_refresh: bool = False) -> ProviderBundle:
        if not force_refresh:
            cached = self._read_bundle_cache(allow_stale=False)
            if cached is not None:
                self._last_error = None
                return cached
        if not self._token:
            self._last_error = None
            return self._read_bundle_cache(allow_stale=True) or ProviderBundle()
        try:
            data = self._http_get_json(self._build_url())
            bundle = self.parse_bundle(data)
            loaded = sorted(
                {
                    str(s.get("INDICADOR") or "").strip()
                    for s in (data.get("Series") or [])
                    if s.get("OBSERVATIONS")
                }
            )
            self._series_loaded = [x for x in loaded if x]
            self._write_bundle_cache(bundle, self._series_loaded)
            self._last_sync = _utc_iso()
            self._last_count = len(bundle.inpc)
            self._last_error = None
            return bundle
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError) as exc:
            self._last_error = self._format_http_error(exc)
            return self._read_bundle_cache(allow_stale=True) or ProviderBundle()

    def parse_response(self, payload: dict) -> list[InpcObservation]:
        return self.parse_bundle(payload).inpc

    @staticmethod
    def _parse_time_period_ym(tp: str) -> tuple[int, int] | None:
        raw = tp.strip()
        sep = "/" if "/" in raw else ("-" if "-" in raw else None)
        if not sep:
            return None
        parts = raw.split(sep)
        if len(parts) < 2:
            return None
        try:
            year, month = int(parts[0]), int(parts[1])
            if 1990 <= year <= 2150 and 1 <= month <= 12:
                return (year, month)
        except ValueError:
            return None
        return None

    @staticmethod
    def _parse_biweekly_period(tp: str) -> tuple[int, int, int] | None:
        """Convierte 'YYYY/QQ' (QQ=01..24) o 'YYYY/MM/Q' (Q=1|2) a (year, month, fortnight)."""
        raw = tp.strip()
        sep = "/" if "/" in raw else ("-" if "-" in raw else None)
        if not sep:
            return None
        parts = raw.split(sep)
        try:
            if len(parts) >= 3:
                year, month, fn = int(parts[0]), int(parts[1]), int(parts[2])
                if 1990 <= year <= 2150 and 1 <= month <= 12 and fn in (1, 2):
                    return (year, month, fn)
            elif len(parts) == 2:
                year, qq = int(parts[0]), int(parts[1])
                if 1990 <= year <= 2150 and 1 <= qq <= 24:
                    month = (qq + 1) // 2
                    fn = 1 if qq % 2 == 1 else 2
                    return (year, month, fn)
        except ValueError:
            return None
        return None

    def parse_bundle(self, payload: dict) -> ProviderBundle:
        series_list = payload.get("Series") or []
        general: dict[tuple[int, int], float] = {}
        core: dict[tuple[int, int], float] = {}
        non_core: dict[tuple[int, int], float] = {}
        biweekly: list[BiweeklyObservation] = []

        for s in series_list:
            ind_id = str(s.get("INDICADOR") or self.indicator_id).strip()
            for item in s.get("OBSERVATIONS") or []:
                val_raw = str(item.get("OBS_VALUE") or "").strip()
                if not val_raw or val_raw.lower() in ("null", "none", "n/e"):
                    continue
                try:
                    val = float(val_raw)
                except ValueError:
                    continue
                if val <= 0:
                    continue
                tp = str(item.get("TIME_PERIOD") or "").strip()
                if ind_id == self.BIWEEKLY_INDICATOR:
                    parsed_b = self._parse_biweekly_period(tp)
                    if parsed_b is not None:
                        y, m, fn = parsed_b
                        biweekly.append(BiweeklyObservation(year=y, month=m, fortnight=fn, value=val, source=self.name))
                else:
                    ym = self._parse_time_period_ym(tp)
                    if ym is None:
                        continue
                    if ind_id == "910393":
                        core[ym] = val
                    elif ind_id == "910396":
                        non_core[ym] = val
                    else:
                        general[ym] = val

        inpc_obs = [
            InpcObservation(
                year=y,
                month=m,
                value=general[(y, m)],
                core_value=core.get((y, m)),
                non_core_value=non_core.get((y, m)),
                source=self.name,
            )
            for (y, m) in sorted(general.keys())
        ]
        return ProviderBundle(inpc=inpc_obs, biweekly=biweekly)


def _merge_bundles(base: ProviderBundle, override: ProviderBundle) -> ProviderBundle:
    inpc_map = {o.ym: o for o in base.inpc}
    for o in override.inpc:
        ex = inpc_map.get(o.ym)
        if ex is not None:
            inpc_map[o.ym] = InpcObservation(
                year=o.year,
                month=o.month,
                value=o.value,
                core_value=o.core_value if o.core_value is not None else ex.core_value,
                non_core_value=o.non_core_value if o.non_core_value is not None else ex.non_core_value,
                source=o.source,
            )
        else:
            inpc_map[o.ym] = o

    macro_map = {m.ym: m for m in base.macro}
    for m in override.macro:
        ex = macro_map.get(m.ym)
        if ex is not None:
            macro_map[m.ym] = MacroObservation(
                year=m.year,
                month=m.month,
                fx_usd_mxn=m.fx_usd_mxn if m.fx_usd_mxn is not None else ex.fx_usd_mxn,
                policy_rate=m.policy_rate if m.policy_rate is not None else ex.policy_rate,
                consensus_yoy_dec=m.consensus_yoy_dec if m.consensus_yoy_dec is not None else ex.consensus_yoy_dec,
                consensus_yoy_next_year=(
                    m.consensus_yoy_next_year if m.consensus_yoy_next_year is not None else ex.consensus_yoy_next_year
                ),
            )
        else:
            macro_map[m.ym] = m

    biw_map = {b.key: b for b in base.biweekly}
    for b in override.biweekly:
        biw_map[b.key] = b

    return ProviderBundle(
        inpc=[inpc_map[k] for k in sorted(inpc_map)],
        macro=[macro_map[k] for k in sorted(macro_map)],
        biweekly=[biw_map[k] for k in sorted(biw_map)],
    )


class CompositeProvider:
    """Combina proveedores en orden de prioridad con fallback garantizado sin excepciones."""

    def __init__(self, providers: Sequence[DataProvider], name: str = "composite") -> None:
        self.name = name
        self.providers = list(providers)

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        return self.fetch_bundle(force_refresh=force_refresh).inpc

    def fetch_bundle(self, force_refresh: bool = False) -> ProviderBundle:
        acc = ProviderBundle()
        for provider in reversed(self.providers):
            try:
                if hasattr(provider, "fetch_bundle"):
                    b = provider.fetch_bundle(force_refresh=force_refresh)
                else:
                    try:
                        obs = provider.fetch(force_refresh=force_refresh)
                    except TypeError:
                        obs = provider.fetch()
                    b = ProviderBundle(inpc=list(obs))
            except Exception:
                continue
            acc = _merge_bundles(acc, b)
        return acc

    def status(self) -> dict[str, Any]:
        children = []
        for p in self.providers:
            if hasattr(p, "status"):
                children.append(p.status())
            else:
                children.append(
                    {
                        "name": getattr(p, "name", type(p).__name__),
                        "configured": True,
                        "live": False,
                        "series_or_indicator": None,
                        "series_loaded": [],
                        "last_sync": None,
                        "last_count": 0,
                        "last_error": None,
                    }
                )
        return {
            "name": self.name,
            "configured": any(c.get("configured") for c in children),
            "live": any(c.get("live") and c.get("configured") for c in children),
            "providers": children,
        }
