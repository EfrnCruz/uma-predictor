"""Proveedores de datos INPC (offline, CSV/JSON, Banxico SIE, INEGI BIE) con cache TTL y trazabilidad."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence

from .data import (
    BUILTIN_INPC_MONTHLY,
    InpcObservation,
    load_inpc_csv,
    load_inpc_json,
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class DataProvider(Protocol):
    name: str

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        ...

    def status(self) -> dict[str, Any]:
        ...


class StaticProvider:
    """Proveedor deterministico en memoria (por defecto usa la serie oficial bundled)."""

    def __init__(self, observations: Sequence[InpcObservation] | None = None, name: str = "static") -> None:
        self.name = name
        self._observations = list(observations) if observations is not None else list(BUILTIN_INPC_MONTHLY)
        self._last_count = len(self._observations)

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        self._last_count = len(self._observations)
        return list(self._observations)

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": True,
            "live": False,
            "series_or_indicator": "INPC base 2q jul 2018 (integrada)",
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

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": self.path.is_file(),
            "live": False,
            "series_or_indicator": self.path.name,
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

    def _read_cache(self, allow_stale: bool = False) -> list[InpcObservation] | None:
        if not self.cache_path or not self.cache_path.is_file():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            ts = float(payload.get("fetched_at", 0.0))
            if not allow_stale and (time.time() - ts) > self.ttl_seconds:
                return None
            items = payload.get("observations") or []
            obs = [
                InpcObservation(
                    year=int(it["year"]),
                    month=int(it["month"]),
                    value=float(it["value"]),
                    core_value=float(it["core_value"]) if it.get("core_value") is not None else None,
                    source=str(it.get("source") or "cache"),
                )
                for it in items
            ]
            if ts > 0:
                self._last_sync = datetime.fromtimestamp(ts, tz=timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            self._last_count = len(obs)
            return obs
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_cache(self, obs: list[InpcObservation]) -> None:
        if not self.cache_path or not obs:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "fetched_at": time.time(),
                "observations": [o.to_dict() for o in obs],
            }
            self.cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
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


class BanxicoSieProvider(_CachedHttpProvider):
    """Conector a la API SIE de Banxico (serie SP1: INPC indice general mensual)."""

    name = "banxico_sie"
    DEFAULT_SERIES = "SP1"

    def __init__(
        self,
        token: str | None = None,
        series_id: str = DEFAULT_SERIES,
        start_date: str = "2016-01-01",
        end_date: str | None = None,
        cache_path: str | Path | None = None,
        ttl_seconds: int = 86400,
        timeout: float = 10.0,
    ) -> None:
        super().__init__(cache_path=cache_path, ttl_seconds=ttl_seconds, timeout=timeout)
        self._token = (token if token is not None else os.environ.get("BANXICO_TOKEN", "")).strip()
        self.series_id = series_id
        self.start_date = start_date
        self.end_date = end_date

    def _build_url(self) -> str:
        base = f"https://www.banxico.org.mx/SieAPIRest/service/v1/series/{self.series_id}/datos"
        if self.end_date:
            return f"{base}/{self.start_date}/{self.end_date}"
        return f"{base}/{self.start_date}/9999-12-31"

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": bool(self._token),
            "live": True,
            "series_or_indicator": self.series_id,
            "last_sync": self._last_sync,
            "last_count": self._last_count,
            "last_error": self._last_error,
        }

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        if not force_refresh:
            cached = self._read_cache(allow_stale=False)
            if cached is not None:
                self._last_error = None
                return cached
        if not self._token:
            self._last_error = None
            return self._read_cache(allow_stale=True) or []
        try:
            data = self._http_get_json(
                self._build_url(),
                headers={"Bmx-Token": self._token, "Accept": "application/json"},
            )
            obs = self.parse_response(data)
            self._write_cache(obs)
            self._last_sync = _utc_iso()
            self._last_count = len(obs)
            self._last_error = None
            return obs
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError) as exc:
            self._last_error = self._format_http_error(exc)
            return self._read_cache(allow_stale=True) or []

    def parse_response(self, payload: dict) -> list[InpcObservation]:
        series_list = ((payload.get("bmx") or {}).get("series")) or []
        out: list[InpcObservation] = []
        for s in series_list:
            for item in s.get("datos") or []:
                dato = str(item.get("dato") or "").strip().replace(",", "")
                if not dato or dato.upper() == "N/E":
                    continue
                fecha = str(item.get("fecha") or "").strip()
                parts = fecha.split("/")
                if len(parts) != 3:
                    continue
                month = int(parts[1])
                year = int(parts[2])
                val = float(dato)
                if val > 0:
                    out.append(InpcObservation(year=year, month=month, value=val, source=self.name))
        return out


class InegiBieProvider(_CachedHttpProvider):
    """Conector a la API de Indicadores de INEGI (BIE-BISE v2.0, indicador 910392)."""

    name = "inegi_bie"
    DEFAULT_INDICATOR = "910392"

    def __init__(
        self,
        token: str | None = None,
        indicator_id: str = DEFAULT_INDICATOR,
        cache_path: str | Path | None = None,
        ttl_seconds: int = 86400,
        timeout: float = 10.0,
    ) -> None:
        super().__init__(cache_path=cache_path, ttl_seconds=ttl_seconds, timeout=timeout)
        self._token = (token if token is not None else os.environ.get("INEGI_TOKEN", "")).strip()
        self.indicator_id = indicator_id

    def _build_url(self) -> str:
        return (
            "https://www.inegi.org.mx/app/api/indicadores/desarrolladores/jsonxml/INDICATOR/"
            f"{self.indicator_id}/es/00000/false/BIE-BISE/2.0/{self._token}?type=json"
        )

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "configured": bool(self._token),
            "live": True,
            "series_or_indicator": self.indicator_id,
            "last_sync": self._last_sync,
            "last_count": self._last_count,
            "last_error": self._last_error,
        }

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        if not force_refresh:
            cached = self._read_cache(allow_stale=False)
            if cached is not None:
                self._last_error = None
                return cached
        if not self._token:
            self._last_error = None
            return self._read_cache(allow_stale=True) or []
        try:
            data = self._http_get_json(self._build_url())
            obs = self.parse_response(data)
            self._write_cache(obs)
            self._last_sync = _utc_iso()
            self._last_count = len(obs)
            self._last_error = None
            return obs
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError) as exc:
            self._last_error = self._format_http_error(exc)
            return self._read_cache(allow_stale=True) or []

    def parse_response(self, payload: dict) -> list[InpcObservation]:
        series_list = payload.get("Series") or []
        out: list[InpcObservation] = []
        for s in series_list:
            for item in s.get("OBSERVATIONS") or []:
                val_raw = str(item.get("OBS_VALUE") or "").strip()
                if not val_raw or val_raw.lower() in ("null", "none", "n/e"):
                    continue
                tp = str(item.get("TIME_PERIOD") or "").strip()
                if "/" in tp:
                    parts = tp.split("/")
                    if len(parts) < 2:
                        continue
                    year, month = int(parts[0]), int(parts[1])
                elif "-" in tp:
                    parts = tp.split("-")
                    if len(parts) < 2:
                        continue
                    year, month = int(parts[0]), int(parts[1])
                else:
                    continue
                val = float(val_raw)
                if val > 0:
                    out.append(InpcObservation(year=year, month=month, value=val, source=self.name))
        return out


class CompositeProvider:
    """Combina proveedores en orden de prioridad con fallback garantizado sin excepciones."""

    def __init__(self, providers: Sequence[DataProvider], name: str = "composite") -> None:
        self.name = name
        self.providers = list(providers)

    def fetch(self, force_refresh: bool = False) -> list[InpcObservation]:
        merged: dict[tuple[int, int], InpcObservation] = {}
        # Recorre de menor a mayor prioridad para que los primeros sobrescriban a los ultimos.
        for provider in reversed(self.providers):
            try:
                obs = provider.fetch(force_refresh=force_refresh)
            except TypeError:
                try:
                    obs = provider.fetch()
                except Exception:
                    continue
            except Exception:
                continue
            for item in obs:
                if item.value > 0:
                    merged[item.ym] = item
        return [merged[k] for k in sorted(merged)]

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
