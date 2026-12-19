"""Historical weather bank built from NASA POWER CSVs (see scripts/fetch_weather.py).

Each rabi season is a fixed window starting 1 October of the sowing year. The env
picks a season and a sowing offset inside it, then replays real weather.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .et0 import ea_from_rh_mean, et0_pm

ROOT = Path(__file__).resolve().parents[2]


def cache_dir() -> Path:
    """Where processed, derived data is cached (gitignored). Override with TERRATWIN_CACHE_DIR."""
    return Path(os.environ.get("TERRATWIN_CACHE_DIR", ROOT / "data/processed"))
SEASON_START = (10, 1)  # 1 October
WINDOW_DAYS = 250  # 1 Oct .. ~7 Jun: covers late sowing + long season + forecast horizon


def load_power_csv(path: Path) -> dict[str, np.ndarray]:
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    out = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "date"}
    out["date"] = np.array(
        [dt.date(int(r["date"][:4]), int(r["date"][4:6]), int(r["date"][6:])) for r in rows]
    )
    return out


@dataclass
class WeatherBank:
    """All seasons as arrays ``(n_seasons, WINDOW_DAYS)``."""

    rain: np.ndarray
    et0: np.ndarray
    site: np.ndarray  # (n_seasons,) site index
    year: np.ndarray  # (n_seasons,) sowing year
    site_names: list[str]

    @property
    def n(self) -> int:
        return len(self.year)

    def subset(self, years: tuple[int, int] | None = None, sites: list[str] | None = None) -> "WeatherBank":
        m = np.ones(self.n, bool)
        if years is not None:
            m &= (self.year >= years[0]) & (self.year <= years[1])
        if sites is not None:
            idx = [self.site_names.index(s) for s in sites]
            m &= np.isin(self.site, idx)
        if not m.any():
            raise ValueError(f"no seasons for years={years} sites={sites}")
        return WeatherBank(self.rain[m], self.et0[m], self.site[m], self.year[m], self.site_names)

    @classmethod
    def load(cls, data_dir: Path | None = None, sites_yaml: Path | None = None,
             cache: bool = True) -> "WeatherBank":
        """Build from the raw CSVs, or reuse ``data/processed/weather_bank.npz`` when the raw
        CSVs and the sites config are unchanged (the cache key is a hash of their bytes)."""
        data_dir = Path(data_dir or ROOT / "data/raw")
        sites_yaml = Path(sites_yaml or ROOT / "configs/site/sites.yaml")
        if not cache:
            return cls._build(data_dir, sites_yaml)
        names = list(yaml.safe_load(sites_yaml.read_text())["sites"])
        h = hashlib.sha256(sites_yaml.read_bytes())
        for name in names:
            path = data_dir / f"power_{name}.csv"
            if path.exists():
                h.update(path.read_bytes())
        key = h.hexdigest()[:16]
        path = cache_dir() / f"weather_bank_{key}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=False)
            return cls(z["rain"], z["et0"], z["site"], z["year"], [str(s) for s in z["site_names"]])
        bank = cls._build(data_dir, sites_yaml)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, rain=bank.rain, et0=bank.et0, site=bank.site, year=bank.year,
                 site_names=np.array(bank.site_names))
        return bank

    @classmethod
    def _build(cls, data_dir: Path, sites_yaml: Path) -> "WeatherBank":
        cfg = yaml.safe_load(sites_yaml.read_text())
        names, rains, et0s, site_idx, years = [], [], [], [], []
        for si, (name, s) in enumerate(cfg["sites"].items()):
            path = data_dir / f"power_{name}.csv"
            if not path.exists():
                raise FileNotFoundError(f"{path} missing - run scripts/fetch_weather.py")
            w = load_power_csv(path)
            names.append(name)
            doy = np.array([d.timetuple().tm_yday for d in w["date"]])
            ea = ea_from_rh_mean(w["tmax"], w["tmin"], w["rh"])
            et0 = et0_pm(w["tmax"], w["tmin"], ea, w["u2"], w["rs"], s["lat"], w["elev"], doy)
            index = {d: i for i, d in enumerate(w["date"])}
            for y in range(w["date"][0].year, w["date"][-1].year + 1):
                start = index.get(dt.date(y, *SEASON_START))
                if start is None or start + WINDOW_DAYS > len(w["date"]):
                    continue
                sl = slice(start, start + WINDOW_DAYS)
                rains.append(w["rain"][sl])
                et0s.append(et0[sl])
                site_idx.append(si)
                years.append(y)
        return cls(
            rain=np.array(rains),
            et0=np.array(et0s),
            site=np.array(site_idx),
            year=np.array(years),
            site_names=names,
        )
