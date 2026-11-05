"""Download NASA POWER daily weather for every site in configs/site/sites.yaml.

Writes one CSV per site to data/raw/power_<site>.csv with columns:
    date, tmax, tmin, rh, u2, rs, rain, elev
(units: °C, °C, %, m/s at 2 m, MJ m-2 day-1, mm/day, m).

Usage:
    python scripts/fetch_weather.py              # all sites, 1991-01-01 .. 2025-12-31
    python scripts/fetch_weather.py --site karimnagar
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
API = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = {
    "T2M_MAX": "tmax",
    "T2M_MIN": "tmin",
    "RH2M": "rh",
    "WS2M": "u2",
    "ALLSKY_SFC_SW_DWN": "rs",
    "PRECTOTCORR": "rain",
}


def fetch(lat: float, lon: float, start: str, end: str) -> dict:
    url = (
        f"{API}?parameters={','.join(PARAMS)}&community=AG"
        f"&latitude={lat}&longitude={lon}&start={start}&end={end}&format=JSON"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "terratwin-research"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)
        except Exception as e:  # network hiccups: retry with backoff
            if attempt == 3:
                raise
            print(f"  retry after error: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default=None)
    ap.add_argument("--start", default="19910101")
    ap.add_argument("--end", default="20251231")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/site/sites.yaml").read_text())
    out_dir = ROOT / "data/raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, s in cfg["sites"].items():
        if args.site and name != args.site:
            continue
        print(f"{name}: fetching {args.start}..{args.end}")
        js = fetch(s["lat"], s["lon"], args.start, args.end)
        elev = js["geometry"]["coordinates"][2]
        fill = js["header"]["fill_value"]
        p = js["properties"]["parameter"]
        dates = sorted(p["T2M_MAX"])
        n_fill = 0
        path = out_dir / f"power_{name}.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", *PARAMS.values(), "elev"])
            for d in dates:
                row = [p[k][d] for k in PARAMS]
                n_fill += sum(v == fill for v in row)
                w.writerow([d, *row, elev])
        print(f"  {len(dates)} days, elev {elev:.0f} m, {n_fill} fill values -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
