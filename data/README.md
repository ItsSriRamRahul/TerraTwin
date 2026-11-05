# data/

Not committed (see `.gitignore`). Everything here can be re-created.

| Folder | Contents | Created by |
|---|---|---|
| `raw/` | Untouched downloads (NASA POWER daily weather, SoilGrids) | `scripts/fetch_weather.py` |
| `processed/` | Cleaned season tables (ET₀ computed, sliced per rabi season) | `terratwin.twin.weather` |

Weather year split (fixed, no leakage): **train 1991–2015 · validate 2016–2020 · test 2021–2025.**
