# data/

Not committed (see `.gitignore`). Everything here can be re-created.

| Folder | Contents | Created by |
|---|---|---|
| `raw/` | Untouched downloads (NASA POWER daily weather, SoilGrids) | `scripts/fetch_weather.py` |
| `processed/` | Cleaned season tables (ET₀ computed, sliced per rabi season) | `terratwin.twin.weather` |

Weather year split (fixed, no leakage, from `configs/site/sites.yaml`): **train 1991–2014 · validate 2015–2019 · test 2020–2024** (by sowing year).

`processed/weather_bank_<hash>.npz` is the cached weather bank (rebuilt when the raw CSVs or sites config change). `processed/farm_pools/` holds the sampled farm pools for the GPU twin. Both are gitignored and re-created on demand; set `TERRATWIN_CACHE_DIR` to move them. The frozen test set is `configs/eval/test_manifest.yaml`.
