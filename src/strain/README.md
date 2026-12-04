# Strain model code

Method and results: `STRAIN_MODEL.md` at the repo root. Run everything from the repo root with the project venv
(pandas, numpy, scikit-learn, scipy, statsmodels, pyarrow).

## Inputs in `data/raw` (gitignored)
`statcast_<year>.csv.gz` (pybaseball), `runners_<year>.csv.gz` (`src/fetch_runners.py`), `abs_2026.csv.gz`, and:

```
python src/strain/fetch_schedule.py data/raw/schedule_2021_2026.csv
python src/strain/fetch_il.py data/raw/il_transactions_2021_2026.csv
```

## 1. Build per-game logs and framing (~4 min for six seasons)
```
bash src/strain/run_all.sh data/raw data/compare/fg_catcher_framing_2021_2026.csv data/derived/strain
```
Per season: `gamelog.py` → `pressure_difficulty.py` (leverage, pitch difficulty) → `add_runners.py` (SB/CS/WP/PB, ABS)
→ `framing.py` (prints r vs FanGraphs; writes `framing_game_<year>.csv`, `framing_season_<year>_vs_fg.csv`).

## 2. Strain analysis (~2 min)
```
bash src/strain/run_analysis.sh
```
| Script | What it does |
|---|---|
| `extract_extra.py` | DH/pinch-hit days for catchers, game table |
| `build_daily.py`, `windows.py` | Daily calendar per catcher-season, acute/chronic windows |
| `analyze.py`, `check.py`, `outcomes2.py` | Variable ranking vs framing; blocking, throwing, bat speed, xwOBAcon |
| `schedule_vars.py` | Travel, time zones, day-after-night |
| `recovery.py` | Recovery decay fit vs flat 7-day sum; rest-day uptick |
| `score.py` | Strain score and index (`reports/strain/score_params.json`) |
| `chronic.py`, `chronic_bat.py`, `il_test.py` | Chronic load, ACWR, late-season decline, IL stints |
| `zones_evidence.py` | Zone table (`reports/strain/zones_evidence.json`) |
| `export_report.py` | 2026 daily file for the coach report |

Intermediates go to `data/derived/strain/work/` (gitignored).
