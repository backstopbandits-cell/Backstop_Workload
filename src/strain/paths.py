"""Paths for the strain model. Raw inputs live in data/raw (gitignored); everything built goes to data/derived/strain."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"                      # statcast_<yr>.csv.gz, runners_<yr>.csv.gz, abs_2026.csv.gz, schedule, IL
BUILD = ROOT / "data" / "derived" / "strain"     # run_all.sh output: gamelog_<yr>.csv, framing_game_<yr>.csv, ...
WORK = BUILD / "work"                            # analysis intermediates
REPORTS = ROOT / "reports" / "strain"            # small result files that are committed
FG_CATCHERS = ROOT / "data" / "compare" / "fg_catcher_framing_2021_2026.csv"
WORK.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
