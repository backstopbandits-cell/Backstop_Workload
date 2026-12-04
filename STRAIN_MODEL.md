# Part 2 — Catcher strain model

Built December 2026 with Turner Pruitt (Backstop Bandits) on top of Ivan Quackenbush's Backstop_Workload study.
The design was agreed with Ivan and Turner before building. Code: `src/strain/`. Small results: `reports/strain/`.

## Data (FanGraphs + pybaseball rule kept)
- Statcast pitches 2021–2026, regular season (pybaseball), `data/raw/statcast_<year>.csv.gz`.
- MLB play-by-play runners (SB/CS/WP/PB/pickoffs) `runners_<year>.csv.gz` and 2026 ABS challenges `abs_2026.csv.gz` (MLB Stats API, as in `src/fetch_runners.py`).
- MLB schedule with start times and venue coordinates (`fetch_schedule.py`) and injured-list transactions (`fetch_il.py`).
- FanGraphs catcher framing (CFraming) season totals, used only to calibrate and check our framing: `data/compare/fg_catcher_framing_2021_2026.csv`.

## Per-game catcher log (`run_all.sh`)
One row per catcher per game: pitches, takes, block chances, blocks, foul tips, opponent swings, running events,
pitchers handled, innings, his own PA, swings, bat speed and xwOBAcon, SB/CS/WP/PB/pickoffs, ABS challenges, plus:
- **Leverage per pitch** — win-expectancy swing by inning/half/score/outs/bases (shrunk to 1); mean ≈ 0.94.
- **Pitch difficulty** — P(block needed or in-zone strike lost) from speed, spin, break, approach angles, location,
  pitch type (AUC 0.96; location alone 0.959, stuff alone 0.77).
- **Framing** — mimics FanGraphs / Jared Cross (2019): strike probability from location × count × batter hand
  (gradient boosting, out-of-fold), residual split among catcher, pitcher and batter (ridge ≈ random effects),
  count-based strike value, one scale factor calibrated to FanGraphs CFraming. Extra strikes ≈ SLAA.
  Correlation with FanGraphs by season: 2021 .93, 2022 .96, 2023 .96, 2024 .95, 2025 .97, 2026 .90.
  2026 is scored on the umpire's **original** call (overturned ABS calls reverted), per the no-ABS rule.

## Strain score
- **Daily strain points** = leverage-weighted pitches caught (one average-leverage pitch = 1 point, ~124 per game).
- **Acute strain** (recovery-aware): carried strain × 0.6 after a day he catches, × 0.5 after a day he doesn't, plus
  that day's points. Fit by grid search; beat a flat 7-day sum (framing t −4.7 vs −3.1). Fatigue clears in 2–3 days.
- **Strain index** = carried strain / 178.7 × 100 (178.7 = everyday starters' average going into a start).
- **Zones** going into a game: Fresh < 50, Normal 50–130, Elevated 130–160, High 160+.
- **Chronic** = average daily points over the prior 28 days / 83.1 × 100 (everyday starter = 100). Shown as context.

## Results (within each catcher-season, controlling for day of season; fit 2021–24, holdout 2025–26)
| Zone | Share of games | Framing 2021–24 | Framing 2025–26 | Bat speed 2024–26 |
|---|---|---|---|---|
| Fresh | 41% | +0.08 | +0.05 | +0.11 mph |
| Normal | 46% | −0.02 | +0.01 | −0.05 |
| Elevated | 8% | −0.12 | −0.12 | −0.13 |
| High | 5% | −0.21 | −0.27 | −0.12 |

Framing in extra strikes per 100 takes vs the catcher's own season normal (`reports/strain/zones_evidence.json`).

- Best single predictor: leverage-weighted pitches caught over the last week. Consecutive days caught also hurts.
- Rest: vs back-to-back starts, +0.12 extra strikes/100 takes after 1 off day, +0.18 after 2, +0.19 after 3+ (plateaus at 2).
- Offense: heavier load lowers his bat speed (−0.11 mph per SD) and xwOBAcon (−.0025 per SD).
- Blocking (WP+PB per chance) and caught-stealing rate move the "worse" way but not significantly.
- Throws to bases and DH days: no effect. Travel distance, time-zone changes, short turnarounds: no effect.
  Day games after night games look worse, but that can't be separated from day games in general.
- **Chronic load adds nothing beyond acute** for same-game or next-14-day framing, bat speed, or late-season decline.
  The acute:chronic ratio did worse than acute alone; the classic ACWR bands were not monotonic.
- **IL stints** (228 in-season, non-COVID, 2021–26): acute strain doesn't predict them. A catcher above his own
  28-day normal got hurt more often in 2021–24 (+17% per SD, t 2.2) but not in 2025–26 (t 0.6). Not a risk flag yet.
- Effects are probably understated: managers already rest tired catchers.

## Coach report
`reports/strain/coach_report_dashboard.html` is the page of the Claude dashboard built on `export_report.py`'s
2026 file (team + week picker; acute, zone, acute after 1 day off, chronic, starts, pitches, days in a row, SLAA+ last 10).
It runs inside that dashboard, not as a standalone page.
