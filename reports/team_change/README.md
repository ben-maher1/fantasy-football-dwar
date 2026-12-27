# Team changes (ben, 2026-12-27)

**Result: not kept.** WRs who change teams do score less than a simple
history forecast predicts, but DWAR's current WR model already forecasts
them without a consistent miss. A lasting talent step at each move tied the
current model on five-year value, so `mover_step` stays off (empty in
config/model.yaml). The board is unchanged.

## Stages

1. **Where the gap is** (stand-in forecast, 2003-21, no refits;
   `stage1_split.csv`). Movers' five-year miss, % of forecast, by part:

   | Position | Career length | Games/season | Points/game | Five-year |
   | --- | ---: | ---: | ---: | ---: |
   | QB | -5 ± 4 | -12 ± 3 | -8 ± 3 | -28 ± 5 |
   | RB | -9 ± 2 | -2 ± 1 | -2 ± 3 | -14 ± 4 |
   | WR | -7 ± 3 | -3 ± 2 | -6 ± 3 | -18 ± 4 |
   | TE | -5 ± 3 | -1 ± 2 | -6 ± 3 | -13 ± 5 |

2. **Survival and games models** (validate/inactive.py setup, 2013-22 and
   2023-25; `stage2_summary.json`). A mover flag in the games model, and a
   flag for "moved last season" in survival and games, all tied. A flag in
   first-season survival scores much better only because being on a week 1
   roster means a player is still in the league; not used.

3. **WR lasting talent step** (`validate/career.py` variants `mover` vs
   `cur`, 8 fits, all passed diagnostics; `stage3_compare.json`). The step
   (`features/team_change.py`, `model/talent.py` `mover_step`) is
   mover + mover_age x (age - 26) / 3 on the sqrt scale, kept from the move
   on. Fitted: mover -0.06 to -0.19, mover_age +0.09 to +0.13 (younger
   movers drop more), as in stage 1.

   Five-year discounted log score, mover minus current (90% interval):

   | Period | All WRs | Movers' first season |
   | --- | --- | --- |
   | 2014-16 | +0.001 (-0.005, +0.009) | -0.014 (-0.031, +0.001) |
   | 2017-19 | +0.004 (-0.000, +0.008) | +0.008 (-0.001, +0.017) |
   | 2020-22 | -0.006 (-0.013, +0.001) | -0.015 (-0.038, +0.013) |
   | 2023-25 | +0.001 (per-season, no totals) | +0.002 (per-season) |

   Before a mover's first game for the new team, the current model's
   five-year forecasts were not too high: actual minus forecast +26 (2014-16),
   -4 (2017-19), -3 (2020-22) points. The gap in stage 1 belongs to the
   simple forecast, not to DWAR's WR model.

Scripts for stages 1-2 and the stand-in data are in project files
`dwar-wip/team_change/`.
