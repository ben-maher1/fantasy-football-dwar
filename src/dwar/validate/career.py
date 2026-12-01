"""Game-by-game career test (plan "game-by-game career model and role
context", approved by ben 2026-11-05).

Each variant is fit once on WR seasons 2013-2019, then stepped through
2020-2022 one game at a time (`validate/stepthrough.py`), scored against
what happened through 2025. Variants are compared on the same forecasts.

    uv run python -m dwar.validate.career run base      # the current WR model
    uv run python -m dwar.validate.career run games     # + per-game talent steps
    uv run python -m dwar.validate.career compare games base
    uv run python -m dwar.validate.career run base holdout   # final 2023-2025 check
    uv run python -m dwar.validate.career compare form4 base holdout
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from dwar.config import data_dir, load_model_config, load_scoring
from dwar.features.asof import RawTables, asof_snapshot
from dwar.features.player_tables import build_player_tables
from dwar.features.prospect import METRICS as PROSPECT_METRICS
from dwar.features.prospect import prospect_table
from dwar.model.data import build_model_data
from dwar.model.diagnostics import check_fit
from dwar.model.fit import position_data, sample
from dwar.validate.score import BOOTSTRAP
from dwar.validate.stepthrough import DISCOUNT, HORIZON, Settings, step_through

log = logging.getLogger(__name__)

# Position under test; DWAR_POSITION=RB runs the same variants for RBs
# (plan "game-by-game RB model and usage tests", ben 2026-11-09), with
# results in experiments/career_rb.
POSITION = os.environ.get("DWAR_POSITION", "WR")
FIRST_SEASON = 2013
FIT_AS_OF = date(2020, 8, 1)      # before the 2020 season: the fit sees 2013-2019
TEST_SEASONS = (2020, 2021, 2022)
# The final check, run once on the kept variant and base: fit on 2013-2022,
# step through 2023-2025. Outcomes stop at 2025, so there are no discounted
# totals here (they need three later seasons); per-season scores combine
# with the discount instead.
PERIODS = {
    "dev": (FIT_AS_OF, TEST_SEASONS),
    "holdout": (date(2023, 8, 1), (2023, 2024, 2025)),
    # Earlier periods (2026-11-06, for the rookie bust check): same seven-
    # season fit window as dev, shifted back. Before 2013 there are no snap
    # counts, which only the injury-exit flag uses.
    "p14": (date(2014, 8, 1), (2014, 2015, 2016)),
    "p17": (date(2017, 8, 1), (2017, 2018, 2019)),
}
# First season of each period's fit and outcomes data (FIRST_SEASON otherwise).
PERIOD_FIRST = {"p14": 2007, "p17": 2010}
OUTCOMES_AS_OF = date(2026, 3, 1)  # after the 2025 season
LAST_SEASON = 2025
N_SETTINGS = 100                   # posterior draws of the settings used by the filter
# Particles per draw. 40 was too few: with no rejuvenation the particles of a
# season's level collapse onto a few values and the filter under-reacts to
# new games (early_m400). Results before 2026-11-05 evening used 40 and are
# archived in experiments/career/m40.
PARTICLES = 400

VARIANTS: dict[str, dict] = {
    # Variants start from config/model.yaml, which now has the game-by-game
    # terms on, so earlier variants turn off what they lacked.
    "base": {"game_steps": (), "qb_drift": ()},  # growth and first-round step on
    # RB step 1: the current RB model (season level; no QB drift, growth
    # or first-round step, as config/model.yaml has for RB) vs the
    # game-by-game model with young steps. Situation factors are off in this
    # harness for both.
    "rb_base": {"game_steps": (), "qb_drift": (), "young_steps": (), "sampler": {"draws": 3500}},
    "rb_career": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                  "sampler": {"draws": 3500}},
    # RB step 3: + recent carry share and snap-share change (step 2 found
    # both predict rb_career's misses in all four periods).
    "rb_usage": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                 "usage": (POSITION,), "sampler": {"draws": 3500}},
    # 2026-11-10 (ben): star RBs past 29 ran ~3 PPG high a season out, and
    # backs at ~15.6 PPG at 30 went 11.8 / 8.1 / 7.0 after (model: about
    # 15 / 12 / 10). rb_late = rb_usage + an extra straight-line decline past 28.
    # Result: tie in all three periods (discounted log +.003 / +.001 / -.002);
    # age_late came out near zero (+0.11 / -0.01 / +0.02, sd ~0.1). Old RBs
    # as a group (6+ PPG at 29+) are forecast well; only the ~10 star cases
    # run high. Not kept.
    "rb_late": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                "usage": (POSITION,), "sampler": {"draws": 3500}, "age_curve": {POSITION: "late"}},
    # 2026-11-10 (ben): productive young RBs drafted in rounds 3-7 or
    # undrafted ran 1.0-1.4 PPG below rb_usage's forecasts in career years
    # 2-4 (all four periods). rb_growth = rb_usage + the draft-scaled growth
    # steps at career years 2 and 3 and the first-round rookie step that
    # QB/WR/TE use.
    "rb_growth": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                  "usage": (POSITION,), "sampler": {"draws": 3500}, "growth": (POSITION,), "rookie_round1": (POSITION,)},
    # 2026-11-11 (ben): a backup's points in games his team's lead back
    # missed say about half as much about next season (features/fill_in.py).
    # rb_fill = rb_usage + a shift in those games.
    "rb_fill": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                "usage": (POSITION,), "fill_in": (POSITION,), "sampler": {"draws": 3500}},
    # TE step 1 (plan "game-by-game TE model with usage and efficiency",
    # ben 2026-11-14): the current TE model (season level, with growth and
    # first-round step as config/model.yaml has for TE) vs the game-by-game
    # model with young steps. Run with DWAR_POSITION=TE.
    "te_base": {"game_steps": (), "qb_drift": (), "young_steps": (), "sampler": {"draws": 3500}},
    "te_career": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                  "sampler": {"draws": 3500}},
    # Result (2026-11-15): mixed, not kept (discounted log +.003 / -.006 /
    # -.004 / +.015 on p14 / p17 / dev / holdout); rest-of-season better in
    # all four, two+ seasons out worse for young TEs. te_form = te_career
    # without the young steps.
    "te_form": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (), "form_rho": None,
                "sampler": {"draws": 3500}},
    # te_form result (2026-11-15): tie/worse, not kept (discounted log
    # -.007 / -.003 / -.004 / +.012 on p14 / p17 / dev / holdout; 2 of 4 fits
    # just missed R-hat). So TE stays season level and step 2 (in-season
    # targets) was not run.
    # TE step 3: te_base + an offseason drift with the player's own yards
    # per target (features/efficiency.py) through the QB-drift machinery,
    # faded into later seasons as estimated from the data (fade_qb).
    "te_eff": {"game_steps": (), "qb_drift": (POSITION,), "eff_drift": (POSITION,), "young_steps": (), "fade_qb": True,
               "sampler": {"draws": 3500}},
    # te_eff result (2026-11-15): worse in all four periods, not kept
    # (discounted log -.004 / -.008 / -.024 / -.001; MAE -.097 on dev). The
    # next-season miss of high-target, low-yards-per-target TEs (about 1 PPG,
    # 45 TE seasons) is real in the residuals but too small and rare for a
    # term on every TE to pay for itself.
    "games": {"game_steps": (POSITION,)},        # + talent steps after every game
    # games was a bit worse: its lasting per-game steps made later seasons
    # too uncertain. form keeps lasting change at the offseason and makes
    # in-season movement a decaying form term.
    "form": {"game_steps": (POSITION,), "game_mode": "form"},
    # form's fit just missed the checks on sigma_form (R-hat 1.011, ESS 283): longer tuning.
    "form2": {"game_steps": (POSITION,), "game_mode": "form", "sampler": {"tune": 2500}},
    # form2 still mixed slowly on rho_form (ESS 274): form3 scales the weekly
    # shock by sqrt(1 - rho^2), so sigma_form is the long-run form SD.
    "form3": {"game_steps": (POSITION,), "game_mode": "form"},
    # form3 forecast the same as form but still had ESS 274 on rho_form with
    # 8000 draws: rho mixes slowly but steadily, so take more draws.
    "form4": {"game_steps": (POSITION,), "game_mode": "form", "sampler": {"draws": 3500}},
    # form4 forecast the same and was just over on rho_form's R-hat (1.011).
    "form5": {"game_steps": (POSITION,), "game_mode": "form", "sampler": {"draws": 5000}},
    # form5's 2023 holdout fit diverged: the form term's rho^-j scaling
    # overflowed at small rho. form6 = form with the stable decay-matrix
    # version (same model) at the usual draws.
    "form6": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": ()},
    # + offseason drift with the QB rating (ben, 2026-11-05: WRs with a
    # bottom-quarter QB were over-forecast ~0.9 PPG the next season).
    "qb": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,)},
    # qb forecast better than form6 but missed on rho_form (R-hat 1.018): more draws.
    "qb2": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500}},
    # qb2's 2023 holdout fit had one chain stuck at a low-rho mode: qb3 =
    # qb2 with rho_form's prior moved off that mode (Beta(8, 2)).
    "qb3": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500}},
    # The 2026 WR fit (2013-2026) had a chain in a second mode where fast
    # "form" replaced weekly noise; qb4 = qb3 with form's spread a fraction
    # of the weekly noise's (model/talent.py form_ratio).
    "qb4": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
            "reuse_fit": {"dev": "qbfade"}},
    # ben, 2026-11-05 (Jalen Coker): qb4 carries today's QB into every
    # projected season. A WR's QB rating keeps only ~0.26 of its distance
    # from average a season later (QBs and teams change): qbfade fades it
    # (features/qb_rating.QBFade). Same model as qb4 (holdout: reuses qb3's fit).
    "qbfade": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
               "fade_qb": True, "reuse_fit": {"holdout": "qb3"}},
    # qbfade tied qb4 (dev discounted MAE +0.003, log -0.001; holdout +0.001/0.000)
    # and is kept (config/value.yaml qb_fade): it matches how little a QB rating carries.
    # ... and a cubic WR age curve: the quadratic peaks at ~24. Tied too (dev
    # MAE -0.003, log -0.002); peak still ~25, gentler after 30: not kept.
    # ben, 2026-11-05: young WRs running hot beat their forecasts (rest of
    # season and next) by 1-2 PPG. tau_early lets talent move more between
    # seasons early in a career; exits leaves injury-exit games out of the fit.
    "early": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
              "fade_qb": True, "tau_early": (POSITION,)},
    "exits": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
              "fade_qb": True, "injury_exits": (POSITION,)},
    # Results (dev, vs qbfade): early tied (lam_tau -0.13 +- 0.26: young WRs'
    # talent does not move more between seasons); exits worse at every
    # horizon (discounted log -0.013). Neither kept.
    # early's step-through with 10x the particles: does the filter itself under-react?
    "early_m400": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                   "fade_qb": True, "tau_early": (POSITION,), "particles": 400, "reuse_fit": {"dev": "early"}},
    # ben, 2026-11-06: with the fixed test, hot young WRs still beat their
    # forecasts (2023-25: +1.3 rest of season, +1.1 next). young adds lasting
    # in-season steps for young players only (games' steps for everyone made
    # later seasons too uncertain).
    "young": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
              "fade_qb": True, "young_steps": (POSITION,)},
    # Few-game players (ben, 2026-11-12): a handful of games moved players
    # past draft capital about 3-5x more than history supports. Three fixes,
    # each vs "young" (WR) / "rb_usage" (RB): early games get extra weekly
    # noise; the rookie prior's spread depends on draft capital; no young steps.
    "wr_noise": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                 "fade_qb": True, "young_steps": (POSITION,), "early_noise": (POSITION,)},
    "wr_pick_sd": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                   "fade_qb": True, "young_steps": (POSITION,), "pick_sd": (POSITION,)},
    "wr_no_young": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                    "fade_qb": True, "young_steps": ()},
    "rb_noise": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                 "usage": (POSITION,), "early_noise": (POSITION,), "sampler": {"draws": 3500}},
    "rb_pick_sd": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (POSITION,), "form_rho": None,
                   "usage": (POSITION,), "pick_sd": (POSITION,), "sampler": {"draws": 3500}},
    "rb_no_young": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (), "young_steps": (), "form_rho": None,
                    "usage": (POSITION,), "sampler": {"draws": 3500}},
    # Age-curve shapes, 2026-11-06, vs "young" on dev: plateau (rise to 24,
    # flat to 28, then ~-0.16 sqrt/yr) worse (discounted log -0.011, MAE
    # -0.040; veterans 2-3 seasons out worst). Talent-shifted peak: age_shift
    # -1.4 +- 0.6 years per SD of level (better WRs peak earlier, not later),
    # forecasts tie (log -0.003). Neither kept.
    # y3 (2026-11-06): first-round picks' bigger step into career year 3, vs
    # young on all four periods: ties (discounted log +0.004 dev, -0.001
    # holdout, +0.003 p14, -0.001 p17); slow-starting 1st-rounders' year-3
    # tails barely moved (PIT<.10 23% -> 23%). Not kept.
    # ar (2026-11-07): talent pulled toward average between seasons
    # (season_rho), vs young5. Diagnosis: forecasts too spread, slope of
    # actual on forecast 0.85 one season out to 0.69 five out.
    "ar": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
           "fade_qb": True, "young_steps": (POSITION,), "season_rho": (POSITION,)},
    "ar2": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
            "fade_qb": True, "young_steps": (POSITION,), "season_rho": (POSITION,), "season_rho_mean": "vet"},
    # Lasting level (random walk) plus a fading per-season bump (AR(1),
    # rho_bump), vs young5 and ar2 (ben, 2026-11-07: ar2 pulled stars to
    # the population mean; this lets a big year fade without pulling the
    # player's lasting level down).
    "bump": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
             "fade_qb": True, "young_steps": (POSITION,), "season_bump": (POSITION,)},
    # bump with no bump in a player's first season (bump's fits failed:
    # sigma_rookie vs the first-season bump; ben, 2026-11-07).
    "bump2": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
              "fade_qb": True, "young_steps": (POSITION,), "season_bump": (POSITION,), "season_bump_first": False},
    # bump with twice the draws and longer tuning, so the first-season
    # bump vs start-SD trade-off can mix (ben, 2026-11-08).
    "bumpl": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 7000, "tune": 2000},
              "fade_qb": True, "young_steps": (POSITION,), "season_bump": (POSITION,)},
    # Rookie season's own boost/dip that does not carry into year 2
    # (star over-forecast plan option A; ben approved 2026-11-08).
    "fluke": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
              "fade_qb": True, "young_steps": (POSITION,), "rookie_fluke": (POSITION,)},
    "y3": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
           "fade_qb": True, "young_steps": (POSITION,), "tau_y3": (POSITION,)},
    # young scored 5 seasons out at 0.80 (ben, 2026-11-07: test before
    # switching DWAR's horizon to 5 seasons).
    "young5": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
               "fade_qb": True, "young_steps": (POSITION,), "horizon": 5, "discount": 0.8},
    # College prospect profiles in the rookie prior (plan "prospect profiles
    # for young WRs", ben 2026-11-08), on top of young5. Leave-one-out
    # variants "prospect-<metric>" are added below.
    "prospect": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                 "fade_qb": True, "young_steps": (POSITION,), "horizon": 5, "discount": 0.8,
                 "prospect": {POSITION: PROSPECT_METRICS}},
    # Hot-starting mid-round rookie WRs were under-forecast (Douglas check,
    # 2026-11-28: 8.5+ PPG after 7 games beat the next-season forecast by
    # 2.9). rookie_t: Student-t rookie prior on top of young5 (plan "fix
    # hot-starting rookie WR forecasts", ben approved 2026-11-28).
    "wr_rookie_t": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                    "fade_qb": True, "young_steps": (POSITION,), "horizon": 5, "discount": 0.8,
                    "rookie_t": (POSITION,)},
    # Result (2026-11-28): ties young5 in all three periods (discounted log
    # -0.001 dev, +0.001 p17, -0.000 p14); nu_rookie ~17-21 (near Normal), and
    # hot rookies' forecasts barely moved. Not kept. Hot (8.5+ PPG after 5-9
    # games) mid-round rookies were under-forecast next season in p14 (+3.3)
    # and p17 (+2.0) but not dev (-0.6), and 6-8.5 starters just as much.
    # ben, 2026-11-28: rookie prior center quadratic in log pick for WR and
    # TE, as for RBs (rookie_pick_quad; replaces the first-round step).
    "wr_quad": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                "fade_qb": True, "young_steps": (POSITION,), "horizon": 5, "discount": 0.8,
                "rookie_pick_quad": (POSITION,)},
    "te_base5": {"game_steps": (), "qb_drift": (), "young_steps": (), "sampler": {"draws": 3500},
                 "horizon": 5, "discount": 0.8},
    "te_quad": {"game_steps": (), "qb_drift": (), "young_steps": (), "sampler": {"draws": 3500},
                "horizon": 5, "discount": 0.8, "rookie_pick_quad": (POSITION,)},
    "plateau": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                "fade_qb": True, "young_steps": (POSITION,), "age_curve": {POSITION: "plateau"}},
    "agetalent": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
                  "fade_qb": True, "young_steps": (POSITION,), "age_curve": {POSITION: "talent"}},
    "cubic": {"game_steps": (POSITION,), "game_mode": "form", "qb_drift": (POSITION,), "sampler": {"draws": 3500},
              "fade_qb": True, "age_curve": {POSITION: "cubic"}},
}


# Five seasons from draft day = the rookie season + 4 more (horizon 4), so
# the 2021 class is scored too (ben, 2026-11-28). Same fits; step-through only.
for _n in ("young5", "wr_quad", "te_base5", "te_quad"):
    VARIANTS[f"{_n}_h4"] = VARIANTS[_n] | {"horizon": 4, "reuse_fit": {p: _n for p in PERIODS}}

# young5's c15 fold fit just missed R-hat (1.016 at beta1): the same model with more draws.
VARIANTS["young5_d5"] = VARIANTS["young5"] | {"draws_by_position": {"WR": 6000}}  # draws_by_position overrides sampler.draws

# Player-specific weekly spread (plan "player-specific weekly spread for WRs",
# ben approved 2026-11-30): forward windows vs young5, held-out class folds vs wr_quad.
VARIANTS["wr_spread"] = VARIANTS["young5"] | {"player_spread": (POSITION,), "rookie_pick_quad": ("RB",)}  # young5 fits predate the WR quadratic: keep the WR line
VARIANTS["wr_quad_spread"] = VARIANTS["wr_quad"] | {"player_spread": (POSITION,)}
# Result (2026-11-30): players' spreads differ little (tau_spread 0.07-0.10,
# about +-9%); forward windows tie or slightly worse (discounted log -0.001
# dev, +0.000 p17, -0.005 p14); the big-week gap is unchanged (veterans with
# 0 / 2+ big weeks -1.07 / +0.48 vs -1.08 / +0.51). The c11 fold fit missed
# R-hat (1.013); folds stopped there. Not kept.
# Big-week drift (plan "big weeks", ben 2026-11-30 "Test both"): the
# offseason step's mean moves with the season before's share of 20+ point
# games (extra slope out of a rookie season), and in the second version also
# its air-yards share. On young5 with the WR line, vs young5.
VARIANTS["wr_bigdrift"] = VARIANTS["young5"] | {"feat_drift": {POSITION: ("big", "big_rookie")}, "rookie_pick_quad": ("RB",)}
VARIANTS["wr_bigair_drift"] = VARIANTS["young5"] | {"feat_drift": {POSITION: ("big", "big_rookie", "air")}, "rookie_pick_quad": ("RB",)}
# Result (2026-12-01, all 6 fits pass): the fit's big-week drift comes out
# NEGATIVE (-0.25 to -0.30, rookie extra ~0 +- 0.8), air-yards drift too
# (-0.15 to -0.50). bigdrift vs young5, five-year value: log +0.009 dev /
# +0.009 p17 / +0.018 p14, MAE -0.2 / -0.5 / +2.1 (mixed); the big-week gap
# WIDENS (veterans 0 / 2+ big weeks -1.19 / +0.73 vs -1.08 / +0.51).
# bigair_drift is worse than bigdrift on dev and p17. Neither kept.

# All eight tied the current model in every period. In the current model's
# rookie forecast errors, early declare and age-adjusted yards per team pass
# attempt had the steadiest slopes (+0.3-0.8 PPG per SD in 2014-16, 2017-19
# and 2020-22); "lean" keeps only those two (the holdout was not looked at).
VARIANTS["prospect_lean"] = VARIANTS["prospect"] | {"prospect": {POSITION: ("yptpa_age", "early_declare")}}
for _m in PROSPECT_METRICS:
    VARIANTS[f"prospect-{_m}"] = VARIANTS["prospect"] | {
        "prospect": {POSITION: tuple(x for x in PROSPECT_METRICS if x != _m)}}


def root(name: str, period: str = "dev") -> Path:
    base = data_dir() / "experiments" / ("career" if POSITION == "WR" else f"career_{POSITION.lower()}")
    return base / name if period == "dev" else base / period / name


def _tables(as_of: date):
    return build_player_tables(asof_snapshot(RawTables.from_cache(), as_of), load_scoring("half_ppr"))


def run(name: str, period: str = "dev", seed: int = 0) -> Path:
    fit_as_of, test_seasons = PERIODS[period]
    first_season = PERIOD_FIRST.get(period, FIRST_SEASON)
    base = load_model_config()
    v = dict(VARIANTS[name])
    fade = v.pop("fade_qb", False)
    reuse = v.pop("reuse_fit", {}).get(period)
    particles = v.pop("particles", PARTICLES)
    horizon, discount = v.pop("horizon", HORIZON), v.pop("discount", DISCOUNT)
    if "sampler" in v:
        v["sampler"] = base.sampler.model_copy(update=v["sampler"])
    cfg = base.model_copy(update={"first_season": first_season, "positions": (POSITION,),
                                  "first_season_by_position": {POSITION: first_season}} | v)
    out = root(name, period)
    out.mkdir(parents=True, exist_ok=True)
    fit_tables = _tables(fit_as_of)
    # Prospect metrics use only college seasons before each player's draft;
    # their age reference is built from players drafted by the fit date.
    prospect = prospect_table(fit_as_of, (POSITION,)) if cfg.prospect.get(POSITION) else None
    d = position_data(fit_tables, POSITION, cfg, prospect=prospect)
    nc = out / "fit.nc"
    if reuse and not nc.exists():
        # Same model as `reuse`: only the step-through differs.
        nc.symlink_to(root(reuse, period) / "fit.nc")
    if nc.exists():
        posterior = xr.open_datatree(nc)
    else:
        start = time.perf_counter()
        posterior = sample(d, cfg)
        runtime = time.perf_counter() - start
        diag = check_fit(posterior, cfg.diagnostics)
        (out / "diagnostics.json").write_text(json.dumps(diag.to_dict() | {"runtime_s": round(runtime, 1)}, indent=2, default=str))
        posterior.to_netcdf(nc)
        log.info("%s fit: passed=%s runtime %.0fs %s", name, diag.passed, runtime, diag.failures)
    total = posterior["posterior"].sizes["chain"] * posterior["posterior"].sizes["draw"]
    draws = np.random.default_rng(seed).choice(total, N_SETTINGS, replace=False)
    settings = Settings.from_posterior(d, posterior, cfg.likelihood_for(POSITION), np.sort(draws), fade_qb=fade,
                                     bump_first=cfg.season_bump_first,
                                       feat_names=tuple(cfg.feat_drift.get(POSITION, ())))
    exits = POSITION in cfg.injury_exits
    if exits:
        # Injury exits are left out of the fit; forecasts add them back at
        # the rate (and with the points) seen in the fit's own seasons.
        w = fit_tables.player_weeks.filter((pl.col("position") == POSITION) & (pl.col("season") >= cfg.first_season_by_position.get(POSITION, cfg.first_season)))
        hurt = w.filter(pl.col("injury_exit"))
        settings = replace(settings, exit_rate=hurt.height / w.height, exit_points=hurt["fpts"].to_numpy())
        log.info("injury exits: %.1f%% of games, %.2f points on average", 100 * settings.exit_rate, hurt["fpts"].mean())
    full = build_model_data(
        _tables(OUTCOMES_AS_OF), POSITION, first_season, min_plays=cfg.min_plays.get(POSITION, 0),
        unplayed_rookies=False, reference_players=d.player_ids, injury_exits="flag" if exits else "keep",
        fill_in=POSITION in cfg.fill_in,
        eff_rating=POSITION in cfg.eff_drift,
        prospect_covariates=None if prospect is None else prospect.select("player_id", *cfg.prospect[POSITION]),
    )
    if full.prospect_x_names != settings.prospect_names:
        raise ValueError(f"prospect columns differ: {full.prospect_x_names} vs {settings.prospect_names}")
    start = time.perf_counter()
    rows = step_through(settings, full, test_seasons, LAST_SEASON, seed=cfg.seed, m=particles,
                        horizon=horizon, discount=discount)
    log.info("%s step-through: %d rows in %.0fs", name, rows.height, time.perf_counter() - start)
    path = out / "forecasts.parquet"
    rows.write_parquet(path)
    return path


# Held-out draft classes (ben, 2026-11-28): instead of fitting only on the
# seasons before a test window, hold out whole draft classes. Their players
# are removed from the fit entirely (every season, so none of their careers
# leaks in); the fit uses everyone else over FOLD_FIRST-2025; the held-out
# rookies are then forecast from their first game on. Every class 2011-2021
# is scored once, on five seasons from draft day (rookie year + 4).
FOLD_FIRST = 2011
FOLDS = {"c11": (2011, 2014), "c15": (2015, 2018), "c19": (2019, 2021)}


def _class_year(static: pl.DataFrame) -> pl.Expr:
    return pl.coalesce(pl.col("draft_year"), pl.col("first_season"))


def held_out_ids(tables, fold: str) -> set[str]:
    lo, hi = FOLDS[fold]
    st = tables.player_static.filter(pl.col("position") == POSITION).with_columns(cls=_class_year(tables.player_static))
    return set(st.filter(pl.col("cls").is_between(lo, hi))["player_id"].to_list())


def _drop_players(tables, ids: set[str]):
    from dwar.features.player_tables import PlayerTables

    keep = lambda df: df.filter(~pl.col("player_id").is_in(list(ids)))
    return PlayerTables(as_of=tables.as_of, player_weeks=keep(tables.player_weeks),
                        player_seasons=keep(tables.player_seasons), player_static=keep(tables.player_static))


def run_fold(name: str, fold: str, seed: int = 0) -> Path:
    """Variant `name` on one held-out-classes fold; forecasts for the held-out
    players only, scored with horizon 4 (five seasons) at DISCOUNT."""
    import dwar.validate.stepthrough as ST

    base = load_model_config()
    v = dict(VARIANTS[name])
    fade = v.pop("fade_qb", False)
    v.pop("reuse_fit", None)
    particles = v.pop("particles", PARTICLES)
    v.pop("horizon", None)
    discount = v.pop("discount", DISCOUNT)
    if "sampler" in v:
        v["sampler"] = base.sampler.model_copy(update=v["sampler"])
    cfg = base.model_copy(update={"first_season": FOLD_FIRST, "positions": (POSITION,),
                                  "first_season_by_position": {POSITION: FOLD_FIRST}} | v)
    out = root(name, fold)
    out.mkdir(parents=True, exist_ok=True)
    all_tables = _tables(OUTCOMES_AS_OF)
    ids = held_out_ids(all_tables, fold)
    d = position_data(_drop_players(all_tables, ids), POSITION, cfg)
    assert not ids & set(d.player_ids), "held-out players leaked into the fit"
    nc = out / "fit.nc"
    if nc.exists():
        posterior = xr.open_datatree(nc)
    else:
        start = time.perf_counter()
        posterior = sample(d, cfg)
        runtime = time.perf_counter() - start
        diag = check_fit(posterior, cfg.diagnostics)
        (out / "diagnostics.json").write_text(json.dumps(diag.to_dict() | {"runtime_s": round(runtime, 1)}, indent=2, default=str))
        posterior.to_netcdf(nc)
        log.info("%s %s fit: passed=%s runtime %.0fs %s", name, fold, diag.passed, runtime, diag.failures)
    total = posterior["posterior"].sizes["chain"] * posterior["posterior"].sizes["draw"]
    draws = np.random.default_rng(seed).choice(total, N_SETTINGS, replace=False)
    settings = Settings.from_posterior(d, posterior, cfg.likelihood_for(POSITION), np.sort(draws), fade_qb=fade,
                                       bump_first=cfg.season_bump_first,
                                       feat_names=tuple(cfg.feat_drift.get(POSITION, ())))
    full = build_model_data(all_tables, POSITION, FOLD_FIRST, min_plays=cfg.min_plays.get(POSITION, 0),
                            unplayed_rookies=False, reference_players=d.player_ids)
    every = ST.players
    ST.players = lambda dd: [p for p in every(dd) if p.player_id in ids]
    try:
        lo, hi = FOLDS[fold]
        rows = step_through(settings, full, tuple(range(lo, hi + 1)), LAST_SEASON, seed=cfg.seed, m=particles,
                            horizon=4, discount=discount)
    finally:
        ST.players = every
    rows = rows.filter(pl.col("career_year") == 1)
    path = out / "forecasts.parquet"
    rows.write_parquet(path)
    log.info("%s %s: %d held-out players, %d rows", name, fold, len(ids), rows.height)
    return path

def _points(d, seasons: tuple[int, ...], last_season: int) -> pl.DataFrame:
    """Forecast points like `step_through`'s with plain features: draft slot,
    career games and PPG so far, PPG over the last 8 games, and each
    stretch's actual PPG (horizon -1 = discounted total points)."""
    from dwar.validate.stepthrough import players

    rows = []
    for p in players(d):
        hist: list[float] = []
        by = dict(zip(p.seasons, range(len(p.seasons))))
        for j, season in enumerate(p.seasons):
            g = p.games[j]
            for k in range(len(g) + 1):
                if season in seasons and k < len(g):
                    later = [g[k:]] + [p.games[by[season + h]] if season + h in by else None for h in range(1, HORIZON + 1)]
                    base = {"player_id": p.player_id, "season": season, "games_before": k,
                            "pick_z": p.pick_z, "undrafted": p.undrafted, "career_games": float(p.career_games[j][k]),
                            "ppg_sofar": float(np.mean(hist)) if hist else 0.0, "n_sofar": len(hist),
                            "ppg_recent": float(np.mean(hist[-8:])) if hist else 0.0}
                    for h, a in enumerate(later):
                        if a is not None and season + h <= last_season:
                            rows.append(base | {"horizon": h, "games": len(a), "actual": float(a.mean())})
                    if season + HORIZON <= last_season:
                        tot = sum(DISCOUNT**h * float(a.sum()) for h, a in enumerate(later) if a is not None)
                        rows.append(base | {"horizon": -1, "games": int(sum(len(a) for a in later if a is not None)),
                                            "actual": tot})
                if k < len(g):
                    hist.append(float(g[k]))
    return pl.DataFrame(rows)


def history_baseline() -> Path:
    """A plain regression baseline, fit on forecast points from 2013-2019
    (outcomes through 2019) and applied to the test points: per stretch and
    career stage, actual on [1, pick z, undrafted, PPG so far, last-8 PPG,
    log(1 + games so far)], with a normal predictive (residual SD by stretch
    and stage; for totals, also scaled by games)."""
    from scipy.stats import norm

    fit_tables = _tables(FIT_AS_OF)
    cfg = load_model_config().model_copy(update={"first_season": FIRST_SEASON})
    d_train = position_data(fit_tables, POSITION, cfg)
    full = build_model_data(_tables(OUTCOMES_AS_OF), POSITION, FIRST_SEASON, unplayed_rookies=False,
                            reference_players=d_train.player_ids)
    train = _points(full, tuple(range(FIRST_SEASON, 2020)), 2019)
    test = _points(full, TEST_SEASONS, LAST_SEASON)

    def design(df: pl.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(df.height), df["pick_z"], df["undrafted"], df["ppg_sofar"],
                                df["ppg_recent"], np.log1p(df["n_sofar"].to_numpy())])

    out = []
    for (h, st), te in test.with_columns(stage=_stage(pl.col("career_games"))).group_by("horizon", "stage"):
        tr = train.with_columns(stage=_stage(pl.col("career_games"))).filter((pl.col("horizon") == h) & (pl.col("stage") == st))
        scale_tr = tr["games"].to_numpy() if h == -1 else np.ones(tr.height)
        scale_te = te["games"].to_numpy() if h == -1 else np.ones(te.height)
        y = tr["actual"].to_numpy() / np.maximum(scale_tr, 1)
        b = np.linalg.lstsq(design(tr), y, rcond=None)[0]
        resid_sd = float(np.std(y - design(tr) @ b))
        # Residual SD per game falls with games for PPG stretches; use the
        # train residuals' fit on 1/sqrt(games) for a per-row SD.
        if h >= 0:
            gg = tr["games"].to_numpy().astype(float)
            r2 = (y - design(tr) @ b) ** 2
            c = np.linalg.lstsq(np.column_stack([np.ones_like(gg), 1 / gg]), r2, rcond=None)[0]
            sd = np.sqrt(np.maximum(c[0] + c[1] / te["games"].to_numpy(), 0.25))
        else:
            sd = np.full(te.height, resid_sd)
        mean = (design(te) @ b) * np.maximum(scale_te, 1)
        sd = sd * np.maximum(scale_te, 1)
        a = te["actual"].to_numpy()
        out.append(te.select("player_id", "season", "games_before", "horizon", "games", "actual", "career_games",
                             "pick_z", "undrafted").with_columns(
            pred_mean=pl.Series(mean), log_score=pl.Series(norm.logpdf(a, mean, sd)), pit=pl.Series(norm.cdf(a, mean, sd)),
        ))
    path = root("history")
    path.mkdir(parents=True, exist_ok=True)
    pl.concat(out).write_parquet(path / "forecasts.parquet")
    return path / "forecasts.parquet"


KEYS = ["player_id", "season", "games_before", "horizon"]
FLOOR_WEIGHT, FLOOR_PPG = 0.01, 40.0


def _floored(log_score: np.ndarray, games: np.ndarray, total: bool) -> np.ndarray:
    """1% floor spread over 0-40 PPG (over 0-40 points per game times games for totals)."""
    width = FLOOR_PPG * (games if total else 1.0)
    return np.log((1 - FLOOR_WEIGHT) * np.exp(log_score) + FLOOR_WEIGHT / width)


def _stage(career_games: pl.Expr) -> pl.Expr:
    return (pl.when(career_games == 0).then(pl.lit("0"))
            .when(career_games <= 3).then(pl.lit("1-3"))
            .when(career_games <= 8).then(pl.lit("4-8"))
            .when(career_games <= 17).then(pl.lit("9-17"))
            .otherwise(pl.lit("18+")))


def compare(a: str, b: str, period: str = "dev", seed: int = 0) -> dict:
    """Variant `a` minus `b` (positive = `a` better) on the same forecasts,
    per stretch and career stage, with bootstrap 90% intervals over players.
    `discounted` combines the per-season scores with DWAR's discount."""
    fa, fb = (pl.read_parquet(root(n, period) / "forecasts.parquet") for n in (a, b))
    j = fa.join(fb.select(*KEYS, "pred_mean", "log_score", "pit"), on=KEYS, suffix="_b").with_columns(
        stage=_stage(pl.col("career_games"))
    )
    total = (j["horizon"] == -1).to_numpy()
    g = j["games"].to_numpy().astype(float)
    j = j.with_columns(
        ls_a=pl.Series(np.where(total, _floored(j["log_score"].to_numpy(), g, True), _floored(j["log_score"].to_numpy(), g, False))),
        ls_b=pl.Series(np.where(total, _floored(j["log_score_b"].to_numpy(), g, True), _floored(j["log_score_b"].to_numpy(), g, False))),
        err_a=(pl.col("actual") - pl.col("pred_mean")).abs(),
        err_b=(pl.col("actual") - pl.col("pred_mean_b")).abs(),
    )
    players = j["player_id"].unique().sort().to_list()
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(players), size=(BOOTSTRAP // 5, len(players)))

    def summary(g: pl.DataFrame) -> dict:
        # Per-player sums so the bootstrap resamples players (their forecasts are correlated).
        per = g.group_by("player_id").agg(
            n=pl.len(), w=pl.col("games").sum(),
            ea=(pl.col("err_a") * pl.col("games")).sum(), eb=(pl.col("err_b") * pl.col("games")).sum(),
            la=pl.col("ls_a").sum(), lb=pl.col("ls_b").sum(),
        )
        per = pl.DataFrame({"player_id": players}).join(per, on="player_id", how="left").fill_null(0)
        n, w, ea, eb, la, lb = (per[c].to_numpy().astype(float) for c in ("n", "w", "ea", "eb", "la", "lb"))
        mae = lambda e, i=slice(None): float(e[i].sum() / max(w[i].sum(), 1))
        ls = lambda l, i=slice(None): float(l[i].sum() / max(n[i].sum(), 1))
        mae_gain = np.array([mae(eb, i) - mae(ea, i) for i in boot])
        ls_gain = np.array([ls(la, i) - ls(lb, i) for i in boot])
        pit_a, pit_b = g["pit"].to_numpy(), g["pit_b"].to_numpy()
        return {
            "n": g.height, "mae": [mae(ea), mae(eb)], "mae_gain": mae(eb) - mae(ea),
            "mae_gain_90": np.percentile(mae_gain, [5, 95]).round(4).tolist(),
            "log_score": [ls(la), ls(lb)], "log_score_gain": ls(la) - ls(lb),
            "log_score_gain_90": np.percentile(ls_gain, [5, 95]).round(4).tolist(),
            "cover90": [float((np.abs(pit_a - 0.5) <= 0.45).mean()), float((np.abs(pit_b - 0.5) <= 0.45).mean())],
            "cover50": [float((np.abs(pit_a - 0.5) <= 0.25).mean()), float((np.abs(pit_b - 0.5) <= 0.25).mean())],
        }

    out = {"total": summary(j.filter(pl.col("horizon") == -1))} if total.any() else {}
    for h in range(HORIZON + 1):
        out[f"season+{h}"] = summary(j.filter(pl.col("horizon") == h))
    seasons = j.filter(pl.col("horizon") >= 0)
    for st in ("0", "1-3", "4-8", "9-17", "18+"):
        out[f"stage {st}"] = summary(seasons.filter(pl.col("stage") == st))
        if total.any():
            out[f"total, stage {st}"] = summary(j.filter((pl.col("horizon") == -1) & (pl.col("stage") == st)))
    wts = np.array([DISCOUNT**h for h in range(HORIZON + 1)])
    out["discounted"] = {
        k: float(sum(wt * out[f"season+{h}"][k] for h, wt in enumerate(wts)) / wts.sum())
        for k in ("mae_gain", "log_score_gain")
    }
    return out


def table(result: dict, a: str, b: str) -> str:
    lines = [f"{a} vs {b} (positive = {a} better)",
             f"{'group':18} {'n':>6} {'MAE gain':>24} {'log score gain':>24} {'90% cover':>11} {'50% cover':>11}"]
    for k, r in result.items():
        if k == "discounted":
            continue
        lines.append(
            f"{k:18} {r['n']:6d} {r['mae_gain']:+.3f} ({r['mae_gain_90'][0]:+.3f},{r['mae_gain_90'][1]:+.3f}) "
            f"{r['log_score_gain']:+.3f} ({r['log_score_gain_90'][0]:+.3f},{r['log_score_gain_90'][1]:+.3f}) "
            f"  {r['cover90'][0]:.2f}/{r['cover90'][1]:.2f}   {r['cover50'][0]:.2f}/{r['cover50'][1]:.2f}"
        )
    dsc = result["discounted"]
    lines.append(f"discounted per-season: MAE gain {dsc['mae_gain']:+.3f}, log score gain {dsc['log_score_gain']:+.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cmd = sys.argv[1]
    period = sys.argv[4] if cmd == "compare" and len(sys.argv) > 4 else (sys.argv[3] if cmd == "run" and len(sys.argv) > 3 else "dev")
    if cmd == "fold":
        print(run_fold(sys.argv[2], sys.argv[3]))
    elif cmd == "run":
        print(history_baseline() if sys.argv[2] == "history" else run(sys.argv[2], period))
    elif cmd == "compare":
        res = compare(sys.argv[2], sys.argv[3], period)
        print(table(res, sys.argv[2], sys.argv[3]))
        (root("", period) / f"compare_{sys.argv[2]}_vs_{sys.argv[3]}.json").write_text(json.dumps(res, indent=2))
