"""Simulate receivers from the talent model's own generative process, with
known parameters, packaged as step 2 `PlayerTables` so the real data path is
exercised end to end."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from dwar.config import load_model_config
from dwar.features.player_tables import PlayerTables
from dwar.model.data import ModelData, build_model_data, pick_curve, pick_quad_feature
from dwar.model.talent import (
    EARLY_GAMES,
    LIKELIHOOD_PARAMS,
    growth_design,
    link,
    scale_of,
    simulate_weeks,
    talent_from_center,
)

# Latent truth on each likelihood's latent scale (points, or sqrt(points)
# for sqrt_hurdle, log(loc) for sqrt_hurdle_log, where 3.0 is about 9 ppg). The sqrt values sit
# near the real-WR posterior medians.
LATENT_TRUTH = {
    "points": {
        "alpha0": 8.0, "alpha_pick": -2.0, "alpha_undrafted": -1.0, "sigma_rookie": 2.0,
        "mu_vet": 9.0, "sigma_vet": 3.0, "tau": 1.5, "beta1": 0.1, "beta2": -0.05,
    },
    "sqrt": {
        "alpha0": 2.6, "alpha_pick": -0.5, "alpha_undrafted": -0.2, "sigma_rookie": 0.5,
        "mu_vet": 3.0, "sigma_vet": 0.7, "tau": 0.4, "beta1": 0.03, "beta2": -0.02,
    },
    # log(loc): about the sqrt values above, relative to a loc near 3.
    "log": {
        "alpha0": 0.95, "alpha_pick": -0.17, "alpha_undrafted": -0.07, "sigma_rookie": 0.18,
        "mu_vet": 1.1, "sigma_vet": 0.25, "tau": 0.13, "beta1": 0.01, "beta2": -0.007,
    },
}
LIKELIHOOD_TRUTH = {
    "sqrt_hurdle": {"sigma": 1.0, "nu": 20.0, "h0": 2.5, "h1": 2.0},
    "sqrt_hurdle_log": {"sigma": 1.0, "nu": 20.0, "h0": 2.5, "h1": 2.0},
    "studentt": {"sigma": 5.0, "nu": 5.0},
}
# Prospect covariates: faster 40 helps; the rest have no effect.
TRUE_GAMMA = {"points": {"forty_z": -0.8}, "sqrt": {"forty_z": -0.2}, "log": {"forty_z": -0.07}}
# A season covariate's true coefficient, for the covariate-slot test.
SEASON_EFFECT = {"points": 1.5, "sqrt": 0.4, "log": 0.13}
FIRST_SEASON = 2006
# Usage and early-career truth (sqrt scale): a first-round step in the rookie
# prior, lasting growth steps in career years 2 and 3 (more for better
# picks: a negative slope on log pick), per-player efficiency, and weekly opportunity
# points observed around the opportunity part of the location.
USAGE_TRUTH = {
    "alpha_round1": 0.3, "growth": (0.25, 0.15), "growth_pick": (-0.1, -0.05),
    "sigma_eff": 0.25, "delta_x": 0.1, "sigma_x": 0.4, "nu_x": 10.0,
}
# Draft-slot curve truth (sqrt scale, simulate(curve_k=...)): the prior
# rises with the standardized curve feature, and is tighter near the top.
CURVE_TRUTH = {"alpha_pick": 0.5, "sd_curve": -0.3}

# Game-step truth (sqrt scale): talent moves after every game, more early in a career.
GAME_TRUTH = {"sigma_game": 0.06, "lam_game": 1.0}
# "form" mode: decay held at FORM_RHO (as config holds it), form SD = form_ratio * sigma.
FORM_RHO = 0.74
FORM_TRUTH = {"form_ratio": 0.45, "lam_form": 0.4}


@dataclass(frozen=True)
class Simulated:
    tables: PlayerTables
    data: ModelData
    likelihood: str
    talent: np.ndarray  # true talent (expected ppg) per player-season, aligned with data.ps_keys
    realized: dict      # sample statistics of the simulated draws (see below)
    usage: bool = False
    game_steps: bool = False
    form: bool = False
    log_spread: np.ndarray | None = None  # true log weekly-spread factor per player (spread=)

    @property
    def scale(self) -> str:
        return scale_of(self.likelihood)

    @property
    def gamma(self) -> dict[str, float]:
        return TRUE_GAMMA[self.scale]

    @property
    def truth(self) -> dict[str, float]:
        params = {k: v for k, v in LIKELIHOOD_TRUTH[self.likelihood].items() if k in LIKELIHOOD_PARAMS[self.likelihood]}
        usage = {k: v for k, v in USAGE_TRUTH.items() if isinstance(v, float)} if self.usage else {}
        games = GAME_TRUTH if self.game_steps else FORM_TRUTH if self.form else {}
        return LATENT_TRUTH[self.scale] | params | self.realized | usage | games


def _tables(players: pl.DataFrame, seasons: pl.DataFrame, weeks: pl.DataFrame) -> PlayerTables:
    return PlayerTables(
        as_of=date(2030, 1, 1),
        player_weeks=weeks.with_columns(position=pl.lit("WR")),
        player_seasons=seasons.select("player_id", "season", "age_sept1"),
        player_static=players,
    )


def simulate(
    n_players: int = 150,
    weeks_per_season: int = 12,
    seed: int = 7,
    season_effect: float | None = None,
    likelihood: str | None = None,
    range_effect: float | None = None,
    usage: bool = False,
    game_steps: bool = False,
    form: bool = False,
    curve_k: float | None = None,
    pick_quad: float | None = None,
    spread: float | None = None,
) -> Simulated:
    """`season_effect`, if given, adds one season covariate with that true
    coefficient, to test the covariate slot. `range_effect`, if given, adds
    a 0/1 flag (a third of seasons) that multiplies that season's step by
    exp(range_effect). `likelihood` defaults to the configured one. With
    `usage`, the truth adds USAGE_TRUTH (sqrt scale) and the data carry
    weekly opportunity points (`Simulated.opportunity`). With `game_steps`,
    each week's latent talent adds GAME_TRUTH per-game steps (sqrt scale);
    `talent` stays the per-season level the model reports. With `curve_k`,
    the rookie prior's draft term is CURVE_TRUTH's alpha_pick times the
    draft-slot curve feature (model/data.py pick_curve) instead of log pick,
    and its spread is sigma_rookie * exp(sd_curve * curve)."""
    likelihood = likelihood or load_model_config().likelihood
    rng = np.random.default_rng(seed)
    player_rows, season_rows = [], []
    for k in range(n_players):
        pid = f"SIM-{k:04d}"
        vet = rng.random() < 0.2
        start = int(rng.integers(2008, 2019))
        rookie_age = rng.normal(22.5, 1.0) + (rng.uniform(3, 7) if vet else 0.0)
        n_seasons = int(rng.integers(2, 7))
        drafted = rng.random() < 0.7
        season, played = start, []
        for _ in range(n_seasons):
            played.append(season)
            season += 2 if rng.random() < 0.1 else 1
        pick = int(rng.integers(1, 257)) if drafted else None
        player_rows.append({
            "player_id": pid,
            "draft_pick": pick,
            "draft_round": None if pick is None else (pick - 1) // 32 + 1,
            "draft_year": None if vet or pick is None else start,
            "position": "WR",
            "first_season": 2003 if vet else start,
            "forty": None if rng.random() < 0.2 else float(rng.normal(4.5, 0.1)),
            "ht_in": int(rng.integers(69, 77)),
            "wt": float(rng.normal(200, 12)),
        })
        for s in played:
            season_rows.append({"player_id": pid, "season": s, "age_sept1": rookie_age + (s - start)})
    players = pl.DataFrame(
        player_rows,
        schema_overrides={"draft_pick": pl.Int64, "draft_round": pl.Int64, "draft_year": pl.Int64, "forty": pl.Float64},
    )
    seasons = pl.DataFrame(season_rows)
    if season_effect is not None:
        seasons = seasons.with_columns(boost=pl.Series(rng.normal(0, 1, seasons.height)))
    if range_effect is not None:
        seasons = seasons.with_columns(moved=pl.Series((rng.random(seasons.height) < 1 / 3).astype(float)))

    # Build once with placeholder weeks to get the exact feature arrays the model sees.
    skeleton = seasons.select("player_id", "season", fpts=pl.lit(0.0))
    covs = seasons.select("player_id", "season", "boost") if season_effect is not None else None
    vols = seasons.select("player_id", "season", "moved") if range_effect is not None else None
    d0 = build_model_data(
        _tables(players, seasons, skeleton), first_season=FIRST_SEASON, season_covariates=covs,
        season_range_covariates=vols, unplayed_rookies=False,
    )

    t = LATENT_TRUTH[scale_of(likelihood)]
    gamma = np.array([TRUE_GAMMA[scale_of(likelihood)].get(n, 0.0) for n in d0.prospect_x_names])
    rookie_mean = t["alpha0"] + t["alpha_pick"] * d0.log_pick_z + t["alpha_undrafted"] * d0.undrafted + d0.prospect_x @ gamma
    rookie_sd = np.full(d0.n_players, t["sigma_rookie"])
    if curve_k is not None:
        cz = pick_curve(d0.draft_pick, curve_k, d0.draft_pick_ref)
        rookie_mean = t["alpha0"] + CURVE_TRUTH["alpha_pick"] * cz + t["alpha_undrafted"] * d0.undrafted + d0.prospect_x @ gamma
        rookie_sd = t["sigma_rookie"] * np.exp(CURVE_TRUTH["sd_curve"] * cz)
    if pick_quad is not None:  # quadratic in log pick, true coefficient `pick_quad`
        rookie_mean = rookie_mean + pick_quad * pick_quad_feature(d0.log_pick_z, d0.log_pick_z[d0.undrafted == 0], d0.undrafted)
    u = USAGE_TRUTH
    if usage:
        X = np.column_stack([np.ones(d0.n_players), d0.log_pick_z, d0.undrafted])
        r1 = d0.round1 - X @ np.linalg.lstsq(X, d0.round1, rcond=None)[0]  # as the model codes it
        rookie_mean = rookie_mean + u["alpha_round1"] * r1
    prior_mean = np.where(d0.pre_window > 0, t["mu_vet"], rookie_mean)
    prior_sd = np.where(d0.pre_window > 0, t["sigma_vet"], rookie_sd)
    age_effect = t["beta1"] * d0.ps_age_c + t["beta2"] * d0.ps_age_c**2
    z = rng.normal(size=d0.n_ps)
    steps = np.where(
        d0.ps_is_first,
        prior_mean[d0.ps_player] + prior_sd[d0.ps_player] * z - age_effect,
        t["tau"] * np.sqrt(np.maximum(d0.ps_gap, 1.0)) * z
        * (np.exp(range_effect * d0.season_vol_x[:, 0]) if range_effect is not None else 1.0),
    )
    csum = np.cumsum(steps)
    level = csum - csum[d0.ps_start] + steps[d0.ps_start]
    latent = level + age_effect
    if season_effect is not None:
        latent = latent + season_effect * d0.season_x[:, 0]
    latent_opp = latent
    if usage:
        ind, ind_pick = growth_design(d0.ps_career_year, d0.log_pick_z[d0.ps_player])
        latent = latent + ind @ np.array(u["growth"]) + ind_pick @ np.array(u["growth_pick"])
        latent_opp = latent
        latent = latent + (u["sigma_eff"] * rng.normal(size=d0.n_players))[d0.ps_player]
    center = link(latent, likelihood, lib=np)
    lk = dict(LIKELIHOOD_TRUTH[likelihood])
    log_spread = spread * rng.normal(size=d0.n_players) if spread is not None else np.zeros(d0.n_players)
    talent = talent_from_center(likelihood, center, lk | {"sigma": lk["sigma"] * np.exp(log_spread)[d0.ps_player]})

    keys = d0.ps_keys.select("player_id", "season")
    n = weeks_per_season
    week_center = np.repeat(center, n)
    if game_steps:
        g = GAME_TRUTH
        player = np.repeat(d0.ps_player, n)  # weeks in career order: players, then seasons, then weeks
        first = np.r_[True, player[1:] != player[:-1]]
        starts = np.maximum.accumulate(np.where(first, np.arange(len(player)), 0))
        career_games = np.arange(len(player)) - starts
        sd = g["sigma_game"] * np.exp(g["lam_game"] * np.exp(-career_games / EARLY_GAMES))
        step = np.where(first, 0.0, sd * rng.normal(size=len(player)))
        c = np.cumsum(step)
        week_center = link(np.repeat(latent, n) + c - c[starts], likelihood, lib=np)
    elif form:
        # Within each season, dev_j = rho * dev_(j-1) + e_j (the model's "form" mode).
        f = FORM_TRUTH
        player = np.repeat(d0.ps_player, n)
        first = np.r_[True, player[1:] != player[:-1]]
        starts = np.maximum.accumulate(np.where(first, np.arange(len(player)), 0))
        career_games = np.arange(len(player)) - starts
        sd = (f["form_ratio"] * LIKELIHOOD_TRUTH[likelihood]["sigma"] * np.sqrt(1 - FORM_RHO**2)
              * np.exp(f["lam_form"] * np.exp(-career_games / EARLY_GAMES)))
        e = sd * rng.normal(size=len(player))
        dev = np.zeros(len(player))
        for j in range(len(player)):
            dev[j] = e[j] + (FORM_RHO * dev[j - 1] if j % n else 0.0)  # resets at each season's first week
        week_center = link(np.repeat(latent, n) + dev, likelihood, lib=np)
    weeks = pl.DataFrame({
        "player_id": np.repeat(keys["player_id"].to_numpy(), n),
        "season": np.repeat(keys["season"].to_numpy(), n),
        "week": np.tile(np.arange(1, n + 1), keys.height).astype(np.int32),
        "fpts": simulate_weeks(likelihood, week_center,
                               lk | {"sigma": lk["sigma"] * np.repeat(np.exp(log_spread)[d0.ps_player], n)}, rng),
    })
    opportunity = None
    if usage:
        loc_opp = np.repeat(link(latent_opp, likelihood, lib=np), n) + u["delta_x"]
        sqrt_x = np.abs(loc_opp + u["sigma_x"] * rng.standard_t(u["nu_x"], loc_opp.shape))
        opportunity = weeks.select("player_id", pl.col("season").cast(pl.Int32), "week", xfpts=pl.Series(sqrt_x**2))
    tables = _tables(players, seasons, weeks)
    data = build_model_data(
        tables, first_season=FIRST_SEASON, season_covariates=covs, season_range_covariates=vols, opportunity=opportunity,
        unplayed_rookies=False,
    )
    # With ~50 veterans, the sample mean and sd of their starting levels can sit
    # well away from mu_vet / sigma_vet by chance; the data can only reveal the
    # realized values, so the recovery test checks against these.
    vet_first = d0.ps_is_first & (d0.pre_window[d0.ps_player] > 0)
    vet_start = (level + age_effect)[vet_first]
    realized = (
        {"mu_vet": float(vet_start.mean()), "sigma_vet": float(vet_start.std(ddof=1))}
        if len(vet_start) > 1 else {}
    )
    return Simulated(
        tables=tables, data=data, likelihood=likelihood, talent=talent, realized=realized, usage=usage,
        game_steps=game_steps, form=form, log_spread=log_spread if spread is not None else None,
    )
