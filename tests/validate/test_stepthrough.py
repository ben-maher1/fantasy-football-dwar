"""The step-through filter: calibrated when the settings are the truth, and
point in time (a forecast never changes when later games change)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dwar.features.player_tables import PlayerTables
from dwar.model.data import build_model_data
from dwar.model.talent import feature_center
from dwar.validate.stepthrough import HORIZON, Settings, step_through

from ..model.simulate import (
    FIRST_SEASON,
    GAME_TRUTH,
    LATENT_TRUTH,
    LIKELIHOOD_TRUTH,
    TRUE_GAMMA,
    simulate,
)

S = 20  # settings "draws": the truth repeated


def true_settings(d, game_steps: bool) -> Settings:
    t, lk = LATENT_TRUTH["sqrt"], LIKELIHOOD_TRUTH["sqrt_hurdle"]
    one = np.ones(S)
    gamma = np.array([[TRUE_GAMMA["sqrt"].get(n, 0.0) for n in d.prospect_x_names]] * S)
    g = GAME_TRUTH if game_steps else {"sigma_game": 0.0, "lam_game": 0.0}
    return Settings(
        likelihood="sqrt_hurdle", **{k: v * one for k, v in t.items()}, **{k: v * one for k, v in lk.items()},
        zero_value=d.zero_week_mean, gamma=gamma, alpha_round1=0 * one, round1_fit=np.zeros(3),
        growth=np.zeros((S, 2)), growth_pick=np.zeros((S, 2)),
        sigma_game=g["sigma_game"] * one, lam_game=g["lam_game"] * one, prospect_names=d.prospect_x_names,
    )


@pytest.fixture(scope="module")
def sim():
    return simulate(n_players=120, game_steps=True, seed=3)


def test_calibrated_with_true_settings(sim):
    """With the generating settings, the 90% and 50% ranges cover about 90%
    and 50% of outcomes, for the rest of a season and the next."""
    out = step_through(true_settings(sim.data, True), sim.data, (2014, 2015, 2016), 2025, seed=1, m=30, r=300)
    assert set(out["horizon"].unique()) <= set(range(-1, HORIZON + 1))
    for h in (0, 1):
        pit = out.filter(pl.col("horizon") == h)["pit"].to_numpy()
        assert len(pit) > 200
        assert 0.84 <= (np.abs(pit - 0.5) <= 0.45).mean() <= 0.96, h
        assert 0.42 <= (np.abs(pit - 0.5) <= 0.25).mean() <= 0.58, h


def test_no_lookahead(sim):
    """Changing a player's last season changes no forecast made before it."""
    tables = sim.tables
    last = tables.player_weeks.group_by("player_id").agg(pl.col("season").max().alias("last"))
    changed = tables.player_weeks.join(last, on="player_id").with_columns(
        fpts=pl.when(pl.col("season") == pl.col("last")).then(pl.col("fpts") * 3 + 5).otherwise("fpts")
    ).drop("last")
    t2 = PlayerTables(as_of=tables.as_of, player_weeks=changed, player_seasons=tables.player_seasons,
                      player_static=tables.player_static)
    d2 = build_model_data(t2, first_season=FIRST_SEASON, unplayed_rookies=False)
    s = true_settings(sim.data, True)
    a = step_through(s, sim.data, (2013, 2014), 2025, seed=5, m=10, r=50)
    b = step_through(s, d2, (2013, 2014), 2025, seed=5, m=10, r=50)
    keys = ["player_id", "season", "games_before", "horizon"]
    lasts = last.rename({"last": "last_season"})
    j = a.join(b, on=keys, suffix="_b").join(lasts, on="player_id")
    before = j.filter(pl.col("season") < pl.col("last_season"))
    assert before.height > 100
    assert np.allclose(before["pred_mean"].to_numpy(), before["pred_mean_b"].to_numpy())


def test_early_noise_flattens_early_games_only(sim):
    from dataclasses import replace

    from dwar.validate.stepthrough import _loglik

    s = replace(true_settings(sim.data, False), lam_noise=np.full(S, 1.0))
    base = true_settings(sim.data, False)
    draw = np.zeros(2, dtype=int)
    latent = np.array([2.0, 4.0])   # a particle near the week's points and one far off
    def spread(st, cg):
        ll = _loglik(st, latent, 4.0, draw, cg)
        return ll[0] - ll[1]
    # A first game separates near from far particles less than a veteran game does.
    assert spread(s, 0.0) < spread(base, 0.0)
    assert spread(s, 200.0) == pytest.approx(spread(base, 200.0), rel=1e-6)


def test_rookie_t_gives_rookie_starts_heavier_tails(sim):
    """rookie_t (ben, 2026-11-28): a rookie's starting particles are Student-t
    around his draft-slot mean, with more far-out starts than the Normal at
    the same scale; veterans' starts are unchanged."""
    from dataclasses import replace

    from dwar.validate.stepthrough import Filter, players

    base = true_settings(sim.data, False)
    heavy = replace(base, nu_rookie=np.full(S, 3.0))
    rookie = next(p for p in players(sim.data) if not p.pre_window)
    a = Filter(base, rookie, 2000, np.random.default_rng(0)).x
    b = Filter(heavy, rookie, 2000, np.random.default_rng(0)).x
    za, zb = (a - np.median(a)) / base.sigma_rookie[0], (b - np.median(b)) / base.sigma_rookie[0]
    assert (np.abs(zb) > 3).mean() > 3 * (np.abs(za) > 3).mean()
    vets = [p for p in players(sim.data) if p.pre_window]
    if vets:
        assert np.allclose(Filter(base, vets[0], 50, np.random.default_rng(1)).x,
                           Filter(heavy, vets[0], 50, np.random.default_rng(1)).x)


def test_player_spread_filter_calibrated():
    """With per-player spreads in the data and the true tau_spread, the
    filter's 90% / 50% ranges still cover about 90% / 50%."""
    from dataclasses import replace

    sim2 = simulate(n_players=120, game_steps=True, seed=5, spread=0.3)
    s = replace(true_settings(sim2.data, True), tau_spread=np.full(S, 0.3))
    out = step_through(s, sim2.data, (2014, 2015, 2016), 2025, seed=1, m=30, r=300)
    for h in (0, 1):
        pit = out.filter(pl.col("horizon") == h)["pit"].to_numpy()
        assert 0.84 <= (np.abs(pit - 0.5) <= 0.45).mean() <= 0.96, h
        assert 0.42 <= (np.abs(pit - 0.5) <= 0.25).mean() <= 0.58, h


def _feat_settings(d, coefs=(1.0, 0.5, 2.0)):
    from dataclasses import replace

    return replace(true_settings(d, True), feat_names=("big", "big_rookie", "air"),
                   feat_drift=np.tile(np.asarray(coefs, float), (S, 1)),
                   feat_center=feature_center(d))


def _with_air(tables, seed=0):
    w = tables.player_weeks
    air = np.random.default_rng(seed).uniform(0.0, 0.4, w.height)
    return PlayerTables(as_of=tables.as_of, player_weeks=w.with_columns(air_yards_share=pl.Series(air)),
                        player_seasons=tables.player_seasons, player_static=tables.player_static)


def test_feat_drift_no_lookahead(sim):
    """Big-week / air-yards drift (plan "big weeks"): turning each player's
    final game into a big week with a high air-yards share changes no
    forecast made before that game, this season's or later ones'."""
    t = _with_air(sim.tables)
    d = build_model_data(t, first_season=FIRST_SEASON, unplayed_rookies=False)
    assert np.nanmax(d.ps_air) > 0 and d.ps_big.max() > 0
    w = t.player_weeks.sort("player_id", "season", "week").with_row_index("_r")
    last_row = w.group_by("player_id").agg(pl.col("_r").max())["_r"].implode()
    changed = w.with_columns(
        fpts=pl.when(pl.col("_r").is_in(last_row)).then(pl.col("fpts") + 30).otherwise("fpts"),
        air_yards_share=pl.when(pl.col("_r").is_in(last_row)).then(0.9).otherwise("air_yards_share"),
    ).drop("_r")
    t2 = PlayerTables(as_of=t.as_of, player_weeks=changed, player_seasons=t.player_seasons,
                      player_static=t.player_static)
    d2 = build_model_data(t2, first_season=FIRST_SEASON, unplayed_rookies=False)
    s = _feat_settings(d)
    a = step_through(s, d, (2013, 2014), 2025, seed=5, m=10, r=50)
    b = step_through(s, d2, (2013, 2014), 2025, seed=5, m=10, r=50)
    keys = ["player_id", "season", "games_before", "horizon"]
    j = a.join(b, on=keys, suffix="_b")
    assert j.height == a.height > 100
    assert np.allclose(j["pred_mean"].to_numpy(), j["pred_mean_b"].to_numpy())


def test_feat_drift_moves_next_season(sim):
    """A positive big-week coefficient raises next-season forecasts for
    players whose season had more big weeks than average, and lowers them
    for those with fewer."""
    d = build_model_data(_with_air(sim.tables), first_season=FIRST_SEASON, unplayed_rookies=False)
    tests = (2013, 2014, 2015, 2016)
    on = step_through(_feat_settings(d, (1.5, 0.0, 0.0)), d, tests, 2025, seed=5, m=10, r=100)
    off = step_through(_feat_settings(d, (0.0, 0.0, 0.0)), d, tests, 2025, seed=5, m=10, r=100)
    keys = ["player_id", "season", "games_before"]
    # A season's opening forecast carries the drift out of the season before.
    j = (on.filter(pl.col("horizon") == 0).join(off.filter(pl.col("horizon") == 0), on=keys, suffix="_off")
         .filter(pl.col("games_before") == 0))
    seasons = d.ps_keys.with_columns(big=pl.Series(d.ps_big), season=pl.col("season") + 1).select("player_id", "season", "big")
    j = j.join(seasons, on=["player_id", "season"], how="left").drop_nulls("big")
    diff = j["pred_mean"].to_numpy() - j["pred_mean_off"].to_numpy()
    assert j.height > 30
    assert np.corrcoef(diff, j["big"].to_numpy() - d.ps_big.mean())[0, 1] > 0.5


def test_feat_drift_in_model(sim):
    """The fit's feat_drift term builds, with its centering saved."""
    from dwar.model.talent import build_talent_model

    d = build_model_data(_with_air(sim.tables), first_season=FIRST_SEASON, unplayed_rookies=False)
    m = build_talent_model(d, feat_drift=("big", "big_rookie", "air"))
    names = {v.name for v in m.free_RVs} | {v.name for v in m.deterministics}
    assert {"feat_drift", "feat_center"} <= names
    assert m["feat_drift"].type.shape == (3,)
