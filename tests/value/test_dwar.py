from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import xarray as xr

from dwar.config import LeagueFormat, ValueConfig
from dwar.features.player_tables import PlayerTables
from dwar.model.fit import FitResult
from dwar.value.availability import AvailabilityDraws
from dwar.value.dwar import OUTPUT_COLUMNS, SeasonClock, ValueInputs, dwar_table, position_dwar, season_clock
from dwar.value.wins import wins_per_game

from ..model.simulate import simulate
from .test_projection import draws as const_draws


def schedule(season_days: dict[int, list[date]]) -> pl.DataFrame:
    return pl.DataFrame([
        {"season": s, "gameday": d, "home_team": "AAA", "away_team": "BBB"}
        for s, days in season_days.items() for d in days
    ])


def test_season_clock_mid_season_counts_remaining_team_games():
    sched = schedule({2025: [date(2025, 9, 7), date(2025, 12, 28)], 2026: [date(2026, 9, 6), date(2026, 10, 4), date(2026, 11, 1)]})
    clock = season_clock(sched, date(2026, 10, 1))
    assert (clock.current, clock.complete, clock.games) == (2026, (2025,), 2)
    assert clock.remaining == {"AAA": 2, "BBB": 2}


def test_season_clock_offseason_before_schedule_is_a_full_season():
    sched = schedule({2025: [date(2025, 9, 7), date(2025, 12, 28)]})
    clock = season_clock(sched, date(2026, 3, 1))
    assert (clock.current, clock.remaining, clock.remaining_default) == (2026, {}, 2)


def certain(n: int) -> np.ndarray:
    return np.tile([50.0, 0.0, 0.0, 0.0], (n, 1))  # logit 50: probability 1


def test_one_player_by_hand():
    n = 20
    clock = SeasonClock(current=2026, complete=(2025,), games=17, remaining={"AAA": 10}, remaining_default=10)
    inputs = ValueInputs(
        clock=clock,
        draws={"WR": const_draws(n, [15.0])},
        replacement={"WR": np.full(n, 10.0)},
        sigma=25.0,
        availability=AvailabilityDraws({"WR": certain(n)}, {"WR": 1.0}, {"WR": certain(n)}, 17),
    )
    r = SimpleNamespace(data=SimpleNamespace(
        ps_keys=pl.DataFrame({"player_id": ["P"], "season": [2026], "games_played": [7]}),
        ps_age_c=np.array([0.0]),
    ))
    tables = SimpleNamespace(player_static=pl.DataFrame(
        {"player_id": ["P"], "name": ["Pat"], "team": ["AAA"], "age_at_as_of": [26.1]}
    ))
    fmt = LeagueFormat(name="t", scoring="ppr", teams=2, lineup={"WR": 1}, discount=0.5)
    cfg = ValueConfig(draws=n, horizon_seasons=2, replacement_seasons=1, pool_min_games=1)
    players, d = position_dwar("WR", r, inputs, tables, fmt, cfg, np.random.default_rng(0))
    w = wins_per_game(5.0, 25.0)
    np.testing.assert_allclose(d[:, 0], 10 * w + 0.5 * 17 * w + 0.25 * 17 * w, rtol=1e-5)
    assert players["name"].to_list() == ["Pat"]


def test_below_replacement_is_worth_zero_not_negative():
    n = 10
    clock = SeasonClock(current=2026, complete=(2025,), games=17, remaining={}, remaining_default=17)
    inputs = ValueInputs(clock, {"WR": const_draws(n, [8.0])}, {"WR": np.full(n, 10.0)}, 25.0,
                         AvailabilityDraws({"WR": certain(n)}, {"WR": 1.0}, {"WR": certain(n)}, 17))
    r = SimpleNamespace(data=SimpleNamespace(
        ps_keys=pl.DataFrame({"player_id": ["P"], "season": [2025], "games_played": [17]}), ps_age_c=np.array([0.0]),
    ))
    tables = SimpleNamespace(player_static=pl.DataFrame({"player_id": ["P"], "name": ["P"], "team": ["X"], "age_at_as_of": [26.0]}))
    fmt = LeagueFormat(name="t", scoring="ppr", teams=2, lineup={"WR": 1})
    cfg = ValueConfig(draws=n, horizon_seasons=3, replacement_seasons=1, pool_min_games=1)
    _, d = position_dwar("WR", r, inputs, tables, fmt, cfg, np.random.default_rng(0))
    np.testing.assert_array_equal(d, 0.0)


def test_current_injury_cuts_only_this_season():
    from dwar.features.injuries import GROUPS
    from dwar.value.dwar import InjuryInputs

    n = 20
    clock = SeasonClock(current=2026, complete=(2025,), games=17, remaining={"AAA": 10}, remaining_default=10)
    games = np.tile([50.0, 0.0, 0.0, 0.0, 0.0, 0.0], (n, 1))  # certain, with two injury terms
    av = AvailabilityDraws({"WR": games}, {"WR": 1.0}, {"WR": certain(n)}, 17, injury=True, injury_share={"WR": 1.0})
    seasons = pl.DataFrame({"player_id": ["P"], "season": [2026], "team_games": [7], "missed": [5]}).with_columns(
        **{f"missed_{g}": pl.lit(5 if g == "knee" else 0) for g in GROUPS})
    status = pl.DataFrame({"player_id": ["P"], "injured": [True], "reserve": [True], "streak": [5]})
    injury = InjuryInputs(seasons, status, {("reserve_4plus", 2): 0.25})
    inputs = ValueInputs(clock, {"WR": const_draws(n, [15.0])}, {"WR": np.full(n, 10.0)}, 25.0, av, injury=injury)
    r = SimpleNamespace(data=SimpleNamespace(
        ps_keys=pl.DataFrame({"player_id": ["P"], "season": [2026], "games_played": [2]}), ps_age_c=np.array([0.0]),
    ))
    tables = SimpleNamespace(player_static=pl.DataFrame(
        {"player_id": ["P"], "name": ["Pat"], "team": ["AAA"], "age_at_as_of": [26.1]}))
    fmt = LeagueFormat(name="t", scoring="ppr", teams=2, lineup={"WR": 1}, discount=0.5)
    cfg = ValueConfig(draws=n, horizon_seasons=1, replacement_seasons=1, pool_min_games=1)
    _, d = position_dwar("WR", r, inputs, tables, fmt, cfg, np.random.default_rng(0))
    w = wins_per_game(5.0, 25.0)
    # On IR for 5 weeks with 10 left: a quarter of the remaining games; next season untouched.
    np.testing.assert_allclose(d[:, 0], 0.25 * 10 * w + 0.5 * 17 * w, rtol=1e-5)


def fake_fit(sim, position: str, rng: np.random.Generator, n_draws: int = 60) -> FitResult:
    """A FitResult whose posterior draws scatter around the simulated truth,
    so the value layer can run end to end without sampling."""
    d = sim.data
    talent = sim.talent[None, None, :] + rng.normal(0, 1.0, (2, n_draws, d.n_ps))
    scalar = lambda v: (("chain", "draw"), np.full((2, n_draws), v))
    posterior = xr.Dataset({
        "talent": (("chain", "draw", "player_season"), talent),
        "beta1": scalar(0.1), "beta2": scalar(-0.05), "tau": scalar(1.5),
        "sigma": scalar(5.0), "nu": scalar(5.0),
    })
    summary = d.ps_keys.with_columns(talent_mean=pl.Series(talent.mean(axis=(0, 1))))
    return FitResult(data=d, posterior=xr.DataTree.from_dict({"posterior": posterior}), diagnostics=None, talent=summary)


def league(sims: dict[str, object]) -> tuple[PlayerTables, pl.DataFrame]:
    weeks = pl.concat([s.tables.player_weeks.with_columns(position=pl.lit(p)) for p, s in sims.items()])
    ages = pl.concat([s.tables.player_seasons for s in sims.values()])
    seasons = (
        weeks.group_by("player_id", "season", "position")
        .agg(games_played=pl.len(), fpts_per_game=pl.col("fpts").mean())
        .join(ages, on=["player_id", "season"])
    )
    static = pl.concat([
        s.tables.player_static.with_columns(name="player_id", team=pl.lit("AAA"), age_at_as_of=pl.lit(27.0))
        for s in sims.values()
    ])
    last = int(seasons["season"].max())
    days = {s: [date(s, 9, 10), date(s, 12, 20)] for s in range(2006, last)} | {last: [date(last, 9, 10), date(last, 12, 20)]}
    as_of = date(last, 10, 1)
    tables = PlayerTables(as_of=as_of, player_weeks=weeks, player_seasons=seasons, player_static=static)
    return tables, schedule(days)


def relabel(sim, prefix: str):
    rename = lambda df: df.with_columns(pl.col("player_id").str.replace("SIM", prefix))
    tables = replace(sim.tables, player_weeks=rename(sim.tables.player_weeks),
                     player_seasons=rename(sim.tables.player_seasons), player_static=rename(sim.tables.player_static))
    data = replace(sim.data, ps_keys=rename(sim.data.ps_keys), player_ids=tuple(p.replace("SIM", prefix) for p in sim.data.player_ids))
    return replace(sim, tables=tables, data=data)


@pytest.fixture(scope="module")
def end_to_end():
    rng = np.random.default_rng(5)
    sims = {"WR": simulate(n_players=120, seed=7, likelihood="studentt"),
            "RB": relabel(simulate(n_players=80, seed=8, likelihood="studentt"), "RBX")}
    fits = {p: fake_fit(s, p, rng) for p, s in sims.items()}
    tables, sched = league(sims)
    fmt = LeagueFormat(name="t", scoring="ppr", teams=4, lineup={"RB": 1, "WR": 2, "FLEX": 1})
    cfg = ValueConfig(draws=50, horizon_seasons=5, replacement_seasons=3, pool_min_games=4)
    return fits, tables, sched, fmt, cfg


def test_end_to_end_table(end_to_end):
    fits, tables, sched, fmt, cfg = end_to_end
    table, summary = dwar_table(fits, tables, sched, fmt, cfg, "studentt", seed=1)
    assert table.columns == list(OUTPUT_COLUMNS)
    assert table.height > 0 and set(table["position"]) <= {"WR", "RB"}
    assert table["player_id"].is_unique().all()
    q = table.select("dwar_p05", "dwar_p25", "dwar_p50", "dwar_p75", "dwar_p95").to_numpy()
    assert (np.diff(q, axis=1) >= 0).all() and (q >= 0).all()
    assert summary["rookie_draft_picks"] == "unavailable in v1"
    assert summary["seasons_valued"][0] == summary["current_season"] and len(summary["seasons_valued"]) == 6
    again, _ = dwar_table(fits, tables, sched, fmt, cfg, "studentt", seed=1)
    assert table.equals(again)  # fixed seed, same table


def test_short_games_lower_value(end_to_end):
    fits, tables, sched, fmt, cfg = end_to_end
    base, _ = dwar_table(fits, tables, sched, fmt, cfg, "studentt", seed=3)
    weeks = tables.player_weeks.with_columns(plays=pl.when(pl.col("fpts") < 5).then(0).otherwise(40))
    t = PlayerTables(tables.as_of, weeks, tables.player_seasons, tables.player_static)
    short, _ = dwar_table(fits, t, sched, fmt, cfg, "studentt", seed=3, min_plays={"WR": 15})
    joined = base.join(short, on="player_id", suffix="_short")
    wr = joined.filter(pl.col("position") == "WR")
    assert (wr["dwar_mean_short"] <= wr["dwar_mean"] + 1e-9).all() and (wr["dwar_mean_short"] < wr["dwar_mean"]).any()
    rb = joined.filter(pl.col("position") == "RB")
    np.testing.assert_allclose(rb["dwar_mean_short"], rb["dwar_mean"])


def test_out_for_season_is_point_in_time():
    from datetime import date
    from dwar.config import load_out_for_season
    assert "00-0040130" in load_out_for_season(2026, date(2026, 11, 7))
    assert "00-0040130" not in load_out_for_season(2026, date(2026, 11, 6))  # before it was known
    assert "00-0040130" not in load_out_for_season(2027, date(2026, 11, 7))  # only that season


def test_out_weeks_are_separate_and_point_in_time():
    from datetime import date
    from dwar.config import load_out_for_season, load_out_weeks
    weeks = load_out_weeks(2026, date(2026, 12, 1))
    assert weeks["00-0040126"] == (13, 14, 15)                       # Loveland: weeks only
    assert "00-0040126" not in load_out_for_season(2026, date(2026, 12, 1))
    assert "00-0040126" not in load_out_weeks(2026, date(2026, 11, 30))  # before it was known
    assert load_out_weeks(2026, date(2026, 12, 1))["00-0037834"] == ()  # Purdy: back, misses nothing


def test_out_games_left_counts_team_games_in_those_weeks():
    from datetime import date
    from dwar.value.dwar import out_games_left
    sched = pl.DataFrame({
        "season": [2026] * 4, "week": [12, 13, 14, 15],
        "gameday": [date(2026, 11, 29), date(2026, 12, 6), date(2026, 12, 13), date(2026, 12, 20)],
        "home_team": ["CHI", "CHI", "DAL", "CHI"], "away_team": ["GB", "DET", "NYG", "MIN"],
    })
    got = out_games_left({"a": (12, 13, 14, 15), "b": (14,), "c": (13,)}, sched, 2026, date(2026, 12, 1),
                         {"a": "CHI", "b": "CHI", "c": None})
    assert got == {"a": 2, "b": 0, "c": 0}
    assert out_games_left({"d": ()}, sched, 2026, date(2026, 12, 1), {"d": "CHI"}) == {"d": 0}   # week 12 played already, CHI bye in 14, unknown team


def test_hurt_starter_keeps_qb1_role_for_next_season():
    """The latest depth chart lists a hurt starter's backup as QB1; the
    starter keeps the role he had this preseason (Hurts, 2026-11-13)."""
    from types import SimpleNamespace

    from dwar.value.dwar import _next_roles

    roles = pl.DataFrame({
        "player_id": ["H", "H", "B", "B", "F", "F"], "season": [2026, 2027] * 3, "role": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    })
    cov = SimpleNamespace(roles=lambda factor: roles)
    status = pl.DataFrame({"player_id": ["H", "F"], "injured": [True, True], "reserve": [True, False], "streak": [3, 1]})
    inputs = SimpleNamespace(
        situation={"QB": cov}, short={"QB": SimpleNamespace(role_base={0.0: 0.4, 1.0: 0.02})},
        injury=SimpleNamespace(status=status), clock=SimpleNamespace(current=2026),
    )
    latest = pl.DataFrame({"player_id": ["H", "B", "F"], "season": [2026, 2026, 2026]})
    # H hurt starter keeps QB1; B (his backup) keeps the listed QB1; F was a backup before he got hurt.
    assert _next_roles("QB", inputs, latest) == [1.0, 1.0, 0.0]
