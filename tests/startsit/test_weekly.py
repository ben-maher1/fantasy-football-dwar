"""Start/sit weekly table: point-in-time features and teammate-out roles."""

from __future__ import annotations

import polars as pl

from dwar.startsit import weekly as W


def _games(rows: list[tuple]) -> pl.DataFrame:
    """rows: (player, pos, week, team, fpts, carries, targets)."""
    return pl.DataFrame(
        [dict(player_id=p, player_display_name=p, pos=pos, season=2025, week=w, game_id=f"g{w}_{t}", team=t,
              opponent_team="OPP", fpts=float(f), plays=20, targets=float(tg), carries=float(c))
         for p, pos, w, t, f, c, tg in rows])


def test_expectation_uses_only_earlier_games():
    rows = [("a", "WR", w, "T", 10.0, 0, 5) for w in range(1, 6)]
    base = W.add_expectation(_games(rows).sort("player_id", "season", "week"), {"WR": 8.0})
    changed = rows[:-1] + [("a", "WR", 5, "T", 40.0, 0, 5)]   # only the last game's points change
    alt = W.add_expectation(_games(changed).sort("player_id", "season", "week"), {"WR": 8.0})
    assert base["E"].to_list() == alt["E"].to_list()
    assert base["E"][0] == 8.0 and base["nprior"].to_list() == [0, 1, 2, 3, 4]


def test_baselines_and_shares_are_pre_game():
    rows = [("a", "RB", 1, "T", 10, 10, 2), ("b", "RB", 1, "T", 4, 2, 0),
            ("a", "RB", 2, "T", 20, 10, 2), ("b", "RB", 2, "T", 6, 2, 0),
            ("a", "RB", 3, "T", 99, 0, 0), ("b", "RB", 3, "T", 1, 12, 2)]
    df = W.add_shares(W.add_baselines(W.add_expectation(_games(rows).sort("player_id", "season", "week"),
                                                         {"RB": 8.0})))
    a3 = df.filter((pl.col("player_id") == "a") & (pl.col("week") == 3)).row(0, named=True)
    assert a3["season_avg"] == 15.0 and a3["last3"] == 15.0
    assert abs(a3["share_l3"] - 12 / 14) < 1e-9          # weeks 1-2 only: (10+2)/(10+2+2)
    assert a3["role_chg"] == 0.0


def test_rb1_out_flags_rb2_and_rb3():
    # weeks 1-3: a leads, b second, c third; week 4: a sits
    rows = []
    for w in (1, 2, 3):
        rows += [("a", "RB", w, "T", 15, 15, 3), ("b", "RB", w, "T", 6, 5, 1), ("c", "RB", w, "T", 2, 2, 0)]
    rows += [("b", "RB", 4, "T", 12, 15, 3), ("c", "RB", 4, "T", 5, 5, 1)]
    df = W.add_roles(W.add_shares(W.add_baselines(W.add_expectation(
        _games(rows).sort("player_id", "season", "week"), {"RB": 8.0}))))
    w4 = {r["player_id"]: r for r in df.filter(pl.col("week") == 4).iter_rows(named=True)}
    assert w4["b"]["role"] == 2 and w4["c"]["role"] == 3      # ranked before the game, a still RB1
    assert w4["b"]["x_rb1out_rb2"] == 1.0 and w4["c"]["x_rb1out_rb3"] == 1.0
    w3 = df.filter((pl.col("week") == 3) & (pl.col("player_id") == "b")).row(0, named=True)
    assert w3["x_rb1out_rb2"] == 0.0


def test_inactive_coming_week_row_counts_as_out():
    rows = []
    for w in (1, 2):
        rows += [("a", "TE", w, "T", 10, 0, 6), ("b", "TE", w, "T", 3, 0, 2)]
    hist = _games(rows).with_columns(pseudo=pl.lit(False), active=pl.lit(True))
    nxt = _games([("a", "TE", 3, "T", 0, 0, 0), ("b", "TE", 3, "T", 0, 0, 0)]).with_columns(
        pseudo=pl.lit(True), active=pl.Series([False, True]))
    df = pl.concat([hist, nxt]).sort("player_id", "season", "week")
    df = W.add_shares(W.add_baselines(W.add_expectation(df, {"TE": 6.0})))
    played = df.filter(~pl.col("pseudo") | pl.col("active"))
    out = W.add_roles(df, W.team_roles(played))
    b3 = out.filter((pl.col("week") == 3) & (pl.col("player_id") == "b")).row(0, named=True)
    assert b3["x_te1out_te2"] == 1.0
