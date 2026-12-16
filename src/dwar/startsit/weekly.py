"""Point-in-time player-week table for start/sit (history test and live card).

One row per player-game (regular season), with half-PPR (or configured)
points and only what was known before kickoff:

  E            pre-game expectation from the player's earlier games only:
               a per-game decayed average (0.92/game, 0.75/season back),
               shrunk toward the position mean with 4 pseudo-games. The
               history test's stand-in for the board's talent posterior
               (refitting the board for every past week is not affordable).
  season_avg   his points per game in earlier games this season (falls back
               to last season, then E)
  last3        mean of his last three games played
  dvp          opponent's points allowed to the position relative to those
               players' E, earlier games this season, shrunk to half of last
               season's value (4 pseudo-games)
  home         +0.5 home, -0.5 away, 0 neutral site
  vegas        team's implied points (closing spread/total) over its average
               in earlier games (3 pseudo-games of last season's) minus 1
  share_*      opportunity share (RB: carries + targets over the team's RB
               carries + targets; ben, 2026-12-16) and target share (WR/TE),
               over his last 3 games played (`_l3`) and earlier games this
               season (`_ssn`); `role_chg` = l3 minus season (0 when no
               earlier game this season)
  snap_chg     offensive snap share, last 3 games minus season (2013+)
  role         pre-game rank at his position on his team, among players who
               played in any of the team's previous 3 games this season:
               RB by l3 opportunity share, WR/TE by l3 target share, season
               share breaking ties. Ranked before the game, so a player who
               sits still holds his rank.
  *_out        teammate-out flags: a ranked teammate who does not play this
               game (only the inactive list is used, which is known at
               kickoff; ben checks actives himself for the live card)

Rows of QBs with under 15 plays are left out, as in the model fit.
"""

from __future__ import annotations

import numpy as np
import polars as pl

POS = ("QB", "RB", "WR", "TE")
DECAY, PRIOR_SEASON_W, K_SHRINK = 0.92, 0.75, 4.0
N0_DVP = 4.0
ROLE_WINDOW = 3


def player_games(stats: pl.DataFrame, rosters: pl.DataFrame) -> pl.DataFrame:
    """Regular-season fantasy-position games with points (`fpts` already
    computed), opportunity counts and the season's roster position."""
    ros = (rosters.select("season", pl.col("gsis_id").alias("player_id"), pl.col("position").alias("rpos"))
           .drop_nulls().unique(["season", "player_id"]))
    df = (stats.filter(pl.col("season_type") == "REG")
          .join(ros, on=["season", "player_id"], how="left")
          .with_columns(pos=pl.coalesce("rpos", "position"))
          .filter(pl.col("pos").is_in(POS))
          .with_columns(
              plays=(pl.col("attempts").fill_null(0) + pl.col("carries").fill_null(0)
                     + pl.col("sacks_suffered").fill_null(0)),
              targets=pl.col("targets").fill_null(0).cast(pl.Float64),
              carries=pl.col("carries").fill_null(0).cast(pl.Float64))
          .select("player_id", "player_display_name", "pos", "season", "week", "game_id", "team",
                  "opponent_team", "fpts", "plays", "targets", "carries"))
    return df.filter((pl.col("pos") != "QB") | (pl.col("plays") >= 15)).sort("player_id", "season", "week")


def add_expectation(df: pl.DataFrame, pos_mean: dict[str, float]) -> pl.DataFrame:
    """E and nprior from each player's earlier rows only (df sorted by
    player, season, week)."""
    pid = df["player_id"].to_numpy()
    y = df["fpts"].to_numpy().astype(float)
    ssn = df["season"].to_numpy()
    pos = df["pos"].to_numpy()
    E = np.empty(len(df))
    nprior = np.zeros(len(df), dtype=np.int64)
    bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        for i in range(a, b):
            j = np.arange(a, i)
            w = DECAY ** (i - 1 - j) * np.where(ssn[j] == ssn[i], 1.0, PRIOR_SEASON_W ** (ssn[i] - ssn[j]))
            m0 = pos_mean[pos[i]]
            E[i] = (np.sum(w * y[j]) + K_SHRINK * m0) / (np.sum(w) + K_SHRINK)
            nprior[i] = i - a
    return df.with_columns(E=pl.Series(E), nprior=pl.Series(nprior))


def add_baselines(df: pl.DataFrame) -> pl.DataFrame:
    """season_avg (earlier games this season, else last season, else E) and
    last3 (last three games played, else E)."""
    df = df.sort("player_id", "season", "week")
    df = df.with_columns(
        _cs=pl.col("fpts").cum_sum().over("player_id", "season") - pl.col("fpts"),
        _cn=pl.int_range(pl.len()).over("player_id", "season"),
        last3=pl.col("fpts").shift(1).rolling_mean(3, min_samples=1).over("player_id"))
    last = (df.group_by("player_id", "season").agg(_last=pl.col("fpts").mean())
            .with_columns(season=pl.col("season") + 1))
    df = df.join(last, on=["player_id", "season"], how="left")
    return (df.with_columns(
        season_avg=pl.when(pl.col("_cn") > 0).then(pl.col("_cs") / pl.col("_cn"))
        .otherwise(pl.coalesce("_last", "E")),
        last3=pl.coalesce("last3", "E"))
        .drop("_cs", "_cn", "_last"))


def team_sides(schedules: pl.DataFrame) -> pl.DataFrame:
    """Per team-game: home (+0.5/-0.5/0) and vegas (implied points over its
    earlier-games average, minus 1). Games without lines get null vegas."""
    sch = schedules.filter(pl.col("game_type") == "REG")
    side = pl.concat([
        sch.select("game_id", "season", "week", team=pl.col("home_team"), opponent_team=pl.col("away_team"),
                   home=pl.when(pl.col("location") == "Neutral").then(0.0).otherwise(0.5),
                   imp=(pl.col("total_line") + pl.col("spread_line")) / 2),
        sch.select("game_id", "season", "week", team=pl.col("away_team"), opponent_team=pl.col("home_team"),
                   home=pl.when(pl.col("location") == "Neutral").then(0.0).otherwise(-0.5),
                   imp=(pl.col("total_line") - pl.col("spread_line")) / 2),
    ]).sort("team", "season", "week")
    side = side.with_columns(
        cum=(pl.col("imp").fill_null(0).cum_sum().over("team", "season") - pl.col("imp").fill_null(0)),
        n=(pl.col("imp").is_not_null().cast(pl.Float64).cum_sum().over("team", "season")
           - pl.col("imp").is_not_null().cast(pl.Float64)))
    last = side.group_by("team", "season").agg(last_avg=pl.col("imp").mean()).with_columns(season=pl.col("season") + 1)
    return (side.join(last, on=["team", "season"], how="left")
            .with_columns(prior=pl.coalesce("last_avg", pl.lit(22.0)))
            .with_columns(base=(pl.col("cum") + 3 * pl.col("prior")) / (pl.col("n") + 3))
            .with_columns(vegas=pl.col("imp") / pl.col("base") - 1)
            .select("game_id", "season", "week", "team", "opponent_team", "home", "vegas", "imp"))


def dvp_table(df: pl.DataFrame) -> pl.DataFrame:
    """Defense-vs-position going into each defense-week (earlier games only),
    keyed by (opponent_team, season, week, pos). Also gives the value after
    the last game played, for the live card's next week."""
    g = (df.group_by("opponent_team", "season", "week", "pos")
         .agg(Y=pl.col("fpts").sum(), EX=pl.col("E").sum())
         .sort("opponent_team", "pos", "season", "week"))
    g = g.with_columns(
        cY=pl.col("Y").cum_sum().over("opponent_team", "pos", "season") - pl.col("Y"),
        cE=pl.col("EX").cum_sum().over("opponent_team", "pos", "season") - pl.col("EX"),
        n=pl.int_range(pl.len()).over("opponent_team", "pos", "season").cast(pl.Float64))
    full = (g.group_by("opponent_team", "pos", "season").agg(r_last=pl.col("Y").sum() / pl.col("EX").sum() - 1)
            .with_columns(season=pl.col("season") + 1))
    g = (g.join(full, on=["opponent_team", "pos", "season"], how="left")
         .with_columns(prior=0.5 * pl.col("r_last").fill_null(0.0))
         .with_columns(cur=pl.when(pl.col("cE") > 0).then(pl.col("cY") / pl.col("cE") - 1).otherwise(0.0))
         .with_columns(dvp=(pl.col("n") * pl.col("cur") + N0_DVP * pl.col("prior")) / (pl.col("n") + N0_DVP)))
    return g


def dvp_next(df: pl.DataFrame) -> pl.DataFrame:
    """Defense-vs-position after all games in `df` (for the coming week):
    one row per (opponent_team, season, pos)."""
    g = dvp_table(df)
    last = g.sort("week").group_by("opponent_team", "pos", "season").last()
    return last.with_columns(
        dvp=((pl.col("n") + 1) * ((pl.col("cY") + pl.col("Y")) / (pl.col("cE") + pl.col("EX")) - 1)
             + N0_DVP * pl.col("prior")) / (pl.col("n") + 1 + N0_DVP)
    ).select("opponent_team", "season", "pos", "dvp")


def add_matchups(df: pl.DataFrame, schedules: pl.DataFrame) -> pl.DataFrame:
    g = dvp_table(df)
    df = df.join(g.select("opponent_team", "season", "week", "pos", "dvp"),
                 on=["opponent_team", "season", "week", "pos"], how="left")
    sides = team_sides(schedules).select("game_id", "team", "home", "vegas", "imp")
    return df.join(sides, on=["game_id", "team"], how="left")


def add_shares(df: pl.DataFrame) -> pl.DataFrame:
    """Per game opportunity/target share, and pre-game l3/season averages."""
    tg = df.group_by("game_id", "team").agg(
        team_tgt=pl.col("targets").sum(),
        team_rb_opp=(pl.col("carries") + pl.col("targets")).filter(pl.col("pos") == "RB").sum())
    df = df.join(tg, on=["game_id", "team"], how="left").with_columns(
        share=pl.when(pl.col("pos") == "RB")
        .then((pl.col("carries") + pl.col("targets")) / pl.col("team_rb_opp"))
        .otherwise(pl.col("targets") / pl.col("team_tgt")).fill_nan(0.0).fill_null(0.0))
    df = df.sort("player_id", "season", "week").with_columns(
        share_l3=pl.col("share").shift(1).rolling_mean(3, min_samples=1).over("player_id", "season"),
        share_ssn=((pl.col("share").cum_sum() - pl.col("share")).over("player_id", "season")
                   / pl.int_range(pl.len()).over("player_id", "season")),
        # after this game (for ranking a player in later team games)
        post_l3=pl.col("share").rolling_mean(3, min_samples=1).over("player_id", "season"),
        post_ssn=pl.col("share").cum_sum().over("player_id", "season")
        / (pl.int_range(pl.len()).over("player_id", "season") + 1))
    return df.with_columns(
        share_ssn=pl.col("share_ssn").fill_nan(None),
        role_chg=(pl.col("share_l3") - pl.col("share_ssn")).fill_nan(None).fill_null(0.0))


def add_snaps(df: pl.DataFrame, snaps: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """snap_chg: offensive snap share, last 3 games minus earlier games this season."""
    ids = players.select(pl.col("pfr_id").alias("pfr_player_id"), pl.col("gsis_id").alias("player_id")).drop_nulls()
    s = (snaps.filter(pl.col("game_type") == "REG").join(ids, on="pfr_player_id", how="inner")
         .select("player_id", "season", "week", snap=pl.col("offense_pct").cast(pl.Float64))
         .unique(["player_id", "season", "week"]))
    df = df.join(s, on=["player_id", "season", "week"], how="left").sort("player_id", "season", "week")
    df = df.with_columns(
        _l3=pl.col("snap").shift(1).rolling_mean(3, min_samples=1).over("player_id", "season"),
        _ss=pl.col("snap").shift(1).cum_sum().over("player_id", "season")
        / pl.col("snap").shift(1).cum_count().over("player_id", "season"))
    return df.with_columns(snap_chg=(pl.col("_l3") - pl.col("_ss")).fill_nan(None).fill_null(0.0)).drop("_l3", "_ss")


def team_roles(df: pl.DataFrame, window: int = ROLE_WINDOW) -> pl.DataFrame:
    """Pre-game role ranks per team-game and position.

    Candidates: players at the position who played for the team in any of
    its previous `window` games this season. Each is ranked by his
    opportunity/target share over his last 3 games played (`post_l3` at his
    latest game before this one), season share breaking ties. Returns one
    row per (season, week, team, pos, player_id) with `role` and `played`.
    """
    tgames = (df.select("season", "team", "week").unique().sort("season", "team", "week")
              .with_columns(gidx=pl.int_range(pl.len()).over("season", "team")))
    pg = (df.select("player_id", "pos", "season", "team", "week", "post_l3", "post_ssn")
          .join(tgames, on=["season", "team", "week"]))
    cand = (tgames.join(pg.rename({"week": "pweek", "gidx": "pidx"}), on=["season", "team"])
            .filter((pl.col("pidx") < pl.col("gidx")) & (pl.col("pidx") >= pl.col("gidx") - window))
            .sort("pidx").group_by("season", "team", "week", "pos", "player_id").last())
    cand = cand.with_columns(
        role=(pl.col("post_l3") + 1e-6 * pl.col("post_ssn"))
        .rank("ordinal", descending=True).over("season", "team", "week", "pos").cast(pl.Int64))
    played = df.select("season", "team", "week", "player_id").with_columns(played=pl.lit(True))
    return (cand.select("season", "team", "week", "pos", "player_id", "role")
            .join(played, on=["season", "team", "week", "player_id"], how="left")
            .with_columns(played=pl.col("played").fill_null(False)))


OUT_FLAGS = {  # flag name -> (position of the absent teammate, his role)
    "rb1_out": ("RB", 1), "rb2_out": ("RB", 2), "wr1_out": ("WR", 1), "te1_out": ("TE", 1),
}
# teammate-out features: name -> (position of the player, his roles, flag)
OUT_FEATURES = {
    "x_rb1out_rb2": ("RB", (2,), "rb1_out"),
    "x_rb1out_rb3": ("RB", (3,), "rb1_out"),
    "x_rb2out_rb1": ("RB", (1,), "rb2_out"),
    "x_wr1out_wr": ("WR", (2, 3), "wr1_out"),
    "x_te1out_wr": ("WR", (1, 2, 3), "te1_out"),
    "x_te1out_te2": ("TE", (2,), "te1_out"),
    "x_wr1out_te1": ("TE", (1,), "wr1_out"),
}


def add_roles(df: pl.DataFrame, roles: pl.DataFrame | None = None) -> pl.DataFrame:
    """Join each playing player's pre-game role and the team's out flags,
    and build the teammate-out features (0/1)."""
    roles = roles if roles is not None else team_roles(df)
    flags = roles.group_by("season", "team", "week").agg(
        [((pl.col("pos") == p) & (pl.col("role") == r) & ~pl.col("played")).any().alias(name)
         for name, (p, r) in OUT_FLAGS.items()])
    df = (df.join(roles.select("season", "team", "week", "player_id", "role"),
                  on=["season", "team", "week", "player_id"], how="left")
          .join(flags, on=["season", "team", "week"], how="left")
          .with_columns(role=pl.col("role").fill_null(99),
                        **{n: pl.col(n).fill_null(False) for n in OUT_FLAGS}))
    return df.with_columns(**{
        name: ((pl.col("pos") == p) & pl.col("role").is_in(list(rs)) & pl.col(flag)).cast(pl.Float64)
        for name, (p, rs, flag) in OUT_FEATURES.items()})


def add_sleeper(df: pl.DataFrame, proj: pl.DataFrame, xwalk: pl.DataFrame, col: str = "pts_half_ppr") -> pl.DataFrame:
    """Sleeper's projection (`sleeper`) for each player-week, via the
    Sleeper -> gsis crosswalk."""
    p = (proj.join(xwalk.select("sleeper_id", "gsis_id").drop_nulls(), on="sleeper_id", how="inner")
         .filter(pl.col(col).is_not_null())
         .group_by("gsis_id", "season", "week").agg(sleeper=pl.col(col).max())
         .rename({"gsis_id": "player_id"}))
    return df.join(p, on=["player_id", "season", "week"], how="left")


def build(df: pl.DataFrame, schedules: pl.DataFrame, snaps: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """All features on player games (plus any not-yet-played rows for the
    coming week, flagged `pseudo`, whose own points are never used)."""
    if "pseudo" not in df.columns:
        df = df.with_columns(pseudo=pl.lit(False))
    if "active" not in df.columns:
        df = df.with_columns(active=pl.lit(True))
    pm = df.filter((pl.col("season") <= 2019) & ~pl.col("pseudo")).group_by("pos").agg(pl.col("fpts").mean())
    df = add_expectation(df.sort("player_id", "season", "week"), dict(zip(pm["pos"], pm["fpts"])))
    df = add_baselines(df)
    real = df.filter(~pl.col("pseudo"))
    g = dvp_table(real)
    nxt = dvp_next(real)
    df = df.join(g.select("opponent_team", "season", "week", "pos", "dvp"),
                 on=["opponent_team", "season", "week", "pos"], how="left")
    # a coming-week row takes the defense's value after its latest game
    df = df.join(nxt.rename({"dvp": "_dvp_next"}), on=["opponent_team", "season", "pos"], how="left").with_columns(
        dvp=pl.when(pl.col("pseudo")).then(pl.col("_dvp_next")).otherwise(pl.col("dvp"))).drop("_dvp_next")
    sides = team_sides(schedules).select("game_id", "team", "home", "vegas", "imp")
    df = df.join(sides, on=["game_id", "team"], how="left")
    df = add_shares(df)
    df = add_snaps(df, snaps, players)
    played = df.filter(~pl.col("pseudo") | pl.col("active"))
    return add_roles(df, team_roles(played))
