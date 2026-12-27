"""Offseason team changes (ben, 2026-12-27; plan "test a changed-teams term
in DWAR", reports/team_change).

A player has moved into season s when his team on the week 1 roster of s is
not the team he last played for in his previous season. Week 1 rosters are
knowable the day before week 1; a player missing from week 1 rows (roster
data gaps) takes his earliest team in weeks 2-3. Rows exist from 2002.

`move_design` turns moves into lasting talent terms: a player's count of
moves so far, and the sum of (age - 26) / 3 at each move, so a move's step
can depend on age. Only moves after the player's first season in the fit
window count (that season's level is the prior's).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from dwar.features.situation import franchise

# On a team: any list except practice squad and cuts.
TEAM_STATUSES = ("ACT", "INA", "RES", "PUP", "NON", "SUS", "EXE")
AGE_SCALE = 3.0


def preseason_teams(rosters_weekly: pl.DataFrame) -> pl.DataFrame:
    """player_id, season, team: the team on the week 1 roster (else weeks 2-3)."""
    return (
        rosters_weekly.filter(
            (pl.col("game_type") == "REG") & (pl.col("week") <= 3) & pl.col("status").is_in(TEAM_STATUSES)
            & pl.col("gsis_id").is_not_null()
        )
        .sort("week")
        .select(pl.col("season").cast(pl.Int32), player_id="gsis_id", team=franchise("team"))
        .unique(["player_id", "season"], keep="first", maintain_order=True)
    )


def moved_flags(ps_keys: pl.DataFrame, player_seasons: pl.DataFrame, teams: pl.DataFrame) -> np.ndarray:
    """1.0 where a player-season (ps_keys rows: player_id, season, sorted by
    player then season) is the first with a new team, relative to the
    player's previous row; 0.0 otherwise or when unknown."""
    last = player_seasons.select("player_id", pl.col("season").cast(pl.Int32), last_team=franchise("team_last"))
    k = (
        ps_keys.select("player_id", pl.col("season").cast(pl.Int32)).with_row_index("row")
        .with_columns(prev=pl.col("season").shift(1).over("player_id"))
        .join(last.rename({"season": "prev"}), on=["player_id", "prev"], how="left")
        .join(teams, on=["player_id", "season"], how="left")
        .sort("row")
    )
    moved = k["prev"].is_not_null() & k["team"].is_not_null() & k["last_team"].is_not_null() & (k["team"] != k["last_team"])
    return moved.fill_null(False).to_numpy().astype(float)


def move_design(ps_player: np.ndarray, ps_age_c: np.ndarray, moved: np.ndarray, age_center_offset: float = 0.0) -> np.ndarray:
    """(n_ps, 2): cumulative moves, and cumulative (age - 26) / 3 at each
    move, through each player-season. `ps_age_c` is age minus the model's
    AGE_CENTER; `age_center_offset` = AGE_CENTER - 26 (0 now)."""
    a = (np.asarray(ps_age_c, float) + age_center_offset) / AGE_SCALE
    cols = np.column_stack([moved, moved * a])
    out = np.zeros_like(cols)
    for p in np.unique(ps_player):
        i = np.flatnonzero(ps_player == p)
        out[i] = np.cumsum(cols[i], axis=0)
    return out
