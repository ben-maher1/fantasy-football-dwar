import numpy as np
import polars as pl

from dwar.features.team_change import move_design, moved_flags, preseason_teams


def test_preseason_teams_week1_then_fallback():
    rw = pl.DataFrame({
        "season": [2020, 2020, 2020, 2020], "week": [1, 2, 2, 5], "game_type": ["REG"] * 4,
        "status": ["ACT", "ACT", "ACT", "ACT"], "gsis_id": ["a", "a", "b", "c"], "team": ["KC", "DEN", "OAK", "NE"],
    })
    t = preseason_teams(rw).sort("player_id")
    assert t["player_id"].to_list() == ["a", "b"]          # c only after week 3: unknown
    assert t["team"].to_list() == ["KC", "LV"]             # week 1 wins; franchise names


def test_moved_flags_against_previous_row():
    keys = pl.DataFrame({"player_id": ["a", "a", "a", "b"], "season": [2018, 2019, 2021, 2019]})
    ps = pl.DataFrame({"player_id": ["a", "a", "a", "b"], "season": [2018, 2019, 2021, 2019],
                       "team_last": ["KC", "DEN", "DEN", "NE"]})
    teams = pl.DataFrame({"player_id": ["a", "a", "a", "b"], "season": [2018, 2019, 2021, 2019],
                          "team": ["KC", "DEN", "DEN", "NYJ"]}).with_columns(pl.col("season").cast(pl.Int32))
    # a: 2019 moved KC->DEN; 2021 (gap) still DEN; b: first row never counts
    assert moved_flags(keys, ps, teams).tolist() == [0.0, 1.0, 0.0, 0.0]


def test_move_design_is_cumulative_and_lasting():
    ps_player = np.array([0, 0, 0, 1])
    age_c = np.array([1.0, 2.0, 3.0, 0.0])  # age - 26
    moved = np.array([0.0, 1.0, 0.0, 0.0])
    x = move_design(ps_player, age_c, moved)
    assert x[:, 0].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert np.allclose(x[:, 1], [0.0, 2 / 3, 2 / 3, 0.0])
