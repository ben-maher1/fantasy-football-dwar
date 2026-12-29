"""asset_values can leave the first seasons out of the total (ben, 2026-12-29)."""
from types import SimpleNamespace

import numpy as np

from dwar.value.league_odds import Asset, asset_values


def test_skip_drops_first_season_and_reweights() -> None:
    delta = np.zeros((4, 3, 1), np.int8)
    delta[:, 0, 0] = 1   # 2026: +100 title points
    delta[:2, 1, 0] = 1  # 2027: +50
    delta[:1, 2, 0] = 1  # 2028: +25
    ctx = SimpleNamespace(player_id=["p1"], position=np.array(["WR"]), season0=2026)
    lg = SimpleNamespace(roster=np.array([0]), owners=["me"])
    a = [Asset("player", 0, 0, "remove")]
    full = asset_values(delta, a, ctx, lg, discount=0.5)
    later = asset_values(delta, a, ctx, lg, discount=0.5, skip=1)
    assert np.isclose(full["value"][0], 100 + 0.5 * 50 + 0.25 * 25)
    assert np.isclose(later["value"][0], 50 + 0.5 * 25)
    assert np.isclose(later["v2026"][0], 100)   # per-season columns unchanged
