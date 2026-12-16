"""Lineup card helpers and the Sleeper projections table."""

from __future__ import annotations

import numpy as np

from dwar.ingest.sleeper_proj import compact
from dwar.startsit.card import best_lineup, win_max


def test_best_lineup_fills_fixed_slots_then_flex():
    pos = np.array(["QB", "QB", "RB", "RB", "RB", "WR", "WR", "TE", "TE"])
    mean = np.array([20, 18, 15, 10, 9, 14, 7, 8, 12.0])
    ok = np.array([True] * 8 + [False])            # best TE is not startable (taxi/IR)
    pick = best_lineup(mean, pos, ok, ["QB", "RB", "WR", "TE", "FLEX"])
    assert list(pick) == [0, 2, 5, 7, 3]           # FLEX takes the best RB/WR/TE left (RB 10 > RB 9 > WR 7)


def test_win_max_prefers_upside_when_behind():
    rng = np.random.default_rng(0)
    n = 20000
    safe = np.full(n, 10.0)
    boom = np.where(rng.random(n) < 0.3, 25.0, 3.0)  # mean 9.6, but more often above a high bar
    sim = np.c_[safe, boom]
    pos = np.array(["WR", "WR"]); ok = np.array([True, True])
    opp = np.full(n, 20.0)                           # need 20+ from one slot to win
    pick, p = win_max(sim, sim.mean(0), pos, ok, ["WR"], [0], opp)
    assert pick == [1] and p > 0.25


def test_compact_keeps_fantasy_positions():
    rows = [{"player_id": "1", "player": {"position": "WR", "first_name": "A", "last_name": "B"},
             "team": "SF", "opponent": "LAC", "company": "rotowire", "stats": {"pts_half_ppr": 12.5}},
            {"player_id": "2", "player": {"position": "K"}, "stats": {"pts_half_ppr": 8.0}}]
    df = compact(rows, 2026, 15)
    assert df.height == 1 and df["pts_half_ppr"][0] == 12.5 and df["name"][0] == "A B"


def _toy_model():
    par = dict(nu=5.0, sigma=1.0, h0=1.5, h1=1.0, zero_value=0.0)
    return {p: {"blend_params": par} for p in ("QB", "RB", "WR", "TE")}


def test_corr_matrix_groups_teammates_and_opponents():
    from dwar.startsit.card import CORR, corr_matrix
    pos = np.array(["QB", "WR", "QB", "RB", "TE"])
    team = np.array(["SF", "SF", "LAC", "LAC", "DAL"], dtype=object)
    opp = np.array(["LAC", "LAC", "SF", "SF", "NYG"], dtype=object)
    C = corr_matrix(pos, team, opp)
    assert abs(C[0, 1] - CORR["same QB-WR/TE"]) < 0.01      # QB and his own WR
    assert abs(C[0, 2] - CORR["opp QB-QB"]) < 0.01          # opposing QBs
    assert abs(C[1, 3] - CORR["opp RB-WR/TE"]) < 0.01       # order of positions does not matter
    assert C[0, 4] == 0 and C[4, 1] == 0                    # different games
    assert np.all(np.linalg.eigvalsh(C) > 0)


def test_copula_draws_keep_means_and_add_correlation():
    from dwar.startsit.card import draws
    mean = np.array([20.0, 12.0]); pos = np.array(["QB", "WR"])
    team = np.array(["SF", "SF"], dtype=object); opp = np.array(["LAC", "LAC"], dtype=object)
    ind = draws(mean, pos, _toy_model(), n=40000, seed=1, team=None, opp=None)
    cop = draws(mean, pos, _toy_model(), n=40000, seed=1, team=team, opp=opp)
    assert np.allclose(ind.mean(0), mean, rtol=0.03) and np.allclose(cop.mean(0), mean, rtol=0.03)
    assert abs(np.corrcoef(ind.T)[0, 1]) < 0.02
    assert np.corrcoef(cop.T)[0, 1] > 0.2                    # a stack swings together
    assert cop.sum(1).std() > ind.sum(1).std()
