"""Start/sit stage 2: real Girth lineups, 2026 weeks 1-14.

For every team-week, Sleeper records the roster, the starters and each
player's points. From the same roster, lineups are chosen by
  - Sleeper's projection (calibrated), and
  - the blend (stage 1 stand-in DWAR weekly + Sleeper, stage 1 weights),
both among players who played that week (ben checks actives himself, so
inactives are known), and scored with Sleeper's own points. The manager's
real lineup is shown too, but managers also start players who turn out
inactive, so it is not a like-for-like comparison.

Run: uv run python -m dwar.validate.startsit_stage2 STAGE1_DIR LEAGUE_ID
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from dwar.ingest import sleeper as S
from dwar.ingest.nflverse import load_raw
from dwar.startsit.card import FLEX_OK
from dwar.validate.startsit import CENTER

SEASON = 2026


def lineup_points(cands: list[tuple[str, str, float, float]], slots: list[str]) -> float:
    """cands: (id, pos, key, points). Greedy best lineup by key (fixed slots
    first, then the flex slots), scored by points."""
    used: set[str] = set()
    total = 0.0
    order = sorted(slots, key=lambda s: (s in FLEX_OK, len(FLEX_OK.get(s, ()))))
    for s in order:
        elig = FLEX_OK.get(s, (s,))
        best = max((c for c in cands if c[1] in elig and c[0] not in used), key=lambda c: c[2], default=None)
        if best is not None:
            used.add(best[0]); total += best[3]
    return total


def main() -> None:
    d1, league = Path(sys.argv[1]), sys.argv[2]
    model = json.loads((d1 / "stage1_model.json").read_text())
    wk = pl.read_parquet(d1 / "weeks.parquet").filter(pl.col("season") == SEASON)
    wk = wk.with_columns([(pl.col(c) - pl.col(c).mean().over("pos", "week")).fill_null(0.0).alias(c) for c in CENTER])
    rows = []
    for p, spec in model.items():
        d = wk.filter(pl.col("pos") == p)
        X = d.select(spec["cols"]).fill_null(0.0).to_numpy() if spec["cols"] else np.zeros((d.height, 0))
        mult = np.clip(1 + X @ np.array(spec["coef"]), 0.3, 3.0) if spec["cols"] else np.ones(d.height)
        a, b = spec["sleeper_calibration"]
        sl = a + b * d["sleeper"].to_numpy()
        dw = d["E"].to_numpy() * mult
        w = spec["blend_w_dwar"]
        blend = np.where(np.isnan(sl), dw, w * dw + (1 - w) * sl)
        rows.append(d.select("player_id", "week").with_columns(sl=pl.Series(sl), blend=pl.Series(blend)))
    proj = pl.concat(rows)
    lg = S.load(league)
    xw = S.crosswalk(lg.players, load_raw("rosters", [2025, 2026]), load_raw("players"))
    g = dict(xw.select("sleeper_id", "gsis_id").drop_nulls().iter_rows())
    slots = [s for s in lg.league["roster_positions"] if s not in ("BN", "IR", "TAXI")]
    last = int(lg.league["settings"].get("last_scored_leg") or 14)
    out = []
    for w in range(1, min(last, 14) + 1):
        pw = proj.filter(pl.col("week") == w)
        key_sl = dict(zip(pw["player_id"], pw["sl"])); key_bl = dict(zip(pw["player_id"], pw["blend"]))
        for m in lg.matchups.get(w, []):
            pts = m.get("players_points") or {}
            actual = float(sum(pts.get(s, 0.0) for s in (m.get("starters") or []) if s and s != "0"))
            cs, cb = [], []
            for sid in m.get("players") or []:
                pos = (lg.players.get(sid) or {}).get("position")
                gid = g.get(sid)
                if pos not in FLEX_OK["SUPER_FLEX"] or gid not in key_bl:  # played that week (has a row)
                    continue
                p = float(pts.get(sid, 0.0))
                s_ = key_sl.get(gid); b_ = key_bl[gid]
                cs.append((sid, pos, s_ if s_ == s_ and s_ is not None else -1.0, p))
                cb.append((sid, pos, b_, p))
            out.append(dict(week=w, roster_id=m["roster_id"], matchup_id=m.get("matchup_id"), actual=actual,
                            sleeper=lineup_points(cs, slots), blend=lineup_points(cb, slots)))
    res = pl.DataFrame(out)
    # matchups won: compare each lineup method against the opponent's actual score
    opp = res.select("week", "matchup_id", pl.col("roster_id").alias("opp_id"), pl.col("actual").alias("opp_actual"))
    res = res.join(opp, on=["week", "matchup_id"]).filter(pl.col("roster_id") != pl.col("opp_id"))
    summ = res.select(
        pl.len().alias("team_weeks"), pl.col("actual").mean(), pl.col("sleeper").mean(), pl.col("blend").mean(),
        (pl.col("blend") - pl.col("sleeper")).mean().alias("blend_minus_sleeper"),
        (pl.col("blend") - pl.col("sleeper")).std().alias("sd_diff"),
        (pl.col("actual") > pl.col("opp_actual")).sum().alias("wins_actual"),
        (pl.col("sleeper") > pl.col("opp_actual")).sum().alias("wins_sleeper_lineup"),
        (pl.col("blend") > pl.col("opp_actual")).sum().alias("wins_blend_lineup"),
        (pl.col("blend") > pl.col("sleeper")).sum().alias("blend_better"),
        (pl.col("blend") < pl.col("sleeper")).sum().alias("sleeper_better"))
    res.write_csv(d1 / f"stage2_{league}.csv")
    summ.write_csv(d1 / f"stage2_{league}_summary.csv")
    pl.Config.set_tbl_cols(20)
    print(summ)
    print(res.filter(pl.col("roster_id") == 1).select("week", "actual", "sleeper", "blend"))


if __name__ == "__main__":
    main()
