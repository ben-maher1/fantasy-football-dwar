"""Weekly lineup card for a Sleeper roster (start/sit plan, ben 2026-12-16).

Per player, this week's expected points are a blend of
  DWAR weekly = the board fit's expected points per game this season
                (talent with in-season form, from the league sim context)
                times the stage 1 signal multiplier (matchup, Vegas, recent
                role, teammate out; only the signals stage 1 kept), and
  Sleeper     = Sleeper's (Rotowire's) projection, put on our scale with the
                stage 1 calibration line,
with stage 1's per-position weights. The weekly spread is the sqrt-hurdle
distribution fitted to the blend on 2018-2022 (calibrated in stage 1).

Everyone on a roster is assumed active unless he is on a bye, on the out
list (config/out_for_season.yaml), or named in `inactive` (ben checks
actives himself; 2026-12-16). Teammate-out flags use `inactive` plus
Sleeper's Out/IR designations for NFL teammates.

Lineups: the highest-expected lineup, and the lineup with the best chance
to beat this week's opponent (single swaps from the first, judged on
shared simulated weeks). Draws are tied together by a Gaussian copula on
each player's percentile within his own weekly distribution (CORR, learned
on 2018-2022 starters, checked on 2023-2025; ben asked 2026-12-16): a QB
and his own WR/TE move together (+0.31), opposing QBs (+0.22), a QB and
the other side's pass catchers (+0.11); RBs lean slightly against each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm
from scipy.stats import t as student_t

from dwar.config import load_scoring
from dwar.features.scoring import fantasy_points
from dwar.ingest import sleeper as S
from dwar.ingest import sleeper_proj
from dwar.ingest.nflverse import load_raw
from dwar.model.talent import nonzero_prob
from dwar.startsit import weekly as W
from dwar.value.title import center_for

FLEX_OK = {"FLEX": ("RB", "WR", "TE"), "SUPER_FLEX": ("QB", "RB", "WR", "TE"), "WRRB_FLEX": ("RB", "WR"),
           "REC_FLEX": ("WR", "TE")}
SLEEPER_OUT = {"Out", "IR", "PUP", "Sus", "NA"}
N_DRAWS = 20000
# copula correlations by pair group (validate/startsit_corr.py, learned 2018-22;
# 2023-25 within ~0.03 of these)
CORR = {"same QB-WR/TE": 0.312, "same QB-RB": 0.056, "same RB-RB": -0.058, "same RB-WR/TE": -0.035,
        "same WR/TE-WR/TE": -0.002, "opp QB-QB": 0.224, "opp QB-WR/TE": 0.114, "opp QB-RB": -0.010,
        "opp RB-RB": -0.058, "opp RB-WR/TE": 0.027, "opp WR/TE-WR/TE": 0.047}
_G = {"QB": "QB", "RB": "RB", "WR": "WR/TE", "TE": "WR/TE"}
_ORDER = ["QB", "RB", "WR/TE"]


@dataclass
class CardInputs:
    league_id: str
    me: int                     # roster_id
    week: int
    as_of: date
    model: dict                 # stage1_model.json
    dwar_rate: dict[str, float]  # gsis -> board expected points per game this season
    inactive: tuple[str, ...] = ()   # gsis ids ben says are out this week
    scoring: str = "half_ppr"
    proj_col: str = "pts_half_ppr"
    scale: dict[str, float] | None = None   # gsis -> scoring scale (Length first downs)
    corr: dict[str, float] | None = None    # copula correlations (None = independent draws)

    def __post_init__(self) -> None:
        if self.corr is None:
            self.corr = dict(CORR)


def bracket_opponent(league_id: str, me: int, week: int, playoff_start: int) -> int | None:
    """This week's opponent from the winners bracket (None if not set yet)."""
    rnd = week - playoff_start + 1
    br = S._get(f"/league/{league_id}/winners_bracket")
    for m in br:
        if m.get("r") == rnd and me in (m.get("t1"), m.get("t2")) and m.get("p") in (None, 1):
            o = m["t2"] if m.get("t1") == me else m["t1"]
            return int(o) if o is not None else None
    return None


def week_rows(hist: pl.DataFrame, schedules: pl.DataFrame, season: int, week: int,
              extra: pl.DataFrame, inactive: set[str]) -> pl.DataFrame:
    """Not-yet-played rows for `week`: everyone with a game this season (at his
    latest team) plus `extra` (player_id, player_display_name, pos, team)."""
    cur = (hist.filter(pl.col("season") == season).sort("week")
           .group_by("player_id").agg(pl.col("player_display_name").last(), pl.col("pos").last(), pl.col("team").last()))
    rows = pl.concat([cur, extra.join(cur.select("player_id"), on="player_id", how="anti")], how="vertical_relaxed")
    sides = W.team_sides(schedules).filter((pl.col("season") == season) & (pl.col("week") == week))
    return (rows.join(sides.select("game_id", "team", "opponent_team"), on="team", how="left")
            .with_columns(season=pl.lit(season, pl.Int32), week=pl.lit(week, pl.Int32), fpts=pl.lit(0.0),
                          plays=pl.lit(99), targets=pl.lit(0.0), carries=pl.lit(0.0), pseudo=pl.lit(True),
                          active=~pl.col("player_id").is_in(list(inactive)) & pl.col("game_id").is_not_null()))


def signal_mult(rows: pl.DataFrame, model: dict) -> np.ndarray:
    """Stage 1 multiplier per row (dvp and vegas centered within position)."""
    rows = rows.with_columns([(pl.col(c) - pl.col(c).mean().over("pos")).fill_null(0.0).alias(c)
                              for c in ("dvp", "vegas")])
    m = np.ones(rows.height)
    pos = rows["pos"].to_numpy()
    for p, spec in model.items():
        k = pos == p
        if not k.any() or not spec["cols"]:
            continue
        X = rows.filter(pl.col("pos") == p).select(spec["cols"]).fill_null(0.0).to_numpy()
        m[k] = np.clip(1 + X @ np.array(spec["coef"]), 0.3, 3.0)
    return m


def pair_group(pos_a: str, pos_b: str, relation: str) -> str:
    """CORR key for two players: relation is 'same' (teammates) or 'opp'."""
    a, b = sorted((_G[pos_a], _G[pos_b]), key=_ORDER.index)
    return f"{relation} {a}-{b}"


def corr_matrix(pos: np.ndarray, team: np.ndarray, opp: np.ndarray, rho: dict[str, float] = CORR) -> np.ndarray:
    """Copula correlation matrix: teammates and players in the same game get
    their group's value, everyone else 0 (nearest valid correlation matrix)."""
    n = len(pos)
    C = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            if team[i] is None or team[j] is None or pos[i] not in _G or pos[j] not in _G:
                continue
            rel = "same" if team[i] == team[j] else "opp" if opp[i] is not None and opp[i] == team[j] else None
            if rel:
                C[i, j] = C[j, i] = rho.get(pair_group(pos[i], pos[j], rel), 0.0)
    w, V = np.linalg.eigh(C)
    C = V @ np.diag(np.clip(w, 1e-6, None)) @ V.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def draws(mean: np.ndarray, pos: np.ndarray, model: dict, n: int = N_DRAWS, seed: int = 15,
          team: np.ndarray | None = None, opp: np.ndarray | None = None,
          rho: dict[str, float] | None = CORR) -> np.ndarray:
    """(n, players) weekly points from each position's blend distribution,
    correlated through a Gaussian copula when `team`/`opp` are given (else
    independent)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, len(mean)))
    if team is not None and opp is not None and rho and len(mean) > 1:
        Z = Z @ np.linalg.cholesky(corr_matrix(pos, team, opp, rho)).T
    U = norm.cdf(Z)
    out = np.zeros((n, len(mean)))
    for p, spec in model.items():
        k = np.flatnonzero(pos == p)
        if not len(k):
            continue
        par = spec["blend_params"]
        c = center_for("sqrt_hurdle", np.maximum(mean[k], 0.05), par, iters=30)
        pnz = nonzero_prob(c, par["h0"], par["h1"], np)
        u = U[:, k]
        q = np.clip((u - (1 - pnz)) / pnz, 1e-9, 1 - 1e-9)
        z = c[None] + par["sigma"] * student_t.ppf(q, par["nu"])
        out[:, k] = np.where(u < 1 - pnz[None], par["zero_value"], z ** 2)
    return out


def best_lineup(mean: np.ndarray, pos: np.ndarray, ok: np.ndarray, slots: list[str]) -> list[int]:
    """Highest expected lineup: fixed slots first, then flex slots (narrowest
    first). Returns player index per slot (-1 empty)."""
    used: set[int] = set()
    pick = [-1] * len(slots)
    order = sorted(range(len(slots)), key=lambda s: (slots[s] in FLEX_OK, len(FLEX_OK.get(slots[s], ())) ))
    for s in order:
        elig = FLEX_OK.get(slots[s], (slots[s],))
        cand = [i for i in np.argsort(-mean) if ok[i] and pos[i] in elig and i not in used]
        if cand:
            pick[s] = int(cand[0]); used.add(int(cand[0]))
    return pick


def lineup_total(sim: np.ndarray, pick: list[int]) -> np.ndarray:
    idx = [i for i in pick if i >= 0]
    return sim[:, idx].sum(1) if idx else np.zeros(sim.shape[0])


def win_max(sim: np.ndarray, mean: np.ndarray, pos: np.ndarray, ok: np.ndarray, slots: list[str],
            pick: list[int], opp_total: np.ndarray) -> tuple[list[int], float]:
    """Single swaps (bench into a slot, or two starters trading slots isn't
    needed since totals ignore slot) that raise the chance of winning."""
    cur = list(pick)
    best = float(np.mean(lineup_total(sim, cur) > opp_total))
    improved = True
    while improved:
        improved = False
        bench = [i for i in range(len(mean)) if ok[i] and i not in cur]
        for s, i0 in enumerate(cur):
            elig = FLEX_OK.get(slots[s], (slots[s],))
            for j in bench:
                if pos[j] not in elig:
                    continue
                trial = cur.copy(); trial[s] = j
                w = float(np.mean(lineup_total(sim, trial) > opp_total))
                if w > best + 0.002:
                    best, cur, improved = w, trial, True
    return cur, best


def build(ci: CardInputs, out_dir: Path) -> dict:
    lg = S.load(ci.league_id)
    season = lg.season
    slots = [s for s in lg.league["roster_positions"] if s not in ("BN", "IR", "TAXI")]
    playoff_start = int(lg.league["settings"].get("playoff_week_start") or 15)
    opp = bracket_opponent(ci.league_id, ci.me, ci.week, playoff_start) if ci.week >= playoff_start else None
    if opp is None and ci.week in lg.matchups:
        mm = {m["roster_id"]: m["matchup_id"] for m in lg.matchups[ci.week]}
        opp = next((r for r, k in mm.items() if k == mm.get(ci.me) and r != ci.me), None)
    seasons = list(range(2012, season + 1))
    stats = fantasy_points(load_raw("player_stats", seasons), load_scoring(ci.scoring))
    hist = W.player_games(stats, load_raw("rosters", seasons))
    nfl_rosters, nfl_players = load_raw("rosters", seasons), load_raw("players")
    xw = S.crosswalk(lg.players, nfl_rosters, nfl_players)
    ros = S.rostered(lg).join(xw.select("sleeper_id", "gsis_id"), on="sleeper_id", how="left")
    # inactive: ben's list + Sleeper Out/IR (used for teammate-out flags; ben checks his own players)
    sl_out = {g for sid, g in xw.select("sleeper_id", "gsis_id").drop_nulls().iter_rows()
              if (lg.players.get(sid) or {}).get("injury_status") in SLEEPER_OUT}
    inactive = set(ci.inactive) | sl_out
    extra = (xw.drop_nulls("gsis_id").join(
        pl.DataFrame([{"sleeper_id": k, "team": v.get("team")} for k, v in lg.players.items()]), on="sleeper_id")
        .filter(pl.col("team").is_not_null())
        .select(player_id="gsis_id", player_display_name="name", pos="position", team="team")
        .unique("player_id"))
    schedules = load_raw("schedules", seasons)
    rows = week_rows(hist, schedules, season, ci.week, extra, inactive)
    hist_cols = hist.columns
    df = pl.concat([hist.with_columns(pseudo=pl.lit(False), active=pl.lit(True)),
                    rows.select(hist_cols + ["pseudo", "active"])], how="vertical_relaxed")
    df = W.build(df, schedules, load_raw("snap_counts", [s for s in seasons if s >= 2013]), nfl_players)
    last_season = hist.group_by("player_id").agg(last_season=pl.col("season").max())
    wk = df.filter(pl.col("pseudo")).join(last_season, on="player_id", how="left")
    wk = wk.with_columns(mult=pl.Series(signal_mult(wk, ci.model)))
    proj = sleeper_proj.load([season], [ci.week])
    sx = proj.join(xw.select("sleeper_id", "gsis_id").drop_nulls(), on="sleeper_id").filter(
        pl.col(ci.proj_col).is_not_null()).group_by("gsis_id").agg(sleeper_raw=pl.col(ci.proj_col).max())
    wk = wk.join(sx.rename({"gsis_id": "player_id"}), on="player_id", how="left")
    base = np.array([ci.dwar_rate.get(p, np.nan) for p in wk["player_id"]])
    scale = np.array([(ci.scale or {}).get(p, 1.0) for p in wk["player_id"]])
    wk = wk.with_columns(dwar_rate=pl.Series(base * scale), scale=pl.Series(scale))
    out_rows = []
    for r in wk.iter_rows(named=True):
        spec = ci.model.get(r["pos"])
        if spec is None:
            continue
        a, b = spec["sleeper_calibration"]
        sl = a + b * r["sleeper_raw"] if r["sleeper_raw"] is not None else None
        played_this_season = r["season_avg"] is not None and r["last_season"] == season
        if r["dwar_rate"] == r["dwar_rate"]:
            rate = r["dwar_rate"]
        elif played_this_season:
            rate = r["E"]
        else:
            rate = None
        # no game this season and no Sleeper projection: nothing to go on (e.g. hurt all year)
        if rate is not None and not played_this_season and sl is None:
            rate = None
        dw = rate * r["mult"] if rate is not None else None
        w = spec["blend_w_dwar"]
        blend = (dw if sl is None else sl if dw is None else w * dw + (1 - w) * sl)
        note = []
        if not r["active"]:
            blend, note = 0.0, ["inactive"]
        elif blend is None:
            note = ["no projection (no game this season, no Sleeper projection)"]
        elif sl is None:
            note = ["no Sleeper projection: check his status"]
        elif dw is not None and abs(dw - sl) > max(4.0, 0.5 * max(sl, dw)):
            note = [f"DWAR {dw:.1f} vs Sleeper {sl:.1f}: big disagreement, often a role change DWAR has not seen yet"]
        out_rows.append(r | dict(dwar_weekly=dw, sleeper_cal=sl, blend=blend, note="; ".join(note)))
    wk = pl.DataFrame(out_rows, infer_schema_length=None)
    # the two rosters
    teams = {ci.me: "me"} | ({opp: "opp"} if opp else {})
    owners = {int(r["roster_id"]): r for r in lg.rosters}
    card = {}
    for rid, tag in teams.items():
        mine = ros.filter(pl.col("roster_id") == rid)
        t = mine.join(wk.select("player_id", "pos", "team", "opponent_team", "home", "imp", "dwar_rate", "mult",
                                "dwar_weekly", "sleeper_raw", "sleeper_cal", "blend", "active", "role", "note",
                                *[c for c in W.OUT_FEATURES]),
                      left_on="gsis_id", right_on="player_id", how="left")
        t = t.with_columns(blend=pl.col("blend").fill_null(0.0), startable=(pl.col("slot") == "active")
                           & pl.col("blend").is_not_null() & (pl.col("blend") > 0))
        t = t.filter(pl.col("position").is_in(list(W.POS)))
        mean = t["blend"].to_numpy(); pos = t["position"].to_numpy(); ok = t["startable"].to_numpy()
        pick = best_lineup(mean, pos, ok, slots)
        card[tag] = dict(roster_id=rid, table=t, mean=mean, pos=pos, ok=ok, pick=pick)
    # one joint draw for both rosters: teammates and opponents across the two
    # lineups are correlated (e.g. my QB and his WR, or my QB vs his QB)
    tabs = [card[tag]["table"] for tag in card]
    allt = pl.concat([x.select("position", "team", "opponent_team", "blend") for x in tabs], how="vertical_relaxed")
    sim_joint = draws(allt["blend"].to_numpy(), allt["position"].to_numpy(), ci.model, seed=15 + ci.me,
                      team=np.array(allt["team"].to_list(), dtype=object),
                      opp=np.array(allt["opponent_team"].to_list(), dtype=object), rho=ci.corr)
    at = 0
    for tag in card:
        k = card[tag]["table"].height
        card[tag]["sim"] = sim_joint[:, at:at + k]
        at += k
    res = {"slots": slots, "week": ci.week, "season": season, "opp": opp, "card": card,
           "owners": {rid: S._owners(lg).get(owners[rid].get("owner_id"), str(rid)) for rid in teams}}
    if "opp" in card:
        me, op = card["me"], card["opp"]
        opp_total = lineup_total(op["sim"], op["pick"])
        p_mean = float(np.mean(lineup_total(me["sim"], me["pick"]) > opp_total))
        wpick, p_win = win_max(me["sim"], me["mean"], me["pos"], me["ok"], slots, me["pick"], opp_total)
        res |= dict(p_win_mean=p_mean, win_pick=wpick, p_win_max=p_win,
                    my_total=lineup_total(me["sim"], me["pick"]), opp_total=opp_total)
    # free agents who would start
    rostered = set(ros["gsis_id"].drop_nulls().to_list())
    fa = wk.filter(~pl.col("player_id").is_in(list(rostered)) & pl.col("active") & (pl.col("blend") > 0)
                   & pl.col("sleeper_raw").is_not_null() & (pl.col("last_season") == season)) \
        .sort("blend", descending=True)
    res["free_agents"] = fa
    res["wk"] = wk
    res["inactive_used"] = sorted(inactive)
    return res


def close_calls(res: dict) -> list[dict]:
    """For each starter, the best bench alternative for his slot and the chance
    that alternative outscores him."""
    me = res["card"]["me"]; t = me["table"]; sim = me["sim"]; pick = res.get("win_pick") or me["pick"]
    out = []
    for s, i in enumerate(pick):
        if i < 0:
            continue
        elig = FLEX_OK.get(res["slots"][s], (res["slots"][s],))
        bench = [j for j in range(len(me["mean"])) if me["ok"][j] and j not in pick and me["pos"][j] in elig]
        if not bench:
            continue
        j = max(bench, key=lambda k: me["mean"][k])
        out.append(dict(slot=res["slots"][s], starter=t["name"][i], alt=t["name"][j],
                        p_alt=float(np.mean(sim[:, j] > sim[:, i])),
                        gap=float(me["mean"][i] - me["mean"][j])))
    return out
