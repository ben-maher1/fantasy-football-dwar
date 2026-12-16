"""Start/sit stage 1 history test (plan approved by ben 2026-12-16).

Weekly accuracy, not five-year value: start/sit does not touch DWAR, so
ben approved weekly scoring for it as an exception to the five-year rule.

Rows: regular-season player-games 2013-2025 with 3+ earlier games, lines
and matchup data. Signal effects are multiplicative on the pre-game
expectation E (points - E = E * b.x, least squares) and are learned on
2013-2022; the DWAR/Sleeper blend weight is learned on 2018-2022 (Sleeper
projections start 2018); everything is scored on 2023-2025. Only players
who played are scored (ben checks actives himself).

Scores, on "fantasy-relevant" rows (top QB 24, RB 48, WR 60, TE 24 by
Sleeper's projection in that position-week):
  - MAE and log score (each method's mean put through the sqrt-hurdle
    weekly distribution, fitted on training rows; 1% floor)
  - decisions: same-position pairs within 3 projected points of each other
    (by Sleeper), how often the method's pick outscored the other
  - 50% / 90% range coverage for the DWAR weekly distribution
Standard errors: bootstrap over team-seasons.

Run: uv run python -m dwar.validate.startsit OUT_DIR
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import t as student_t

from dwar.config import data_dir, load_scoring
from dwar.features.scoring import fantasy_points
from dwar.ingest import sleeper as sleeper_ingest
from dwar.ingest import sleeper_proj
from dwar.ingest.nflverse import load_raw
from dwar.model.talent import nonzero_prob
from dwar.startsit import weekly as W
from dwar.value.title import center_for

log = logging.getLogger(__name__)

SEASONS = list(range(2012, 2027))
TRAIN_SIG = (2013, 2022)
TRAIN_BLEND = (2018, 2022)
TEST = (2023, 2025)
RELEVANT = {"QB": 24, "RB": 48, "WR": 60, "TE": 24}
FLOOR = 0.01
PAIR_GAP = 3.0

# Signal groups added in order, by position. RB recent role is already in the
# RB model (carry share last 3 games, snap change), so it sits in the RB base.
BASE = {"QB": [], "RB": ["role_chg", "snap_chg"], "WR": [], "TE": []}
GROUPS = {
    "matchup": {"QB": ["dvp", "home"], "RB": ["dvp", "home"], "WR": ["dvp", "home"], "TE": ["dvp", "home"]},
    "vegas": {p: ["vegas"] for p in W.POS},
    "role": {"QB": [], "RB": [], "WR": ["role_chg", "snap_chg"], "TE": ["role_chg", "snap_chg"]},
    "mate_out": {"QB": [], "RB": ["x_rb1out_rb2", "x_rb1out_rb3", "x_rb2out_rb1"],
                 "WR": ["x_wr1out_wr", "x_te1out_wr"], "TE": ["x_te1out_te2", "x_wr1out_te1"]},
}
CENTER = ["dvp", "vegas"]  # relative within position-week (no league-wide level shift)


# ---------------------------------------------------------------- table
def build_table(seasons: list[int] = SEASONS, scoring: str = "half_ppr") -> pl.DataFrame:
    stats = fantasy_points(load_raw("player_stats", seasons), load_scoring(scoring))
    df = W.player_games(stats, load_raw("rosters", seasons))
    pm = df.filter(pl.col("season") <= 2019).group_by("pos").agg(pl.col("fpts").mean())
    df = W.add_expectation(df, dict(zip(pm["pos"], pm["fpts"])))
    df = W.add_baselines(df)
    df = W.add_matchups(df, load_raw("schedules", seasons))
    df = W.add_shares(df)
    df = W.add_snaps(df, load_raw("snap_counts", [s for s in seasons if s >= 2013]), load_raw("players"))
    df = W.add_roles(df)
    proj = sleeper_proj.load([s for s in seasons if s >= sleeper_proj.FIRST_SEASON])
    return W.add_sleeper(df, proj, sleeper_xwalk(proj))


def sleeper_xwalk(proj: pl.DataFrame) -> pl.DataFrame:
    """Sleeper IDs in the projections -> gsis, using the latest saved Sleeper
    player list plus nflverse rosters/players (name matching for the rest)."""
    root = data_dir() / "raw" / "sleeper"
    latest = sorted(p for p in root.iterdir() if (p / "players.json").exists())[-1]
    players = json.loads((latest / "players.json").read_text())
    ids = proj["sleeper_id"].unique().to_list()
    # projections carry names for players Sleeper no longer lists
    names = proj.unique("sleeper_id").select("sleeper_id", "name", "position")
    for sid, nm, pos in names.iter_rows():
        players.setdefault(sid, {"full_name": nm, "position": pos})
    return sleeper_ingest.crosswalk(players, load_raw("rosters", SEASONS), load_raw("players"), ids)


# ---------------------------------------------------------------- scoring helpers
def logscore(y: np.ndarray, m: np.ndarray, p: dict) -> np.ndarray:
    c = center_for("sqrt_hurdle", np.maximum(m, 0.05), p, iters=30)
    pnz = nonzero_prob(c, p["h0"], p["h1"], np)
    r = np.sqrt(np.maximum(y, 1e-6))
    f = (student_t.pdf((r - c) / p["sigma"], p["nu"]) + student_t.pdf((-r - c) / p["sigma"], p["nu"])) / (p["sigma"] * 2 * r)
    dens = (1 - FLOOR) * pnz * f + FLOOR / 40.0
    return np.where(y <= 0, np.log(np.maximum(1 - pnz, 1e-12)), np.log(dens))


def fit_params(y: np.ndarray, m: np.ndarray) -> dict:
    zero_value = float(np.mean(y[y <= 0])) if np.any(y <= 0) else 0.0

    def nll(th):
        p = dict(nu=2.05 + np.exp(th[0]), sigma=np.exp(th[1]), h0=th[2], h1=th[3], zero_value=zero_value)
        return -logscore(y, m, p).sum()
    th = minimize(nll, [np.log(4.0), np.log(1.0), 1.0, 1.0], method="Nelder-Mead",
                  options=dict(maxiter=400, xatol=1e-3, fatol=1e-2)).x
    return dict(nu=2.05 + np.exp(th[0]), sigma=np.exp(th[1]), h0=th[2], h1=th[3], zero_value=zero_value)


def quantiles(m: np.ndarray, p: dict, qs: tuple[float, ...], n: int = 4000, seed: int = 11) -> np.ndarray:
    """Quantiles of the sqrt-hurdle weekly distribution with means m."""
    rng = np.random.default_rng(seed)
    c = center_for("sqrt_hurdle", np.maximum(m, 0.05), p, iters=30)
    pnz = nonzero_prob(c, p["h0"], p["h1"], np)
    out = np.empty((len(m), len(qs)))
    for a in range(0, len(m), 2000):
        b = min(a + 2000, len(m))
        z = c[a:b, None] + p["sigma"] * rng.standard_t(p["nu"], (b - a, n))
        pts = np.where(rng.random((b - a, n)) < pnz[a:b, None], z ** 2, p["zero_value"])
        out[a:b] = np.quantile(pts, qs, axis=1).T
    return out


def coefs(d: pl.DataFrame, cols: list[str]) -> np.ndarray:
    if not cols:
        return np.zeros(0)
    X = d["E"].to_numpy()[:, None] * d.select(cols).to_numpy()
    return np.linalg.lstsq(X, d["fpts"].to_numpy() - d["E"].to_numpy(), rcond=None)[0]


def predict(d: pl.DataFrame, cols: list[str], b: np.ndarray) -> np.ndarray:
    if not cols:
        return d["E"].to_numpy().copy()
    return d["E"].to_numpy() * np.clip(1 + d.select(cols).to_numpy() @ b, 0.3, 3.0)


def coef_se(d: pl.DataFrame, cols: list[str], reps: int = 200, seed: int = 3) -> np.ndarray:
    """Bootstrap (team-season clusters) SE of the multiplicative coefficients."""
    if not cols:
        return np.zeros(0)
    rng = np.random.default_rng(seed)
    cl = (d["team"] + "_" + d["season"].cast(pl.Utf8)).to_numpy()
    u, inv = np.unique(cl, return_inverse=True)
    X = d["E"].to_numpy()[:, None] * d.select(cols).to_numpy()
    yv = d["fpts"].to_numpy() - d["E"].to_numpy()
    k = len(cols)
    XtX = np.zeros((len(u), k, k)); Xty = np.zeros((len(u), k))
    for g in range(len(u)):
        m = inv == g
        XtX[g] = X[m].T @ X[m]; Xty[g] = X[m].T @ yv[m]
    bs = []
    for _ in range(reps):
        idx = rng.integers(0, len(u), len(u))
        bs.append(np.linalg.lstsq(XtX[idx].sum(0), Xty[idx].sum(0), rcond=None)[0])
    return np.std(bs, axis=0)


def boot_mean(values: np.ndarray, clusters: np.ndarray, reps: int = 1000, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    s = np.bincount(inv, values); n = np.bincount(inv)
    idx = rng.integers(0, len(u), (reps, len(u)))
    return float((s[idx].sum(1) / n[idx].sum(1)).std())


def pair_accuracy(d: pl.DataFrame, preds: dict[str, np.ndarray], gap: float = PAIR_GAP) -> dict[str, tuple[float, int]]:
    """Same position-week pairs within `gap` Sleeper points: share of pairs
    where each method's pick outscored the other (ties in actual points or
    in the method's prediction count half)."""
    keys = (d["season"].cast(pl.Utf8) + "_" + d["week"].cast(pl.Utf8)).to_numpy()
    y = d["fpts"].to_numpy(); s = d["sleeper"].to_numpy()
    hits = {k: 0.0 for k in preds}; n = 0
    order = np.argsort(keys, kind="stable")
    ks = keys[order]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        ix = order[a:b]
        i, j = np.triu_indices(len(ix), 1)
        i, j = ix[i], ix[j]
        keep = np.abs(s[i] - s[j]) <= gap
        i, j = i[keep], j[keep]
        if len(i) == 0:
            continue
        actual = np.sign(y[i] - y[j])
        n += len(i)
        for k, p in preds.items():
            pick = np.sign(p[i] - p[j])
            hits[k] += np.sum(np.where((pick == 0) | (actual == 0), 0.5, (pick == actual).astype(float)))
    return {k: (hits[k] / max(n, 1), n) for k in preds}


# ---------------------------------------------------------------- the test
def run(table: pl.DataFrame, out: Path) -> dict:
    df = table.filter(pl.col("season").is_between(TRAIN_SIG[0], TEST[1]) & (pl.col("nprior") >= 3)
                      & pl.col("dvp").is_not_null() & pl.col("vegas").is_not_null() & pl.col("home").is_not_null())
    df = df.with_columns([(pl.col(c) - pl.col(c).mean().over("pos", "season", "week")).alias(c) for c in CENTER])
    df = df.with_columns(srank=pl.col("sleeper").rank("ordinal", descending=True).over("pos", "season", "week"))
    df = df.with_columns(relevant=pl.col("sleeper").is_not_null()
                         & (pl.col("srank") <= pl.col("pos").replace_strict(RELEVANT, return_dtype=pl.Int64)))
    rows, coef_rows, kept, calib, model = [], [], {}, {}, {}
    for pos in W.POS:
        d = df.filter(pl.col("pos") == pos)
        tr = d.filter(pl.col("season").is_between(*TRAIN_SIG))
        te = d.filter(pl.col("season").is_between(*TEST) & pl.col("relevant"))
        trb = d.filter(pl.col("season").is_between(*TRAIN_BLEND) & pl.col("relevant"))
        # Sleeper's (Rotowire's) projections run high for QBs (+2.8 PPG on
        # 2023-25): put them on our scale with a line fitted on 2018-22.
        ab = np.linalg.lstsq(np.c_[np.ones(trb.height), trb["sleeper"].to_numpy()], trb["fpts"].to_numpy(),
                             rcond=None)[0]
        calib[pos] = ab.tolist()
        trb, te = (x.with_columns(sleeper_raw=pl.col("sleeper"), sleeper=ab[0] + ab[1] * pl.col("sleeper"))
                   for x in (trb, te))
        cl = (te["team"] + "_" + te["season"].cast(pl.Utf8)).to_numpy()
        yte = te["fpts"].to_numpy()

        def score(name: str, m_tr: np.ndarray, ytr: np.ndarray, m_te: np.ndarray, ref: tuple | None):
            p = fit_params(ytr, m_tr)
            ls = logscore(yte, m_te, p); ae = np.abs(yte - m_te)
            r = dict(pos=pos, method=name, n=len(yte), mae=ae.mean(), log=ls.mean())
            if ref is not None:
                r |= dict(log_gain=(ls - ref[0]).mean(), log_se=boot_mean(ls - ref[0], cl),
                          mae_gain=(ref[1] - ae).mean(), mae_se=boot_mean(ref[1] - ae, cl))
            rows.append(r)
            return ls, ae, p

        # baselines (log params on relevant training rows)
        trr = tr.filter(pl.col("relevant")) if tr.filter(pl.col("relevant")).height > 500 else tr
        base = {}
        for name, col, trn in (("season_avg", "season_avg", tr), ("last3", "last3", tr),
                               ("sleeper_raw", "sleeper_raw", trb), ("sleeper", "sleeper", trb)):
            ls, ae, _ = score(name, trn[col].to_numpy(), trn["fpts"].to_numpy(), te[col].to_numpy(), None)
            base[name] = (ls, ae)
        # DWAR weekly: stand-in base, then signal groups in order (each kept or not)
        cols = list(BASE[pos])
        b = coefs(tr, cols)
        ref = score("dwar_base", predict(tr, cols, b), tr["fpts"].to_numpy(), predict(te, cols, b), None)
        group_keep = {}
        for g, by_pos in GROUPS.items():
            add = [c for c in by_pos[pos] if tr[c].std() > 0]
            if not add:
                continue
            trial = cols + add
            bt = coefs(tr, trial)
            ls, ae, _ = score(f"+{g}", predict(tr, trial, bt), tr["fpts"].to_numpy(), predict(te, trial, bt),
                              (ref[0], ref[1]))
            r = rows[-1]
            keep = r["log_gain"] > 2 * r["log_se"] or (r["log_gain"] > 0 and r["mae_gain"] > 2 * r["mae_se"])
            group_keep[g] = keep
            if keep:
                cols, ref = trial, (ls, ae)
        kept[pos] = cols
        b = coefs(tr, cols)
        se = coef_se(tr, cols)
        bte = coefs(d.filter(pl.col("season").is_between(*TEST)), cols)
        for c, v, s, vt in zip(cols, b, se, bte):
            coef_rows.append(dict(pos=pos, feature=c, coef=v, se=s, coef_test_years=vt,
                                  n_rows=int((tr[c] != 0).sum())))
        # teammate-out lifts are reported even when the group is not kept
        for c in GROUPS["mate_out"][pos]:
            if c in cols:
                continue
            cc = cols + [c]
            bc, sc = coefs(tr, cc), coef_se(tr, cc)
            coef_rows.append(dict(pos=pos, feature=c + " (not kept)", coef=bc[-1], se=sc[-1],
                                  coef_test_years=coefs(d.filter(pl.col("season").is_between(*TEST)), cc)[-1],
                                  n_rows=int((tr[c] != 0).sum())))
        dw_tr, dw_te = predict(tr, cols, b), predict(te, cols, b)
        ls_dw, ae_dw, p_dw = score("dwar_weekly", dw_tr, tr["fpts"].to_numpy(), dw_te, base["sleeper"])
        # blend with Sleeper: weight by MAE on 2018-22 relevant rows
        dw_trb = predict(trb, cols, b)
        grid = np.linspace(0, 1, 21)
        maes = [np.abs(trb["fpts"].to_numpy() - (w * dw_trb + (1 - w) * trb["sleeper"].to_numpy())).mean() for w in grid]
        w = float(grid[int(np.argmin(maes))])
        bl_tr = w * dw_trb + (1 - w) * trb["sleeper"].to_numpy()
        bl_te = w * dw_te + (1 - w) * te["sleeper"].to_numpy()
        score("blend", bl_tr, trb["fpts"].to_numpy(), bl_te, base["sleeper"])
        rows[-1]["blend_w_dwar"] = w
        p_bl = fit_params(trb["fpts"].to_numpy(), bl_tr)
        model[pos] = dict(cols=cols, coef=b.tolist(), dwar_params=p_dw, blend_w_dwar=w,
                          blend_params=p_bl, sleeper_calibration=ab.tolist())
        # vs the simple baselines too
        for nm in ("season_avg", "last3"):
            for meth, ls, ae in (("dwar_weekly", ls_dw, ae_dw),):
                rows.append(dict(pos=pos, method=f"{meth} vs {nm}", n=len(yte),
                                 log_gain=(ls - base[nm][0]).mean(), log_se=boot_mean(ls - base[nm][0], cl),
                                 mae_gain=(base[nm][1] - ae).mean(), mae_se=boot_mean(base[nm][1] - ae, cl)))
        # decisions
        acc = pair_accuracy(te, {"season_avg": te["season_avg"].to_numpy(), "last3": te["last3"].to_numpy(),
                                 "sleeper": te["sleeper"].to_numpy(), "dwar_weekly": dw_te, "blend": bl_te})
        for k, (a, n) in acc.items():
            rows.append(dict(pos=pos, method=f"pairs:{k}", n=n, pair_acc=a))
        # ranges (DWAR weekly distribution)
        q = quantiles(dw_te, p_dw, (0.05, 0.25, 0.75, 0.95))
        rows.append(dict(pos=pos, method="coverage", n=len(yte),
                         cover50=float(np.mean((yte >= q[:, 1]) & (yte <= q[:, 2]))),
                         cover90=float(np.mean((yte >= q[:, 0]) & (yte <= q[:, 3])))))
        log.info("%s done; kept %s", pos, cols)
    res = pl.DataFrame(rows, infer_schema_length=None)
    out.mkdir(parents=True, exist_ok=True)
    res.write_csv(out / "stage1.csv")
    pl.DataFrame(coef_rows).write_csv(out / "stage1_coefs.csv")
    (out / "stage1_kept.json").write_text(json.dumps({"kept": kept, "sleeper_calibration": calib}, indent=1))
    (out / "stage1_model.json").write_text(json.dumps(model, indent=1))
    return {"results": res, "coefs": pl.DataFrame(coef_rows), "kept": kept}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    out = Path(sys.argv[1])
    tbl_path = out / "weeks.parquet"
    if tbl_path.exists():
        table = pl.read_parquet(tbl_path)
    else:
        table = build_table()
        out.mkdir(parents=True, exist_ok=True)
        table.write_parquet(tbl_path)
    r = run(table, out)
    pl.Config.set_tbl_rows(200); pl.Config.set_tbl_cols(20); pl.Config.set_fmt_float("full")
    print(r["results"].with_columns(pl.col(pl.Float64).round(4)))
    print(r["coefs"].with_columns(pl.col(pl.Float64).round(4)))
    print(r["kept"])


if __name__ == "__main__":
    main()
