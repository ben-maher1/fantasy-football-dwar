"""Start/sit: do teammates' and opponents' weekly scores move together?
(ben asked 2026-12-16: correlation is the underdog lever, e.g. QB-WR stacks.)

Each starter's week (QB1, RB1-2, WR1-3, TE1 by pre-game role, 2018-2025,
3+ earlier games, Sleeper projection present) is turned into a percentile
of his own blend distribution (the card's mean and weekly shape), then a
normal score. Correlations of those scores are measured by pair group
(teammates / opponents x QB, RB, WR/TE) on 2018-2022 and compared with
2023-2025. Check: on 2023-2025 team-game and game totals, the card's
copula draws vs independent draws (CRPS, 50% / 80% range coverage).

Run: uv run python -m dwar.validate.startsit_corr WEEKS_PARQUET STAGE1_MODEL_JSON OUT_DIR
(WEEKS_PARQUET = the stage 1 table, validate.startsit writes it as weeks.parquet)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm
from scipy.stats import t as student_t

from dwar.model.talent import nonzero_prob
from dwar.startsit.card import draws, pair_group
from dwar.validate.startsit import CENTER, predict
from dwar.value.title import center_for

TOP = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}
TRAIN, TEST = (2018, 2022), (2023, 2025)


def scored(table: pl.DataFrame, model: dict, seed: int = 1) -> pl.DataFrame:
    """Starter rows with the card's blend mean `m` and copula score `s`."""
    df = table.filter(pl.col("season").is_between(TRAIN[0], TEST[1]) & (pl.col("nprior") >= 3)
                      & pl.col("dvp").is_not_null() & pl.col("vegas").is_not_null() & pl.col("home").is_not_null()
                      & pl.col("sleeper").is_not_null())
    df = df.with_columns([(pl.col(c) - pl.col(c).mean().over("pos", "season", "week")).alias(c) for c in CENTER])
    df = df.filter(pl.col("role") <= pl.col("pos").replace_strict(TOP, return_dtype=pl.Int64))
    rng = np.random.default_rng(seed)
    parts = []
    for p, spec in model.items():
        d = df.filter(pl.col("pos") == p)
        a, b = spec["sleeper_calibration"]; w = spec["blend_w_dwar"]; par = spec["blend_params"]
        dw = predict(d, spec["cols"], np.array(spec["coef"]))
        m = np.maximum(w * dw + (1 - w) * (a + b * d["sleeper"].to_numpy()), 0.05)
        c = center_for("sqrt_hurdle", m, par, iters=30)
        pnz = nonzero_prob(c, par["h0"], par["h1"], np)
        y = d["fpts"].to_numpy()
        u = np.where(y <= 0, rng.random(len(y)) * (1 - pnz),
                     (1 - pnz) + pnz * student_t.cdf((np.sqrt(np.maximum(y, 0)) - c) / par["sigma"], par["nu"]))
        parts.append(d.with_columns(m=pl.Series(m), s=pl.Series(norm.ppf(np.clip(u, 1e-6, 1 - 1e-6)))))
    return pl.concat(parts)


def pair_table(df: pl.DataFrame) -> pl.DataFrame:
    a = df.select("game_id", "season", "team", "player_id", "pos", "s")
    pr = a.join(a, on="game_id", suffix="_b").filter(pl.col("player_id") < pl.col("player_id_b"))
    grp = [pair_group(x, y, "same" if t == tb else "opp")
           for x, y, t, tb in pr.select("pos", "pos_b", "team", "team_b").iter_rows()]
    return pr.with_columns(grp=pl.Series(grp))


def rho_by_group(pr: pl.DataFrame, years: tuple[int, int]) -> pl.DataFrame:
    return (pr.filter(pl.col("season").is_between(*years))
            .group_by("grp").agg(rho=pl.corr("s", "s_b"), n=pl.len()).sort("grp"))


def crps(samples: np.ndarray, y: float) -> float:
    s = np.sort(samples); n = len(s)
    return float(np.mean(np.abs(s - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n ** 2)


def totals_check(df: pl.DataFrame, model: dict, rho: dict[str, float], n: int = 4000) -> pl.DataFrame:
    te = df.filter(pl.col("season").is_between(*TEST))
    rows = []
    for (gid,), g in te.group_by(["game_id"], maintain_order=True):
        team = np.array(g["team"].to_list(), dtype=object)
        if len(set(team)) < 2:
            continue
        opp = np.array(g["opponent_team"].to_list(), dtype=object)
        pos, m, y = g["pos"].to_numpy(), g["m"].to_numpy(), g["fpts"].to_numpy()
        seed = abs(hash(gid)) % 2**31
        sims = {"indep": draws(m, pos, model, n=n, seed=seed, team=None, opp=None),
                "copula": draws(m, pos, model, n=n, seed=seed, team=team, opp=opp, rho=rho)}
        units = [("team", team == t) for t in sorted(set(team))] + [("game", np.ones(len(pos), bool))]
        for scope, k in units:
            r = dict(scope=scope, game_id=gid, players=int(k.sum()), actual=float(y[k].sum()))
            for nm, S in sims.items():
                tot = S[:, k].sum(1)
                q = np.quantile(tot, [0.1, 0.25, 0.75, 0.9])
                r |= {f"{nm}_crps": crps(tot, r["actual"]), f"{nm}_cover50": bool(q[1] <= r["actual"] <= q[2]),
                      f"{nm}_cover80": bool(q[0] <= r["actual"] <= q[3]), f"{nm}_sd": float(tot.std())}
            rows.append(r)
    return pl.DataFrame(rows)


def main() -> None:
    table = pl.read_parquet(sys.argv[1]); model = json.loads(Path(sys.argv[2]).read_text())
    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    df = scored(table, model)
    pr = pair_table(df)
    tab = rho_by_group(pr, TRAIN).join(rho_by_group(pr, TEST), on="grp", suffix="_test")
    tab.write_csv(out / "corr_groups.csv")
    rho = dict(zip(tab["grp"], tab["rho"]))
    (out / "corr_groups.json").write_text(json.dumps(rho, indent=1))
    chk = totals_check(df, model, rho)
    chk.write_csv(out / "corr_totals.csv")
    summ = chk.group_by("scope").agg(
        n=pl.len(), players=pl.col("players").mean(),
        crps_indep=pl.col("indep_crps").mean(), crps_copula=pl.col("copula_crps").mean(),
        gain=(pl.col("indep_crps") - pl.col("copula_crps")).mean(),
        gain_se=(pl.col("indep_crps") - pl.col("copula_crps")).std() / pl.len().sqrt(),
        cover50_indep=pl.col("indep_cover50").mean(), cover50_copula=pl.col("copula_cover50").mean(),
        cover80_indep=pl.col("indep_cover80").mean(), cover80_copula=pl.col("copula_cover80").mean(),
        sd_indep=pl.col("indep_sd").mean(), sd_copula=pl.col("copula_sd").mean()).sort("scope")
    summ.write_csv(out / "corr_summary.csv")
    pl.Config.set_tbl_rows(50); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(220)
    print(tab.with_columns(pl.col(pl.Float64).round(3)))
    print(summ.with_columns(pl.col(pl.Float64).round(3)))


if __name__ == "__main__":
    main()
