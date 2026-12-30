"""From fitted talent to DWAR: the discounted sum of future wins above
replacement, with its full posterior distribution.

Per posterior draw and player:

    DWAR = sum_k discount^k * alive_k * games_k * wins_per_game(max(talent_k - repl, 0))

over k = 0 (the rest of the current season) through `horizon` full seasons
after it. A season below replacement is worth zero: a manager benches or
drops that player. `alive_k` follows the survival model from the player's
latest season; `games_k` is the share of games played (availability model)
times the season's games, or the team's remaining games in the current
season.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from dwar.config import LeagueFormat, ValueConfig, load_out_for_season, load_out_weeks
from dwar.features.injuries import GROUPS as INJURY_GROUPS
from dwar.features.player_tables import PlayerTables
from dwar.features.situation import Covariates
from dwar.model.fit import FitResult
from dwar.model.talent import for_position
from dwar.value import late_pick
from dwar.value.availability import (
    AvailabilityDraws,
    draft_terms,
    fit_availability,
    full_game_counts,
    inactive_seasons,
    inactive_terms,
    injury_terms,
    season_games,
    starter_seasons,
    status_effects,
    status_multiplier,
)
from dwar.value.old_star import keep_rates, latest_full_season, pull_back
from dwar.value.projection import PositionDraws, future_situation, project_talent
from dwar.value.replacement import (
    FLEX_ELIGIBLE,
    marginal_at,
    marginal_points,
    replacement_level,
    share_at,
    start_share,
    waiver_level,
)
from dwar.value.short_games import ROLE_FACTOR, ShortGames, short_games
from dwar.value.spread import widen
from dwar.value.wins import team_score_sd, wins_per_game

PERCENTILES = (5, 25, 50, 75, 95)
OUTPUT_COLUMNS = (
    "player_id", "name", "position", "age", "team",
    "dwar_mean", *(f"dwar_p{p:02d}" for p in PERCENTILES),
)


@dataclass(frozen=True)
class SeasonClock:
    """Where `as_of` falls in the NFL calendar."""

    current: int                      # first season whose regular season has not ended
    complete: tuple[int, ...]         # seasons whose regular season has ended
    games: int                        # games per team in a full season
    remaining: dict[str, int]         # team -> regular-season games left in `current`
    remaining_default: int            # for a player whose team is unknown


def season_clock(schedules: pl.DataFrame, as_of: date) -> SeasonClock:
    by_season = season_games(schedules).sort("season")
    complete = by_season.filter(pl.col("last_gameday") < as_of)
    if complete.is_empty():
        raise ValueError(f"no completed season before {as_of}")
    games = int(complete["games"][-1])
    upcoming = by_season.filter(pl.col("last_gameday") >= as_of)
    if upcoming.is_empty():  # next schedule not published yet: a full season remains
        return SeasonClock(int(complete["season"][-1]) + 1, tuple(complete["season"]), games, {}, games)
    current = int(upcoming["season"][0])
    left = schedules.filter((pl.col("season") == current) & (pl.col("gameday") >= as_of))
    remaining = (
        pl.concat([left.select(team="home_team"), left.select(team="away_team")])
        .group_by("team").agg(n=pl.len())
    )
    remaining_map = dict(zip(remaining["team"].to_list(), remaining["n"].to_list()))
    default = int(np.median(list(remaining_map.values()))) if remaining_map else 0
    return SeasonClock(current, tuple(complete["season"]), games, remaining_map, default)


def draw_indices(n_total: int, n: int) -> np.ndarray:
    """Evenly spaced posterior draws (deterministic, so reruns match)."""
    return np.unique(np.linspace(0, n_total - 1, min(n, n_total)).round().astype(int))


@dataclass(frozen=True)
class InjuryInputs:
    """Injury history as of the run (features/injuries.py)."""

    seasons: pl.DataFrame                    # injury_seasons: weeks missed per player-season, by group
    status: pl.DataFrame                     # current_status for the current season
    effects: dict[tuple[str, int], float]    # status_effects: factor on remaining games
    inactive: pl.DataFrame | None = None     # inactive_seasons: healthy non-playing share, complete seasons
    played: pl.DataFrame | None = None       # player_id, games_played in the current season so far
    starter: pl.DataFrame | None = None      # starter_seasons: full-game share, complete seasons
    full_played: pl.DataFrame | None = None  # player_id, full games in the current season so far

    def actual(self, player_ids: list[str], season: int) -> tuple[np.ndarray, np.ndarray]:
        """Weeks missed in `season` so far by group (players, groups) and in total."""
        cols = [f"missed_{g}" for g in INJURY_GROUPS]
        rows = pl.DataFrame({"player_id": player_ids}).join(
            self.seasons.filter(pl.col("season") == season).select("player_id", "missed", *cols),
            on="player_id", how="left",
        )
        groups = rows.select([pl.col(c).fill_null(0) for c in cols]).to_numpy().astype(float)
        return groups, rows["missed"].fill_null(0).to_numpy().astype(float)

    def inactive_share(self, player_ids: list[str], season: int) -> np.ndarray:
        """Healthy non-playing share of a complete `season` (0 if absent)."""
        if self.inactive is None:
            return np.zeros(len(player_ids))
        rows = pl.DataFrame({"player_id": player_ids}).join(
            self.inactive.filter(pl.col("season") == season).select("player_id", "inactive"),
            on="player_id", how="left",
        )
        return rows["inactive"].fill_null(0.0).to_numpy().astype(float)

    def starter_share(self, player_ids: list[str], season: int) -> np.ndarray:
        """Full-game share of a complete `season` (0 if absent)."""
        if self.starter is None:
            return np.zeros(len(player_ids))
        rows = pl.DataFrame({"player_id": player_ids}).join(
            self.starter.filter(pl.col("season") == season).select("player_id", "starter"),
            on="player_id", how="left",
        )
        return rows["starter"].fill_null(0.0).to_numpy().astype(float)

    def full_so_far(self, player_ids: list[str]) -> np.ndarray:
        if self.full_played is None:
            return np.zeros(len(player_ids))
        rows = pl.DataFrame({"player_id": player_ids}).join(self.full_played, on="player_id", how="left")
        return rows["full"].fill_null(0).to_numpy().astype(float)

    def played_so_far(self, player_ids: list[str]) -> np.ndarray:
        if self.played is None:
            return np.zeros(len(player_ids))
        rows = pl.DataFrame({"player_id": player_ids}).join(self.played, on="player_id", how="left")
        return rows["games_played"].fill_null(0).to_numpy().astype(float)


@dataclass(frozen=True)
class ValueInputs:
    clock: SeasonClock
    draws: dict[str, PositionDraws]
    replacement: dict[str, np.ndarray]  # position -> (draws,)
    sigma: float                        # weekly team-score SD
    availability: AvailabilityDraws
    short: dict[str, ShortGames] = field(default_factory=dict)  # positions with short appearances
    situation: dict[str, Covariates] = field(default_factory=dict)  # positions with situation factors
    injury: InjuryInputs | None = None
    # With roster settings: `replacement` is the waiver level, and each
    # position's lineup share by talent (replacement.start_share) scales wins.
    start: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    p_play: dict[str, float] | None = None
    out_for_season: frozenset[str] = frozenset()  # known to miss the rest of this season (config/out_for_season.yaml)
    # Known to miss some of this season's remaining games (entries with `weeks`):
    # player id -> number of his team's remaining games in those weeks.
    out_games: dict[str, int] = field(default_factory=dict)
    # Known to miss all of a later season (out list entries for a future season; ben, 2026-12-30):
    # season -> player ids. Those seasons count no games; the career goes on after.
    out_future: dict[int, frozenset[str]] = field(default_factory=dict)
    # With `cfg.with_without`: per position, loss per game played by talent
    # (replacement.marginal_points), used instead of (talent - waiver) x lineup share.
    marginal: dict[str, tuple[np.ndarray, np.ndarray]] | None = None


def replacement_from_fits(
    fits: dict[str, FitResult], draws: dict[str, PositionDraws], fmt: LeagueFormat,
    seasons: tuple[int, ...], min_games: int,
) -> dict[str, np.ndarray]:
    """Replacement level per position and draw, averaged over `seasons`."""
    levels: dict[str, list[np.ndarray]] = {p: [] for p in fits}
    for season in seasons:
        cols, labels = [], []
        for p, r in fits.items():
            keys = r.data.ps_keys
            idx = np.flatnonzero((keys["season"] == season).to_numpy() & (keys["games_played"] >= min_games).to_numpy())
            cols.append(draws[p].talent[:, idx])
            labels += [p] * len(idx)
        if not labels:
            continue
        repl = replacement_level(np.concatenate(cols, axis=1), np.array(labels), dict(fmt.lineup), fmt.teams)
        for p, v in repl.items():
            levels[p].append(v)
    return {p: np.mean(v, axis=0) for p, v in levels.items() if v}


def waiver_from_fits(
    fits: dict[str, FitResult], draws: dict[str, PositionDraws], fmt: LeagueFormat,
    seasons: tuple[int, ...], min_games: int,
    full: pl.DataFrame | None = None, games_by_season: dict[int, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Waiver level per position and draw, averaged over `seasons`, and the
    latest season's league-wide talent (posterior means) per position for
    the lineup simulation.

    Positions in `fmt.roster.weekly` are ranked and measured by points per
    team game: talent times full games (`full`, full_game_counts) over the
    season's team games (`games_by_season`). With a superflex slot, such a
    position's level is at least the best waiver level among the other
    positions the slot takes: with no starter left on waivers, a manager
    fills the slot with a flex player."""
    assert fmt.roster is not None
    weekly = set(fmt.roster.weekly)
    if weekly and (full is None or games_by_season is None):
        raise ValueError("weekly waiver levels need full-game counts and season games")
    levels: dict[str, list[np.ndarray]] = {p: [] for p in fits}
    pools: dict[str, np.ndarray] = {}
    for season in seasons:
        cols, labels = [], []
        for p, r in fits.items():
            keys = r.data.ps_keys
            idx = np.flatnonzero((keys["season"] == season).to_numpy() & (keys["games_played"] >= min_games).to_numpy())
            t = draws[p].talent[:, idx]
            pools[p] = t.mean(axis=0)
            if p in weekly:
                assert full is not None and games_by_season is not None
                k = keys[idx].select("player_id", pl.col("season").cast(pl.Int64)).join(
                    full, on=["player_id", "season"], how="left", maintain_order="left")
                t = t * (k["full"].fill_null(0).to_numpy() / games_by_season[season])[None, :]
            cols.append(t)
            labels += [p] * len(idx)
        if not labels:
            continue
        w = waiver_level(np.concatenate(cols, axis=1), np.array(labels), dict(fmt.roster.by_position), fmt.teams)
        for p, v in w.items():
            levels[p].append(v)
    out = {p: np.mean(v, axis=0) for p, v in levels.items() if v}
    if fmt.lineup.get("SUPERFLEX", 0):
        flex = [q for q in FLEX_ELIGIBLE["SUPERFLEX"] if q in out]
        for p in weekly & set(out):
            others = [out[q] for q in flex if q != p and q not in weekly]
            if others:
                out[p] = np.maximum(out[p], np.max(others, axis=0))
    return out, pools


def play_rate(player_seasons: pl.DataFrame, seasons: tuple[int, ...], fmt: LeagueFormat, min_games: int) -> dict[str, float]:
    """Share of fantasy weeks a rostered-level player plays, by position:
    games played over 18 weeks (17 games plus a bye) among the best
    teams * rostered players by PPG in each of `seasons`."""
    assert fmt.roster is not None
    out = {}
    for p, n in fmt.roster.by_position.items():
        rates = []
        for s in seasons:
            ps = (player_seasons.filter((pl.col("season") == s) & (pl.col("position") == p) & (pl.col("games_played") >= min_games))
                  .sort("fpts_per_game", descending=True).head(fmt.teams * n))
            if ps.height:
                rates.append(float(ps["games_played"].mean()) / 18.0)
        out[p] = float(np.mean(rates)) if rates else 0.85
    return out


def qb_starter_rates(rate: float | np.ndarray, teams: int, starters: int) -> np.ndarray:
    """QB play chance by depth rank when rosters keep every NFL starter
    (ben, 2026-11-21): a benched rostered QB is dropped for whoever took the
    job, so the best `starters` ranks play at a top-QB rate (byes and
    injuries only: the mean of the best `teams` ranks of `rate`) and the
    spares behind them never play."""
    r = np.atleast_1d(np.asarray(rate, float))
    top = float(r[: min(teams, len(r))].mean())
    return np.concatenate([np.full(starters, top), [0.0]])


def play_rate_by_rank(
    player_seasons: pl.DataFrame, seasons: tuple[int, ...], fmt: LeagueFormat, min_games: int,
    full: pl.DataFrame | None = None, games_by_season: dict[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """Chance a rostered player plays a given fantasy week, by his depth
    rank at his position (ben, 2026-11-20: backups play less than starters).

    For each season s in `seasons`, players with `min_games`+ games in s-1
    are ranked by points per game and the best teams x rostered[p] kept; the
    rate is their games in s (full games for `fmt.roster.weekly` positions:
    a backup QB's cameo does not start for a fantasy team) over s's weeks
    (team games plus a bye). Players who are gone in s count 0. Pooled
    over seasons by rank, smoothed by a running mean over `teams` ranks and
    kept non-increasing with rank. Returns, per position, one rate per rank
    (index 0 = best)."""
    assert fmt.roster is not None
    weekly = set(fmt.roster.weekly)
    out = {}
    for p, n in fmt.roster.by_position.items():
        size = fmt.teams * n
        if size == 0:
            continue
        rows = []
        for s in seasons:
            prev = (player_seasons.filter((pl.col("season") == s - 1) & (pl.col("position") == p)
                                          & (pl.col("games_played") >= min_games))
                    .sort("fpts_per_game", descending=True).head(size).select("player_id"))
            if prev.height < size:
                continue
            if p in weekly and full is not None:
                nxt = full.filter(pl.col("season") == s).select("player_id", g=pl.col("full"))
            else:
                nxt = (player_seasons.filter(pl.col("season") == s).group_by("player_id")
                       .agg(g=pl.col("games_played").sum()))
            g = prev.join(nxt, on="player_id", how="left", maintain_order="left")["g"].fill_null(0).to_numpy()
            weeks = (games_by_season or {}).get(s, 17) + 1
            rows.append(np.minimum(g / weeks, 1.0))
        if not rows:
            continue
        rate = np.mean(rows, axis=0)
        k = max(1, fmt.teams // 2)
        smooth = np.convolve(np.pad(rate, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
        out[p] = np.minimum.accumulate(smooth)
    return out


def _full_so_far(player_weeks: pl.DataFrame, season: int, min_plays: dict[str, int]) -> pl.DataFrame:
    """player_id, full: games this season with at least the position's `min_plays` plays."""
    w = player_weeks.filter(pl.col("season") == season)
    frames = [w.filter(pl.col("position") == p).group_by("player_id").agg(full=(pl.col("plays") >= n).sum())
              for p, n in min_plays.items() if n]
    if not frames:
        return pl.DataFrame(schema={"player_id": pl.String, "full": pl.UInt32})
    return pl.concat(frames).group_by("player_id").agg(pl.col("full").max())


def value_inputs(
    fits: dict[str, FitResult], tables: PlayerTables, schedules: pl.DataFrame,
    fmt: LeagueFormat, cfg: ValueConfig, likelihood: str | Mapping[str, str], rng: np.random.Generator,
    min_plays: Mapping[str, int] | None = None, situation: dict[str, Covariates] | None = None,
    injury_weeks: pl.DataFrame | None = None, news_as_of: date | None = None,
) -> ValueInputs:
    """`injury_weeks` (features.injuries.injury_weeks, as of the run) turns on
    injury history in the availability models and the current-status cut."""
    clock = season_clock(schedules, tables.as_of)
    # The smallest fit's draw count, so every position has each index (draws differ by position).
    n_total = min(r.posterior["posterior"].sizes["chain"] * r.posterior["posterior"].sizes["draw"] for r in fits.values())
    idx = draw_indices(n_total, cfg.draws)
    draws = {
        p: PositionDraws.from_posterior(
            r.data, r.posterior, for_position(likelihood, p), idx, fade_qb=p in cfg.qb_fade,
        )
        for p, r in fits.items()
    }
    recent = clock.complete[-cfg.replacement_seasons:]
    replacement = replacement_from_fits(fits, draws, fmt, recent, cfg.pool_min_games)
    sigma = team_score_sd(
        tables.player_weeks, tables.player_seasons, list(recent), dict(fmt.lineup), fmt.teams, cfg.pool_min_games
    )
    talent = pl.concat([r.talent.with_columns(position=pl.lit(p)) for p, r in fits.items()])
    injury = None
    if injury_weeks is not None:
        from dwar.features.injuries import current_status, injury_seasons

        inj_seasons = injury_seasons(injury_weeks)
        injury = InjuryInputs(
            inj_seasons, current_status(injury_weeks, clock.current),
            status_effects(injury_weeks, list(clock.complete)),
            inactive_seasons(tables.player_seasons, inj_seasons, schedules, tables.as_of),
            tables.player_seasons.filter(pl.col("season") == clock.current)
            .group_by("player_id").agg(pl.col("games_played").sum()),
            starter_seasons(tables.player_weeks, schedules, tables.as_of, dict(min_plays or {})),
            _full_so_far(tables.player_weeks, clock.current, dict(min_plays or {})),
        )
    availability = fit_availability(
        talent, tables.player_seasons, schedules, tables.as_of, injury.seasons if injury else None,
        cfg.games_hinge_quantile, lagged=cfg.games_lagged_talent, survival_first=cfg.survival_first_season,
        static=tables.player_static, draft_survival=cfg.draft_survival, draft_games=cfg.draft_games,
        inactive_survival=cfg.inactive_survival, inactive_games=cfg.inactive_games,
        starter=injury.starter if injury else None,
        starter_survival=cfg.starter_survival, starter_games=cfg.starter_games,
        full=full_game_counts(tables.player_weeks, dict(min_plays or {})), full_games=cfg.full_games,
    ).draw(len(idx), rng)
    situation = situation or {}

    def roles(p: str) -> pl.DataFrame | None:
        cov = situation.get(p)
        return cov.roles(ROLE_FACTOR[p]) if cov is not None and p in cfg.short_by_role and p in ROLE_FACTOR else None

    short = {
        p: s for p, r in fits.items()
        if (s := short_games(
            tables.player_weeks, p, (min_plays or {}).get(p, 0), int(r.data.ps_keys["season"].min()), roles(p),
        ))
    }
    start = p_play = None
    if fmt.roster is not None:
        replacement, pools = waiver_from_fits(
            fits, draws, fmt, recent, cfg.pool_min_games,
            full_game_counts(tables.player_weeks, dict(min_plays or {})) if fmt.roster.weekly else None,
            {int(s): int(g) for s, g in season_games(schedules).select("season", "games").iter_rows()},
        )
        p_play = play_rate(tables.player_seasons, recent, fmt, cfg.pool_min_games)
        play = p_play
        if cfg.play_by_rank:
            games = {int(s): int(g) for s, g in season_games(schedules).select("season", "games").iter_rows()}
            by_rank = play_rate_by_rank(
                tables.player_seasons, clock.complete[-cfg.play_by_rank:], fmt, cfg.pool_min_games,
                full_game_counts(tables.player_weeks, dict(min_plays or {})) if fmt.roster.weekly else None, games,
            )
            play = {**p_play, **by_rank}
        if cfg.qb_starters and "QB" in play:
            play["QB"] = qb_starter_rates(play["QB"], fmt.teams, cfg.qb_starters)
        start = start_share(pools, dict(fmt.lineup), fmt.teams, dict(fmt.roster.by_position), play,
                            np.random.default_rng(rng.integers(2**32)), random_deal=cfg.random_deal)
    marginal = None
    if fmt.roster is not None and cfg.with_without:
        waiver = {p: float(np.mean(v)) for p, v in replacement.items()}
        if cfg.qb_starters:
            waiver["QB"] = 0.0   # every NFL starter is rostered: an empty QB slot scores 0
        marginal = marginal_points(pools, dict(fmt.lineup), fmt.teams, dict(fmt.roster.by_position), play, waiver,
                                   np.random.default_rng(rng.integers(2**32)), random_deal=cfg.random_deal)
    out = load_out_for_season(clock.current, news_as_of or tables.as_of)
    out_games = out_games_left(
        load_out_weeks(clock.current, news_as_of or tables.as_of), schedules, clock.current, tables.as_of,
        dict(tables.player_static.select("player_id", "team").iter_rows()),
    )
    news = news_as_of or tables.as_of
    out_future = {s: f for s in range(clock.current + 1, clock.current + cfg.horizon_seasons + 1)
                  if (f := load_out_for_season(s, news))}
    return ValueInputs(clock, draws, replacement, sigma, availability, short, situation, injury, start, p_play, out,
                       marginal=marginal, out_games=out_games, out_future=out_future)


def out_games_left(
    out_weeks: Mapping[str, tuple[int, ...]], schedules: pl.DataFrame, season: int, as_of: date,
    teams: Mapping[str, str | None],
) -> dict[str, int]:
    """Per player known to miss given weeks: how many of his team's games
    still to be played (on or after `as_of`) fall in those weeks (byes and
    weeks already played count nothing)."""
    if not out_weeks:
        return {}
    left = schedules.filter((pl.col("season") == season) & (pl.col("gameday") >= as_of))
    games = pl.concat([left.select("week", team="home_team"), left.select("week", team="away_team")])
    out = {}
    for pid, weeks in out_weeks.items():
        team = teams.get(pid)
        out[pid] = games.filter((pl.col("team") == team) & pl.col("week").is_in(list(weeks))).height if team else 0
    return out


def _situation(
    position: str, r: FitResult, inputs: ValueInputs, latest: pl.DataFrame, seasons: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Projection shift and step scale from each player's known situation
    for the season after his latest fitted one."""
    cov = inputs.situation.get(position)
    if cov is None:
        return None, None
    nxt = latest.select("player_id", season=(pl.col("season") + 1).cast(pl.Int32))

    def aligned(df: pl.DataFrame, names: tuple[str, ...]) -> np.ndarray | None:
        if not names:
            return None
        rows = nxt.join(df.with_columns(pl.col("season").cast(pl.Int32)), on=["player_id", "season"], how="left")
        return rows.select([pl.col(n).fill_null(0.0) for n in names]).to_numpy().astype(float)

    return future_situation(
        inputs.draws[position], r.data, latest["ps_idx"].to_numpy(), latest["season"].to_numpy(), seasons,
        aligned(cov.level, r.data.season_x_names), aligned(cov.range, r.data.season_vol_x_names),
    )


def _next_roles(position: str, inputs: ValueInputs, latest: pl.DataFrame) -> list[float | None] | None:
    """Each player's preseason role for the season after his latest one,
    held for every season valued. That role comes from the latest depth
    chart, which lists a hurt starter's backup as QB1: a player who held
    the role this preseason and is out injured now keeps it (Hurts and
    Lamar, 2026-11-13)."""
    cov = inputs.situation.get(position)
    short = inputs.short.get(position)
    if cov is None or short is None or not short.role_base or position not in ROLE_FACTOR:
        return None
    roles = cov.roles(ROLE_FACTOR[position]).with_columns(pl.col("season").cast(pl.Int32))
    nxt = latest.select("player_id", season=(pl.col("season") + 1).cast(pl.Int32))
    out = nxt.join(roles, on=["player_id", "season"], how="left")
    if inputs.injury is None:
        return out["role"].to_list()
    now = roles.filter(pl.col("season") == inputs.clock.current).select("player_id", role_now="role")
    hurt = inputs.injury.status.filter(pl.col("injured")).select("player_id", hurt=pl.lit(True))
    out = out.join(now, on="player_id", how="left").join(hurt, on="player_id", how="left")
    return out.select(
        pl.when(pl.col("hurt").fill_null(False) & (pl.col("role_now") > pl.col("role").fill_null(0.0)))
        .then(pl.col("role_now")).otherwise(pl.col("role"))
    ).to_series().to_list()


SO_FAR_GAMES = 4.0  # team games after which this season's full-game share replaces last season's
SO_FAR_PLAYED = 2.0  # games played at which this season's full-game ratio gets half the weight


class _InjuryPath:
    """Injury weeks along one projection: actual weeks for past and current
    seasons, projected ones (from games missed) for later seasons, turned into
    each season's `injury_terms`. Also the healthy non-playing share of each
    season (`inactive_terms`): actual for last season, actual so far plus
    projected for this one, projected (games missed not to injury) after.
    And the full-game share (`starter_share`), the same way: full games
    are games played less the expected short ones."""

    def __init__(
        self, inputs: ValueInputs, position: str, player_ids: list[str], remaining: np.ndarray,
        shape: tuple[int, int],
    ) -> None:
        self.on = inputs.injury is not None and inputs.availability.injury
        self.current = inputs.clock.current
        self.remaining = remaining
        self.shape = shape
        self.share = inputs.availability.injury_share.get(position, 0.0)
        self.season_games = inputs.availability.season_games
        self.multiplier = np.ones(len(player_ids))
        self.groups: dict[int, np.ndarray] = {}   # season -> (players, groups) actual weeks
        self.total: dict[int, np.ndarray] = {}    # season -> (draws, players) weeks, actual + projected
        self.inactive: dict[int, np.ndarray] = {}  # season -> (draws, players) healthy non-playing share
        self.inactive_so_far = np.zeros(len(player_ids))
        self.starter: dict[int, np.ndarray] = {}   # season -> (draws, players) full-game share
        self.full_so_far = np.zeros(len(player_ids))
        self.team_so_far = np.zeros(len(player_ids))
        self.played_so_far = np.zeros(len(player_ids))
        if not self.on:
            return
        injury = inputs.injury
        assert injury is not None
        for season in (self.current - 2, self.current - 1, self.current):
            g, t = injury.actual(player_ids, season)
            self.groups[season] = g
            self.total[season] = np.broadcast_to(t, shape).astype(float)
        self.multiplier = status_multiplier(injury.status, remaining, injury.effects, player_ids)
        self.inactive[self.current - 1] = np.broadcast_to(injury.inactive_share(player_ids, self.current - 1), shape)
        self.starter[self.current - 1] = np.broadcast_to(injury.starter_share(player_ids, self.current - 1), shape)
        self.full_so_far = injury.full_so_far(player_ids)
        self.played_so_far = injury.played_so_far(player_ids)
        team_so_far = np.maximum(self.season_games - remaining, 0.0)
        self.team_so_far = team_so_far
        self.inactive_so_far = np.clip(
            team_so_far - injury.played_so_far(player_ids) - self.total[self.current][0], 0.0, team_so_far,
        )

    def inactive_terms(self, season: int) -> np.ndarray | None:
        """`inactive_terms` of `season` (the one before the season predicted)."""
        if not self.on:
            return None
        return inactive_terms(self.inactive.get(season, np.zeros(self.shape)))

    def starter_share(self, season: int) -> np.ndarray | None:
        """Full-game share of `season` (the one before the season predicted)."""
        if not self.on:
            return None
        return self.starter.get(season, np.zeros(self.shape))

    def starter_input(self, season: int) -> np.ndarray | None:
        """Full-game share fed to the model predicting `season`: last
        season's (capped at this season's for later seasons), except for the
        rest of this season, where this season's
        share so far takes over within `SO_FAR_GAMES` team games (rest of
        season full games after week 9, 2020-25: backups with none so far and
        40%+ last season played 1.1; last season's share said 4.8, the share
        so far 1.2; scratchpad study insea.py)."""
        last = self.starter_share(season - 1)
        if last is None:
            return last
        if season > self.current + 1 and self.current in self.starter:
            # Later seasons: the projected share may fall but not rise above
            # this season's share of the games he was not hurt for. Chained
            # freely, a backup drifted back to a starter's share within two
            # years (validate/starter.py horizons, 2 and 3 seasons out:
            # backups 2.2-2.4 full games, chained 3.4-4.2, capped 2.4-2.5).
            # The cap counts only healthy games so that a starter on IR this
            # season (Dart, 2026) is not held to a backup's share for good;
            # capping at the raw share scored about the same (MAE 3.41 vs
            # 3.46 games at 2 seasons out).
            hurt = self.total[self.current]
            cap = self.starter[self.current] * self.season_games / np.maximum(self.season_games - hurt, 1.0)
            return np.minimum(last, np.minimum(cap, 1.0))
        if season != self.current:
            return last
        w = np.minimum(self.team_so_far / SO_FAR_GAMES, 1.0)
        so_far = np.where(self.team_so_far > 0, self.full_so_far / np.maximum(self.team_so_far, 1.0), 0.0)
        return (1.0 - w) * last + w * so_far

    def current_full_ratio(self, ratio: np.ndarray) -> np.ndarray:
        """This season's full games per game played for the rest of it: the
        model's ratio, moved toward this season's so far as games are played
        (a backup with only cameo appearances so far keeps making them)."""
        if not self.on:
            return ratio
        w = self.played_so_far / (self.played_so_far + SO_FAR_PLAYED)
        so_far = np.where(self.played_so_far > 0, self.full_so_far / np.maximum(self.played_so_far, 1.0), 0.0)
        return (1.0 - w) * ratio + w * so_far

    def terms(self, season: int) -> np.ndarray | None:
        if not self.on:
            return None
        groups = self.groups.get(season - 1, np.zeros((self.shape[1], len(INJURY_GROUPS))))
        last_total = self.total.get(season - 1, np.zeros(self.shape))
        extra = last_total - groups.sum(axis=1)[None, :]   # projected weeks, body part unknown
        prior = self.total.get(season - 2, np.zeros(self.shape))
        return injury_terms(np.broadcast_to(groups, (*self.shape, groups.shape[1])), prior, extra)

    def record(self, season: int, share: np.ndarray, full: np.ndarray | float = 1.0) -> None:
        """Add a projected season's injury weeks: games missed to injury
        (`share` of the season's games played), and its full-game share
        (`full` of the games played)."""
        if not self.on:
            return
        if season == self.current:
            played = self.remaining * share * self.multiplier
            self.starter[season] = np.minimum((self.full_so_far + played * full) / self.season_games, 1.0)
            healthy_missed = self.remaining * (1.0 - share) * self.share
            status_missed = self.remaining * share * (1.0 - self.multiplier)
            self.total[season] = self.total[season] + healthy_missed + status_missed
            rest = self.remaining * (1.0 - share) * (1.0 - self.share)
            self.inactive[season] = np.minimum((self.inactive_so_far + rest) / self.season_games, 1.0)
        else:
            self.total[season] = self.season_games * (1.0 - share) * self.share
            self.inactive[season] = (1.0 - share) * (1.0 - self.share)
            self.starter[season] = share * full


def _draft_info(tables: PlayerTables, latest: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per player in `latest`: the season his career year 1 is (draft year,
    or first season played if undrafted) and his draft pick (nan if none)."""
    s = latest.select("player_id").join(
        tables.player_static.select("player_id", "draft_year", "draft_pick", "first_season"),
        on="player_id", how="left", maintain_order="left",
    )
    start = s.select(pl.coalesce("draft_year", "first_season").cast(pl.Float64).fill_null(-100.0)).to_series().to_numpy()
    return start, s["draft_pick"].cast(pl.Float64).to_numpy()


@dataclass(frozen=True)
class RookieStart:
    """Players valued before their first NFL season (rookie draft picks,
    value/picks.py). Their rookie season `season` is projected from the
    rookie-season models there instead of the games and survival models,
    which are trained on players who already have a season behind them."""

    season: np.ndarray            # (players,) rookie season
    share: np.ndarray             # (draws, players) share of the rookie season's games played; 0 = did not play
    ratio: np.ndarray | None      # (draws, players) full games per game played in it (positions with full games)
    late: np.ndarray              # (draws, players) P(plays the next season | did not play as a rookie)


@dataclass(frozen=True)
class SeasonTrace:
    """Per draw, player and valued season (seasons[1:]): what went into the value."""

    talent: np.ndarray   # expected points per game played
    games: np.ndarray    # games played
    alive: np.ndarray    # 1 if still in the league
    wins: np.ndarray     # discounted wins added (already times alive)
    full: np.ndarray     # share of games played that are full games (1 where not modelled)


def season_values(
    position: str, inputs: ValueInputs, fmt: LeagueFormat, rng: np.random.Generator,
    talent: np.ndarray, ages: np.ndarray, seasons: np.ndarray, last_season: np.ndarray, player_ids: list[str],
    remaining: np.ndarray, draft_start: np.ndarray | None, draft_pick: np.ndarray | None,
    roles: list[float | None] | None = None, rookie: RookieStart | None = None, trace: bool = False,
) -> tuple[np.ndarray, SeasonTrace | None]:
    """Discounted wins (draws, players) from projected talent (draws,
    players, seasons): survival, games, full games and lineup share season
    by season. `seasons[0]` is the season before the current one; `roles`
    are preseason roles for the short-game chance (`_next_roles`). With
    `rookie`, seasons before each player's rookie season count nothing and
    the rookie season uses its own games and survival draws."""
    clock = inputs.clock
    av = inputs.availability
    repl = inputs.replacement[position][:, None]
    short = inputs.short.get(position)
    short_rate = short.rates(player_ids, roles)[None, :] if short else 0.0
    short_wins = wins_per_game(np.maximum(short.mean_points - repl, 0.0), inputs.sigma) if short else 0.0
    grid = inputs.start.get(position) if inputs.start else None
    mgrid = inputs.marginal.get(position) if inputs.marginal else None
    if mgrid is not None:
        grid, short_wins = None, 0.0   # the loss already counts lineup weeks; cameos lose ~nothing
    alive = np.ones(talent.shape[:2])
    total = np.zeros(talent.shape[:2])
    inj = _InjuryPath(inputs, position, player_ids, remaining, talent.shape[:2])
    if inputs.out_for_season:
        inj.multiplier = np.where(np.isin(player_ids, list(inputs.out_for_season)), 0.0, inj.multiplier)
    if inputs.out_games:
        # Known short absence: misses exactly those games, then counts as healthy
        # (replaces the injury-report cut, which the known weeks supersede).
        k = np.array([inputs.out_games.get(p, -1) for p in player_ids], dtype=float)
        frac = np.maximum(remaining - k, 0.0) / np.maximum(remaining, 1)
        inj.multiplier = np.where(k >= 0, frac, inj.multiplier)
    use_draft = draft_start is not None
    played_rookie = None
    out = [] if trace else None
    for j, season in enumerate(seasons[1:], start=1):
        terms = inj.terms(season)
        ina = inj.inactive_terms(season - 1)
        st = inj.starter_input(season)
        draft = draft_terms(season - draft_start + 1, draft_pick) if use_draft else None  # (players, 2)
        # Survive from the previous season into this one, unless the player
        # has already played in it (or later).
        p_survive = av.survival_prob(position, ages[:, :, j - 1], talent[:, :, j - 1], draft, ina, st)
        if rookie is not None and played_rookie is not None:
            # Into the season after the rookie one: a rookie who never played
            # follows the rookie-season history, not the survival model.
            after = (season == rookie.season + 1)[None, :]
            p_survive = np.where(after & ~played_rookie, rookie.late, p_survive)
        survives = rng.random(alive.shape) < p_survive
        alive = np.where(season <= last_season, alive, alive * survives)
        share = av.games_share(position, ages[:, :, j], talent[:, :, j], rng, terms, draft, ina, st)
        ratio = av.full_ratio(position, ages[:, :, j], talent[:, :, j], terms, draft, ina, st)
        if rookie is not None:
            first = (season == rookie.season)[None, :]
            share = np.where(first, rookie.share, share)
            if ratio is not None and rookie.ratio is not None:
                ratio = np.where(first, rookie.ratio, ratio)
            if first.any():
                played_rookie = np.where(first, rookie.share > 0, False if played_rookie is None else played_rookie)
        if season == clock.current:
            games = share * inj.multiplier * remaining
        else:
            games = share * av.season_games
            if season in inputs.out_future:
                games = np.where(np.isin(player_ids, list(inputs.out_future[season]))[None, :], 0.0, games)
        if mgrid is not None:
            full_wins = wins_per_game(marginal_at(mgrid, talent[:, :, j]), inputs.sigma)
        else:
            full_wins = wins_per_game(np.maximum(talent[:, :, j] - repl, 0.0), inputs.sigma)
        if ratio is not None and season == clock.current:
            ratio = inj.current_full_ratio(ratio)
        if ratio is None:
            inj.record(season, share, 1.0 - short_rate)
            wins = games * ((1.0 - short_rate) * full_wins + short_rate * short_wins)
        else:
            # Full games from their own model; the rest are short appearances.
            inj.record(season, share, ratio)
            wins = games * (ratio * full_wins + (1.0 - ratio) * short_wins)
        if grid is not None:
            # Deep rosters: only the weeks he'd be in a lineup count.
            wins = wins * share_at(grid, talent[:, :, j])
        valued = alive if rookie is None else alive * (season >= rookie.season)[None, :]
        add = fmt.discount ** (season - clock.current) * valued * wins
        total += add
        if out is not None:
            out.append((talent[:, :, j], games, valued, add,
                        np.broadcast_to(1.0 if ratio is None else ratio, games.shape)))
    tr = None
    if out is not None:
        tr = SeasonTrace(*(np.stack([o[k] for o in out], axis=-1) for k in range(5)))
    return total, tr


def position_dwar(
    position: str, r: FitResult, inputs: ValueInputs, tables: PlayerTables,
    fmt: LeagueFormat, cfg: ValueConfig, rng: np.random.Generator,
) -> tuple[pl.DataFrame, np.ndarray]:
    """DWAR draws (draws, players) for one position's active players."""
    latest, total, _ = position_values(position, r, inputs, tables, fmt, cfg, rng)
    return latest, total


def position_values(
    position: str, r: FitResult, inputs: ValueInputs, tables: PlayerTables,
    fmt: LeagueFormat, cfg: ValueConfig, rng: np.random.Generator, trace: bool = False,
) -> tuple[pl.DataFrame, np.ndarray, SeasonTrace | None]:
    """`position_dwar`, plus the season-by-season trace with `trace`
    (value/title.py reads a season's talent and games from it). Same random
    draws either way."""
    clock, pd_ = inputs.clock, inputs.draws[position]
    latest = (
        r.data.ps_keys.with_row_index("ps_idx")
        .with_columns(age_c=pl.Series(r.data.ps_age_c))
        .sort("season").group_by("player_id", maintain_order=True).last()
        .filter(pl.col("season") >= clock.current - 1)
        .join(tables.player_static.select("player_id", "name", "team", "age_at_as_of"), on="player_id", how="left")
        .sort("player_id")
    )
    if latest.is_empty():
        return latest, np.zeros((len(pd_.beta1), 0)), None
    last_season = latest["season"].to_numpy()
    last_age = latest["age_c"].to_numpy() + 26.0
    seasons = np.arange(clock.current - 1, clock.current + cfg.horizon_seasons + 1)
    shift, vol = _situation(position, r, inputs, latest, seasons)
    talent = project_talent(pd_, latest["ps_idx"].to_numpy(), last_season, last_age, seasons, rng, shift, vol)
    remaining = np.array([clock.remaining.get(t, clock.remaining_default) for t in latest["team"].to_list()])
    if pd_.form_dev is not None:
        # The rest of the current season also carries recent form, fading game by game.
        cur = seasons == clock.current
        in_cur = last_season == clock.current
        if cur.any() and in_cur.any():
            ps_idx = latest["ps_idx"].to_numpy()
            form = pd_.form_rest(ps_idx, remaining) + pd_.usage_rest(ps_idx)
            with_form = pd_.expected_points(pd_.latent[:, ps_idx] + form)
            j = int(np.flatnonzero(cur)[0])
            talent[:, :, j] = np.where(in_cur[None], with_form, talent[:, :, j])
    talent = widen(talent, cfg.spread_factor.get(position, 1.0), axis=0)
    if position in cfg.old_star:
        o = cfg.old_star[position]
        keep = keep_rates(tables.player_seasons, position, o.min_age, o.min_ppg, o.min_games, clock.complete)
        last = latest_full_season(tables.player_seasons, latest["player_id"].to_list(), o.min_games)
        talent = pull_back(talent, seasons, clock.current, last, keep, o.min_age, o.min_ppg, o.weight)
    if position in cfg.late_pick:
        lp = cfg.late_pick[position]
        last = latest_full_season(tables.player_seasons, latest["player_id"].to_list(), lp.min_games)
        hit = late_pick.qualifying(last, tables.player_static, lp.min_round, lp.max_career_year, lp.min_ppg)
        talent = late_pick.pull_back(talent, seasons, clock.current,
                                     last["season"].fill_null(0).to_numpy().astype(float), hit, lp.factors)
    ages = last_age[None, :, None] + (seasons[None, None, :] - last_season[None, :, None])
    ages = np.broadcast_to(ages, talent.shape)

    use_draft = position in inputs.availability.draft_survival or position in inputs.availability.draft_games
    draft_start, draft_pick = _draft_info(tables, latest) if use_draft else (None, None)
    total, tr = season_values(
        position, inputs, fmt, rng, talent, ages, seasons, last_season, latest["player_id"].to_list(),
        remaining, draft_start, draft_pick, roles=_next_roles(position, inputs, latest), trace=trace,
    )
    return latest, total, tr


def dwar_table(
    fits: dict[str, FitResult], tables: PlayerTables, schedules: pl.DataFrame,
    fmt: LeagueFormat, cfg: ValueConfig, likelihood: str | Mapping[str, str], seed: int,
    min_plays: Mapping[str, int] | None = None, situation: dict[str, Covariates] | None = None,
    injury_weeks: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict]:
    """The DWAR output table and a summary of the inputs behind it."""
    table, summary, _ = dwar_tables(fits, tables, schedules, fmt, cfg, likelihood, seed, min_plays, situation,
                                    injury_weeks, picks=False)
    return table, summary


def dwar_tables(
    fits: dict[str, FitResult], tables: PlayerTables, schedules: pl.DataFrame,
    fmt: LeagueFormat, cfg: ValueConfig, likelihood: str | Mapping[str, str], seed: int,
    min_plays: Mapping[str, int] | None = None, situation: dict[str, Covariates] | None = None,
    injury_weeks: pl.DataFrame | None = None, picks: bool = True,
):
    """`dwar_table`, plus rookie draft pick values (value/picks.py
    `PickValues`, or None) when `cfg.picks` is set and `picks` is true.
    Picks use their own random stream, so player values do not change."""
    rng = np.random.default_rng(seed)
    inputs = value_inputs(fits, tables, schedules, fmt, cfg, likelihood, rng, min_plays, situation, injury_weeks)
    frames = []
    for p, r in fits.items():
        players, d = position_dwar(p, r, inputs, tables, fmt, cfg, rng)
        if players.is_empty():
            continue
        q = np.percentile(d, PERCENTILES, axis=0)
        frames.append(players.select(
            "player_id", "name", pl.lit(p).alias("position"), age="age_at_as_of", team="team",
            last_season="season",
        ).with_columns(
            dwar_mean=pl.Series(d.mean(axis=0)),
            **{f"dwar_p{pc:02d}": pl.Series(q[k]) for k, pc in enumerate(PERCENTILES)},
        ))
    table = (
        pl.concat(frames)
        # A player fitted at two positions (a switch) keeps the latest one.
        .sort(["last_season", "dwar_mean"], descending=True)
        .unique("player_id", keep="first", maintain_order=True)
        .select(OUTPUT_COLUMNS)
        .sort("dwar_mean", descending=True)
    )
    summary = {
        "current_season": inputs.clock.current,
        "seasons_valued": [inputs.clock.current + k for k in range(cfg.horizon_seasons + 1)],
        "remaining_games_default": inputs.clock.remaining_default,
        "team_score_sd": round(inputs.sigma, 3),
        "points_per_win": round(float(1.0 / wins_per_game(1.0, inputs.sigma)), 2),
        "replacement_level": {
            p: {"mean": round(float(v.mean()), 3), "p05": round(float(np.percentile(v, 5)), 3),
                "p95": round(float(np.percentile(v, 95)), 3)}
            for p, v in inputs.replacement.items()
        },
        "draws": len(next(iter(inputs.draws.values())).beta1),
        "baseline": "waiver wire, lineup weeks only" if inputs.start else "starter replacement",
        "play_rate": {p: round(v, 3) for p, v in (inputs.p_play or {}).items()},
        "lineup_share": {
            p: {f"{q:.0f}ppg": round(float(share_at(g, np.array([q]))[0]), 3) for q in (6, 8, 10, 12, 15)}
            for p, g in (inputs.start or {}).items()
        },
        "rookie_draft_picks": "unavailable in v1",
        "injury_history": inputs.injury is not None,
        "games_talent_knot": {p: round(k, 2) for p, k in inputs.availability.games_knot.items()},
    }
    pick_values = None
    if picks and cfg.picks is not None:
        from dwar.value.picks import pick_values as _pick_values

        pick_values = _pick_values(fits, tables, schedules, inputs, fmt, cfg, dict(min_plays or {}),
                                   np.random.default_rng([seed, 7]))
        summary["rookie_draft_picks"] = {
            "years": sorted(pick_values.picks["pick_year"].unique().to_list()),
            "rounds": fmt.rookie_rounds, "teams": fmt.teams,
            "classes": sorted(pick_values.rookies["draft_year"].unique().to_list()),
            "rookie_season_models": {p: m.n for p, m in pick_values.models.items()},
            "hit_ppg": {p: round(v, 2) for p, v in pick_values.levels["hit"].items()},
            "bust_ppg": {p: round(v, 2) for p, v in pick_values.levels["bust"].items()},
        }
    return table, summary, pick_values
