"""Typed loaders for scoring and league-format YAML configs.

League settings are parameters, not constants (CLAUDE.md rule 3): everything
format-specific comes from `config/` through these models.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return Path(os.environ.get("DWAR_CONFIG_DIR", REPO_ROOT / "config"))


def data_dir() -> Path:
    return Path(os.environ.get("DWAR_DATA_DIR", REPO_ROOT / "data"))


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ScoringConfig(_Frozen):
    """Points per unit of each counting stat. Core fields are required so a
    typo in a YAML file fails instead of silently scoring as zero."""

    name: str
    pass_yd: float
    pass_td: float
    pass_int: float
    pass_2pt: float
    rush_yd: float
    rush_td: float
    rush_2pt: float
    rec: float
    rec_yd: float
    rec_td: float
    rec_2pt: float
    fumble_lost: float
    st_td: float
    # Optional extras; zero unless a format opts in.
    pass_fd: float = 0.0
    rush_fd: float = 0.0
    rec_fd: float = 0.0
    # Long-play bonuses (Sleeper's *_40p): points per 40+ yard completion,
    # passing TD, reception, receiving TD, carry and rushing TD. Counted from
    # play-by-play (features/long_plays.py).
    pass_cmp_40p: float = 0.0
    pass_td_40p: float = 0.0
    rec_40p: float = 0.0
    rec_td_40p: float = 0.0
    rush_40p: float = 0.0
    rush_td_40p: float = 0.0
    # Extra points per reception by position, e.g. TE premium = {"TE": 0.5}.
    rec_bonus_by_position: dict[str, float] = Field(default_factory=dict)
    # Big-game bonuses by stat column, as tiers [[threshold, points], ...]:
    # a game scores the points of the highest tier it reaches, not the sum
    # (Sleeper's "100-199 yards" and "200+ yards" bonuses).
    yardage_bonus: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)


class RosterSettings(_Frozen):
    """Active roster spots (starters + bench) and how a typical team splits
    them by position. Taxi and IR spots hold rookies and injured players and
    are left out. With these set, value is measured against the waiver wire
    and counts only the weeks a player would be in a lineup."""

    bench: int = Field(ge=0)
    by_position: dict[str, int]
    # Positions whose waiver level is points per team game (talent times
    # the share of team games played as full games), not per game played:
    # a waiver backup QB who never starts sets no bar (ben, 2026-11-14).
    weekly: tuple[str, ...] = ()


class LeagueFormat(_Frozen):
    name: str
    scoring: str
    teams: int = Field(gt=1)
    lineup: dict[str, int]
    discount: float = Field(default=0.85, gt=0, le=1)
    roster: RosterSettings | None = None
    rookie_rounds: int = Field(default=5, gt=0)   # rookie draft rounds (ben, 2026-11-14: 5 rounds of `teams`)

    @model_validator(mode="after")
    def _roster_fits(self) -> LeagueFormat:
        if self.roster is not None:
            active = sum(self.lineup.values()) + self.roster.bench
            if sum(self.roster.by_position.values()) != active:
                raise ValueError(f"roster.by_position sums to {sum(self.roster.by_position.values())}, "
                                 f"but starters + bench = {active}")
        return self


class DraftDates(_Frozen):
    """Final day of each NFL Draft, with a conservative fallback for
    unlisted years (see config/draft_dates.yaml)."""

    default_month_day: str = Field(pattern=r"^\d{2}-\d{2}$")
    end_dates: dict[int, date] = Field(default_factory=dict)

    def end_of(self, year: int) -> date:
        if year in self.end_dates:
            return self.end_dates[year]
        return date.fromisoformat(f"{year}-{self.default_month_day}")


class SamplerSettings(_Frozen):
    chains: int = Field(ge=2)
    tune: int = Field(gt=0)
    draws: int = Field(gt=0)


class DiagnosticThresholds(_Frozen):
    max_divergences: int = Field(ge=0)
    max_rhat: float = Field(gt=1)
    min_ess_bulk: float = Field(gt=0)
    min_ess_tail: float = Field(gt=0)


class HistoryPrior(_Frozen):
    """Rookie-prior and age-curve terms learned from a longer, season-level
    history fit and handed to a position's main fit as priors (model/history.py;
    plan "RB rookie prior learned from longer draft history", ben 2026-11-18)."""
    first_season: int = 1999   # earliest season in the history fit
    as_of: date = date(2013, 3, 1)  # history fit sees seasons before this (the main fits' window starts in 2013)
    terms: tuple[Literal["pick", "age"], ...] = ("pick",)  # which groups of terms are handed off
    widen: float = Field(default=1.0, ge=1.0)  # multiply the handed-off SDs


class ModelConfig(_Frozen):
    seed: int
    first_season: int
    positions: tuple[str, ...]
    likelihood: Literal["sqrt_hurdle", "sqrt_hurdle_log", "studentt"]
    # Per-position overrides of `likelihood`.
    likelihood_by_position: dict[str, Literal["sqrt_hurdle", "sqrt_hurdle_log", "studentt"]] = {}
    # Weeks below this many plays (attempts + sacks + carries) are left out
    # of a position's talent fit; they still count as games played.
    min_plays: dict[str, int] = {}
    # Situation factors per position (features/situation.py): level factors
    # shift a season's scoring, range factors widen its yearly step. Empty
    # means none (the step 5 model).
    situation_level: dict[str, tuple[str, ...]] = {}
    situation_range: dict[str, tuple[str, ...]] = {}
    # Per-position age curve (model/talent.py): quadratic (default) or hinge.
    age_curve: dict[str, Literal["quadratic", "hinge", "cubic", "plateau", "talent", "late"]] = {}
    # Usage and early-career terms (model/talent.py), each a list of positions:
    # weekly opportunity points + per-player efficiency, a first-round step in
    # the rookie prior, and career-year growth scaled by draft capital.
    opportunity: tuple[str, ...] = ()
    opportunity_years: int = 0  # >0: opportunity points only in career years 1..n
    rookie_round1: tuple[str, ...] = ()
    growth: tuple[str, ...] = ()
    game_steps: tuple[str, ...] = ()  # talent also steps after every game (model/talent.py)
    game_mode: str = "walk"           # "walk": lasting per-game steps; "form": decaying in-season form
    qb_drift: tuple[str, ...] = ()    # offseason talent drift with the QB rating (model/talent.py)
    eff_drift: tuple[str, ...] = ()   # ... with the player's own yards per target instead (features/efficiency.py; needs qb_drift)
    form_rho: float | dict[str, float | None] | None = None  # hold the form decay rate fixed ("form" mode), per position if a dict; None = estimate it

    def form_rho_for(self, position: str) -> float | None:
        return self.form_rho.get(position) if isinstance(self.form_rho, dict) else self.form_rho
    season_rho: tuple[str, ...] = ()  # talent pulled toward average between seasons (rho_season; random walk otherwise)
    season_rho_mean: Literal["free", "vet"] = "free"  # what season_rho pulls toward
    season_bump: tuple[str, ...] = ()  # a fading per-season bump on top of the lasting level (rho_bump, sigma_bump)
    usage: tuple[str, ...] = ()        # recent carry share + snap-share change shift each game (gamma_usage)
    fill_in: tuple[str, ...] = ()      # + a shift in games the team's lead back missed (features/fill_in.py; needs usage)
    rookie_fluke: tuple[str, ...] = ()  # a rookie season's own boost/dip that does not carry into year 2 (sigma_fluke)
    season_bump_first: bool = True     # False: no bump in a player's first season (starts in his second)
    tau_y3: tuple[str, ...] = ()      # first-round picks' larger offseason step into career year 3 (lam_y3)
    tau_early: tuple[str, ...] = ()   # offseason talent step larger early in a career (model/talent.py lam_tau)
    injury_exits: tuple[str, ...] = ()  # leave injury-exit games out of the fit (features/exits.py)
    young_steps: tuple[str, ...] = ()  # lasting per-game talent steps for young players ("form" mode)
    early_noise: tuple[str, ...] = ()  # a player's first games get extra weekly noise (model/talent.py lam_noise)
    pick_sd: tuple[str, ...] = ()      # rookie prior spread depends on draft capital (sd_pick, sd_undrafted)
    rookie_t: tuple[str, ...] = ()     # Student-t rookie prior deviations (nu_rookie) instead of Normal
    player_spread: tuple[str, ...] = ()  # each player's own weekly spread (tau_spread, spread_z)
    # Offseason drift with the season before's own features, position ->
    # names from model/talent.py FEAT_DRIFT ("big", "big_rookie", "air").
    feat_drift: dict[str, tuple[str, ...]] = {}
    # Rookie prior on a curve in raw pick, floor + bump * exp(-(pick - 1) / k),
    # instead of a line in log pick: position -> k in picks (model/talent.py).
    rookie_curve: dict[str, float] = {}
    rookie_pick_quad: tuple[str, ...] = ()  # rookie prior quadratic in log pick (alpha_pick2; not with rookie_curve)
    rookie_curve_sd: tuple[str, ...] = ()  # ... and its spread varies along the curve (sd_curve; needs rookie_curve)
    # College prospect metrics in the rookie prior, by position (features/prospect.py METRICS).
    prospect: dict[str, tuple[str, ...]] = {}
    history_prior: dict[str, HistoryPrior] = {}  # positions whose rookie prior / age curve come from a history fit
    first_season_by_position: dict[str, int] = {}  # a shorter history window where a position uses one
    tune_by_position: dict[str, int] = {}   # sampler tuning steps where a position needs more than `sampler.tune`
    draws_by_position: dict[str, int] = {}  # sampler draws where a position needs more than `sampler.draws`

    def likelihood_for(self, position: str) -> str:
        return self.likelihood_by_position.get(position, self.likelihood)

    def likelihoods(self) -> dict[str, str]:
        return {p: self.likelihood_for(p) for p in self.positions}
    sampler: SamplerSettings
    diagnostics: DiagnosticThresholds


def uses_situation(cfg: ModelConfig) -> bool:
    return any(cfg.situation_level.values()) or any(cfg.situation_range.values())


class OldStar(_Frozen):
    """Pull-back for old stars' future seasons (value/old_star.py)."""
    min_age: float = 29.0     # age (Sept 1) in his latest full season
    min_ppg: float = 12.0     # PPG in that season
    min_games: int = 8        # games for a season to count as full
    weight: float = Field(default=0.75, ge=0.0, le=1.0)  # share of the way toward the historical rule


class LatePick(_Frozen):
    """Pull-back for productive young late picks (value/late_pick.py)."""
    min_round: int = 3          # drafted in this round or later, or undrafted
    max_career_year: int = 3    # latest full season in career years 1-3
    min_ppg: float = 8.0        # with this PPG or more
    min_games: int = 8          # games for a season to count as full
    factors: tuple[float, ...] = (1.0, 0.85, 0.80)  # talent scale 1, 2, 3+ seasons after it


class Picks(_Frozen):
    """Rookie draft pick values (value/picks.py, plan approved by ben 2026-11-14)."""

    first_class: int = 2013        # earliest NFL class used as a sample of draft-day credentials
    history_first: int = 2006      # earliest class the rookie-season games models learn from
    years: int = Field(default=5, gt=0)  # future rookie drafts valued: next season's and those after
    games_talent_corr: dict[str, float] = {}  # rookie-season games vs talent draws, by position (value/picks.py couple_to_talent)
    talent_scale: dict[str, float] = {}   # multiply rookies' projected talent, by position, to match real careers
    prior_shape: bool = False      # bend the rookie prior's straight line in log pick to the fit's own rookies (value/picks.py)


class Matchups(_Frozen):
    """Rest-of-season NFL matchups and byes in the league title-odds sim
    (value/matchups.py; ben, 2026-11-23)."""
    byes: bool = True                              # a player's bye week is a week out
    effects: dict[str, dict[str, float]] = {}      # position -> {"dvp": .., "home": ..}; others unchanged


class Links(_Frozen):
    """Teammate and opponent links in the league title-odds sim
    (value/links.py; ben, 2026-11-24)."""
    mate: dict[str, float] = {}                    # "QB-WR1" -> weekly correlation within an NFL team
    opp: dict[str, float] = {}                     # "QB-QB" -> across the two teams of a game
    handoffs: dict[str, dict[str, float]] = {}     # out role -> {teammate role: effect on expected points}


class ValueConfig(_Frozen):
    draws: int = Field(gt=0)                 # posterior draws carried into the value layer
    horizon_seasons: int = Field(ge=0)       # full seasons valued after the current one
    qb_fade: tuple[str, ...] = ()            # positions whose QB-drift rating fades toward average in later seasons
    replacement_seasons: int = Field(gt=0)   # recent complete seasons that set replacement level
    pool_min_games: int = Field(ge=1)        # games for a player-season to count in that pool
    calibrate_spread: tuple[str, ...] = ()   # positions whose backtest learns a spread factor
    spread_factor: dict[str, float] = {}     # weekly runs: factor per position (value/spread.py)
    short_by_role: tuple[str, ...] = ()      # positions whose short-game chance depends on preseason role
    injury_history: bool = False             # injury history in the games model + current-status cut
    games_hinge_quantile: float | None = None  # games model: talent stops adding games above this quantile
    games_lagged_talent: bool = False        # games model trained on last season's talent
    survival_first_season: int | None = None  # survival trained on points per game from this season on (else fitted talent)
    draft_survival: tuple[str, ...] = ()     # positions whose survival model has early-career draft terms
    draft_games: tuple[str, ...] = ()        # ... and games model
    inactive_survival: tuple[str, ...] = ()  # positions whose survival model has last season's healthy non-playing share
    inactive_games: tuple[str, ...] = ()     # ... and games model
    starter_survival: tuple[str, ...] = ()   # positions whose survival model has last season's full-game share
    starter_games: tuple[str, ...] = ()      # ... and games model
    with_without: bool = False               # roster formats: value = lineup points a typical team loses without him (test, 2026-11-14)
    full_games: tuple[str, ...] = ()         # positions valued on full games (own model), not games played x short chance
    play_by_rank: int = 0                    # >0: rostered players' weekly play chance by depth rank, from this many recent seasons (ben, 2026-11-20); 0 = one rate per position
    qb_starters: int = 0                     # >0: the best this many rostered QBs are NFL starters (managers swap out benched QBs), all at the top-12 play rate; the rest never play; no waiver QB, an empty QB slot scores 0 (ben, 2026-11-21). 0 = off
    random_deal: bool = False                # with-and-without rosters dealt at random each simulated week, not a snake within each position (ben, 2026-11-21)
    old_star: dict[str, OldStar] = {}
    late_pick: dict[str, LatePick] = {}      # positions whose productive young late picks are pulled back        # positions whose old stars' future seasons are pulled back
    links: Links | None = None               # league title-odds sim only: teammate/opponent weekly links + QB/RB1-out effects; None = off
    matchups: Matchups | None = None           # league title-odds sim only: rest-of-season matchups + byes; None = off
    picks: Picks | None = None               # rookie draft pick values (value/picks.py); None = not valued


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open() as f:
        return yaml.safe_load(f)


def load_scoring(name: str) -> ScoringConfig:
    return ScoringConfig(**_read_yaml(config_dir() / "scoring" / f"{name}.yaml"))


def load_format(name: str) -> LeagueFormat:
    return LeagueFormat(**_read_yaml(config_dir() / "formats" / f"{name}.yaml"))


def load_out_for_season(season: int, news_as_of: date) -> frozenset[str]:
    """Player ids known (by `news_as_of`) to miss the rest of `season`
    (config/out_for_season.yaml entries without `weeks`)."""
    return frozenset(pid for pid, weeks in _out_rows(season, news_as_of) if weeks is None)


def load_out_weeks(season: int, news_as_of: date) -> dict[str, tuple[int, ...]]:
    """Player ids known (by `news_as_of`) to miss only some weeks of `season`
    (entries in config/out_for_season.yaml with `weeks`; ben, 2026-12-01),
    mapped to those weeks. Later games count as usual."""
    return {pid: weeks for pid, weeks in _out_rows(season, news_as_of) if weeks is not None}


def _out_rows(season: int, news_as_of: date) -> list[tuple[str, tuple[int, ...] | None]]:
    path = REPO_ROOT / "config" / "out_for_season.yaml"
    if not path.exists():
        return []
    rows = (yaml.safe_load(path.read_text()) or {}).get("players") or []
    return [
        (str(r["player_id"]), None if r.get("weeks") is None else tuple(int(w) for w in r["weeks"]))
        for r in rows
        if int(r["season"]) == season and date.fromisoformat(str(r["known_on"])) <= news_as_of
    ]


def load_draft_dates() -> DraftDates:
    return DraftDates(**_read_yaml(config_dir() / "draft_dates.yaml"))


def load_model_config() -> ModelConfig:
    return ModelConfig(**_read_yaml(config_dir() / "model.yaml"))


def load_value_config() -> ValueConfig:
    return ValueConfig(**_read_yaml(config_dir() / "value.yaml"))
