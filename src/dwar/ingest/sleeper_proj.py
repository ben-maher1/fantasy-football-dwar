"""Sleeper's weekly player projections (the consensus baseline for start/sit).

Sleeper serves one projection per player per week from its public API at
``api.sleeper.app/projections/nfl/{season}/{week}?season_type=regular``
(not in the documented v1 API, but keyless and read-only; available from
2018). Each row carries the projecting company, the player's team and
opponent, and projected stats including fantasy points under standard,
half-PPR and PPR scoring.

Past weeks come back as Sleeper last stored them, which is probably the
final pre-game version (it can already know game-day injury news), so as a
benchmark it is, if anything, too strong.

Only a compact table is kept: one parquet per season-week under
``data/raw/sleeper_proj/{season}/``. Past weeks never change, so a cached
file is reused; the current week can be refreshed with ``force=True``.
(ben, 2026-12-16: start/sit plan, stage 1 baseline.)
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from pathlib import Path
from typing import Any

import polars as pl

from dwar.config import data_dir

log = logging.getLogger(__name__)

SOURCE = "sleeper_proj"
URL = "https://api.sleeper.app/projections/nfl/{season}/{week}?season_type=regular"
FIRST_SEASON = 2018
POSITIONS = ("QB", "RB", "WR", "TE")
STATS = ("pts_half_ppr", "pts_ppr", "pts_std", "gp", "pass_att", "rush_att", "rec_tgt", "rec",
         "rush_fd", "rec_fd")


def _get(url: str, tries: int = 4) -> Any:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except Exception:  # noqa: BLE001 - network hiccups: retry with backoff
            if k == tries - 1:
                raise
            time.sleep(2 ** (k + 1))
    return None


def compact(rows: list[dict], season: int, week: int) -> pl.DataFrame:
    """Keep fantasy-position rows and the few fields start/sit uses."""
    out = []
    for r in rows:
        player = r.get("player") or {}
        pos = player.get("position")
        if pos not in POSITIONS:
            continue
        stats = r.get("stats") or {}
        rec = {
            "season": season,
            "week": week,
            "sleeper_id": str(r.get("player_id")),
            "name": " ".join(x for x in (player.get("first_name"), player.get("last_name")) if x),
            "position": pos,
            "team": r.get("team"),
            "opponent": r.get("opponent"),
            "company": r.get("company"),
            "updated_at": r.get("updated_at"),
        }
        for s in STATS:
            v = stats.get(s)
            rec[s] = float(v) if v is not None else None
        out.append(rec)
    schema = {"season": pl.Int32, "week": pl.Int32, "sleeper_id": pl.Utf8, "name": pl.Utf8,
              "position": pl.Utf8, "team": pl.Utf8, "opponent": pl.Utf8, "company": pl.Utf8,
              "updated_at": pl.Int64} | {s: pl.Float64 for s in STATS}
    return pl.DataFrame(out, schema=schema)


def _path(root: Path, season: int, week: int) -> Path:
    return root / SOURCE / str(season) / f"week{week:02d}.parquet"


def pull(season: int, week: int, *, root: Path | None = None, force: bool = False) -> Path:
    """Fetch one week's projections (skipped when cached, unless `force`)."""
    root = root or data_dir() / "raw"
    path = _path(root, season, week)
    if path.exists() and not force:
        return path
    df = compact(_get(URL.format(season=season, week=week)) or [], season, week)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    log.info("sleeper projections %s wk%s: %d rows", season, week, df.height)
    return path


def load(seasons: list[int], weeks: list[int] | None = None, root: Path | None = None) -> pl.DataFrame:
    """Cached projections for these seasons (all cached weeks unless given)."""
    root = root or data_dir() / "raw"
    frames = []
    for s in seasons:
        d = root / SOURCE / str(s)
        for f in sorted(d.glob("week*.parquet")):
            w = int(f.stem[4:])
            if weeks is None or w in weeks:
                frames.append(pl.read_parquet(f))
    return pl.concat(frames) if frames else compact([], 0, 0)
