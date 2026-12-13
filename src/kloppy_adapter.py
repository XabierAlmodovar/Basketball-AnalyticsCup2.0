"""Lightweight duck-typed adapter bridging `kloppy`-style tracking frames to `acb_spatial_pnr`.

Supports standard `kloppy` `Frame` objects (`frame.players_data` mapping `Player -> PlayerData`
with `.coordinates.x/.y`, `player.player_id`, and `player.team.team_id`) without requiring
`kloppy` as a mandatory runtime dependency. Supports both metric (`units="m"`) and imperial
(`units="ft"`) court coordinate systems, converting meters homogeneously via `1 m = 3.28084 ft`.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .spatial_pnr import DEFAULT_GRAVITY, HOOP_X, compute_pick_geometry

M_TO_FT = 3.28084


def _coerce_player_id(raw_id: Any) -> int:
    try:
        return int(raw_id)
    except (TypeError, ValueError):
        digits = "".join(ch for ch in str(raw_id) if ch.isdigit())
        if digits:
            return int(digits)
        raise ValueError(f"Cannot coerce player_id={raw_id!r} to int.")


def _extract_xy(pdata: Any) -> tuple[float, float] | None:
    coords = getattr(pdata, "coordinates", None)
    if coords is None and isinstance(pdata, dict):
        coords = pdata.get("coordinates", pdata)
    if coords is None:
        return None
    if hasattr(coords, "x") and hasattr(coords, "y"):
        x, y = coords.x, coords.y
    elif isinstance(coords, dict) and "x" in coords and "y" in coords:
        x, y = coords["x"], coords["y"]
    elif isinstance(coords, (tuple, list, np.ndarray)) and len(coords) >= 2:
        x, y = coords[0], coords[1]
    else:
        return None
    if x is None or y is None or np.isnan(x) or np.isnan(y):
        return None
    return float(x), float(y)


def _extract_team_id(player: Any) -> Any:
    team = getattr(player, "team", None)
    if team is not None:
        return getattr(team, "team_id", getattr(team, "id", team))
    if isinstance(player, dict):
        return player.get("team_id", player.get("team"))
    return getattr(player, "team_id", None)


def extract_pnr_frame_from_kloppy(
    frame: Any,
    off_team_id: Any,
    units: str = "ft",
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Convert a duck-typed `kloppy` tracking frame into `(off, dfn)` dicts in feet.

    Parameters
    ----------
    frame : kloppy-like Frame
        Object exposing `.players_data` (mapping `Player -> PlayerData` with `.coordinates`).
    off_team_id : Any
        Identifier matching the offensive team's `player.team.team_id`.
    units : {"ft", "m"}, default "ft"
        Coordinate units of the input frame. Metric frames (`"m"`) are scaled by `3.28084`
        so downstream FIBA geometry functions always operate homogeneously in feet.

    Returns
    -------
    off, dfn : tuple of dict[int, tuple[float, float]]
        Dictionaries mapping integer player IDs to `(x_ft, y_ft)` coordinates.
    """
    if units not in ("ft", "m"):
        raise ValueError(f"Unsupported units={units!r}; expected 'ft' or 'm'.")
    scale = M_TO_FT if units == "m" else 1.0

    players_data = getattr(frame, "players_data", None)
    if players_data is None and isinstance(frame, dict):
        players_data = frame.get("players_data")
    if not isinstance(players_data, dict):
        raise TypeError("`frame` must expose a `players_data` mapping (Player -> PlayerData).")

    off: dict[int, tuple[float, float]] = {}
    dfn: dict[int, tuple[float, float]] = {}
    off_key = str(off_team_id)

    for player, pdata in players_data.items():
        xy = _extract_xy(pdata)
        if xy is None:
            continue
        raw_pid = getattr(player, "player_id", player.get("player_id") if isinstance(player, dict) else player)
        pid = _coerce_player_id(raw_pid)
        tid = _extract_team_id(player)
        x_ft, y_ft = xy[0] * scale, xy[1] * scale
        if str(tid) == off_key:
            off[pid] = (x_ft, y_ft)
        else:
            dfn[pid] = (x_ft, y_ft)
    return off, dfn


def compute_kloppy_pick_geometry(
    frame: Any,
    off_team_id: Any,
    handler: int,
    screener: int,
    left_hoop: bool = True,
    units: str = "ft",
    hoop_x_ft: float = HOOP_X,
    bhr_def_id: int | None = None,
    scr_def_id: int | None = None,
    gravity: dict[int, float] | None = None,
    default_gravity: float = DEFAULT_GRAVITY,
) -> dict:
    """Convenience wrapper extracting a `kloppy` frame and computing ex-ante PnR geometry in feet."""
    off, dfn = extract_pnr_frame_from_kloppy(frame, off_team_id=off_team_id, units=units)
    hoop = np.array([-hoop_x_ft if left_hoop else hoop_x_ft, 0.0], dtype=float)
    return compute_pick_geometry(
        off=off,
        dfn=dfn,
        handler=handler,
        screener=screener,
        hoop=hoop,
        bhr_def_id=bhr_def_id,
        scr_def_id=scr_def_id,
        gravity=gravity,
        default_gravity=default_gravity,
    )
