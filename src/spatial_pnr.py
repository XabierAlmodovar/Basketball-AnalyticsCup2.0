"""Spatial pick-and-roll features for SkillCorner Open Data Basketball (ACB 2025/26).

One row per `picks` event, combining
  * geometric features measured on the tracking frame of the pick, and
  * outcome labels from events of the same chance that happen at/after the pick.

Coordinates: feet, origin at court centre, hoops at x = +-41.75, tracking at 25 FPS.

Usage:  py src/spatial_pnr.py            (all games under data/matches)
        py src/spatial_pnr.py 184439     (subset)
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MATCHES_DIR = ROOT / "data" / "matches"
OUT_PATH = ROOT / "data" / "processed" / "picks_spatial_features.parquet"
GRAVITY_PATH = ROOT / "data" / "processed" / "shooter_gravity.json"
ALIAS_PATH = ROOT / "data" / "player_id_aliases.csv"
DEFAULT_GRAVITY = 50.0
ADV_WINDOW = 125                # frames (5.0 s) after the pick for advantage labels

FPS = 25
HOOP_X = 41.75
LONG_CLOSEOUT_FT = 12.0
OPEN_LEVELS = {"open", "light"}
POST_WINDOW = FPS               # 1 s after the pick
POSS_STRIDE = 10                # frame stride used to detect the attacking hoop
SMOOTH_WIN = 5                  # moving-average window (frames) for speed
MIN_SPEED_FRAMES = 15           # minimum valid frames to report speed


# --------------------------------------------------------------------------- loading
def load_gravity() -> dict[int, float]:
    with open(GRAVITY_PATH, encoding="utf-8") as f:
        g = {int(k): float(v) for k, v in json.load(f).items()}
    if ALIAS_PATH.exists():
        al = pd.read_csv(ALIAS_PATH)
        for pid, cid in zip(al["player_id"], al["canonical_player_id"]):
            if int(cid) in g and int(pid) not in g:
                g[int(pid)] = g[int(cid)]
    return g


def load_events(game_id: str) -> tuple[dict[str, pd.DataFrame], dict]:
    d = MATCHES_DIR / game_id
    with open(d / f"{game_id}_dynamic_events.json", encoding="utf-8") as f:
        ev = {k: pd.DataFrame(v) for k, v in json.load(f).items()}
    with open(d / f"{game_id}_game_data.json", encoding="utf-8") as f:
        gd = json.load(f)
    return ev, gd


def read_frames(path: Path, needed: set[int]) -> dict[int, dict]:
    """Stream the gz JSONL and JSON-parse only lines whose frameIdx is in `needed`.

    Each parsed frame is reduced to {'t': wallClock, 'home': {pid: (x, y, speed, det, err)},
    'away': {...}}. Dead-time frames (no players) are kept with empty dicts.
    """
    out: dict[int, dict] = {}
    last = max(needed) if needed else -1
    with gzip.open(path, "rb") as f:
        for line in f:
            # lines start with: {"frameIdx": 123, ...
            try:
                idx = int(line[12:line.index(b",")])
            except ValueError:
                continue
            if idx in needed:
                r = json.loads(line)
                out[idx] = {
                    "t": r["wallClock"],
                    "home": _side(r.get("homePlayers")),
                    "away": _side(r.get("awayPlayers")),
                }
            elif idx > last:
                break
    return out


def _side(players) -> dict[int, tuple]:
    res = {}
    for p in players or []:
        xyz = p.get("xyz")
        if not xyz:
            continue
        res[int(p["playerId"])] = (
            float(xyz[0]), float(xyz[1]), float(p.get("speed") or np.nan),
            int(p.get("isDetected") or 0), float(p.get("predError") if p.get("predError") is not None else np.nan),
        )
    return res


# --------------------------------------------------------------------------- geometry
def point_segment_dist(p, a, b) -> float:
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0 else float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def angle_deg(v1, v2) -> float:
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def hull_area(pts: np.ndarray) -> float:
    """Convex hull area (scipy if available, shoelace for the 3-point triangle fallback)."""
    if len(pts) < 3:
        return np.nan
    try:
        from scipy.spatial import ConvexHull
        return float(ConvexHull(pts).volume)  # in 2-D .volume is the area
    except Exception:  # collinear points / scipy missing
        return 0.0


def mean_pairwise(pts: np.ndarray) -> float:
    n = len(pts)
    if n < 2:
        return np.nan
    d = [np.linalg.norm(pts[i] - pts[j]) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(d))


def attacking_hoop_sign(frames: dict[int, dict], off_side: str, f0: int, f1: int) -> float:
    """+1 if the offense attacks the +x hoop, -1 otherwise, from the median over the
    possession of the offense's mean x (sampled every POSS_STRIDE frames)."""
    xs = []
    for fr in range(f0, f1 + 1, POSS_STRIDE):
        pl = frames.get(fr, {}).get(off_side)
        if pl and len(pl) >= 3:
            xs.append(np.mean([v[0] for v in pl.values()]))
    if not xs:
        return np.nan
    return 1.0 if np.median(xs) > 0 else -1.0


def handler_speed_post(frames: dict[int, dict], side: str, pid: int, f: int) -> float:
    """Mean speed (ft/s) of `pid` over frames f..f+25 from lightly smoothed positions."""
    fr_idx, xs, ys = [], [], []
    for k in range(f, f + POST_WINDOW + 1):
        v = frames.get(k, {}).get(side, {}).get(pid)
        if v is not None:
            fr_idx.append(k); xs.append(v[0]); ys.append(v[1])
    if len(fr_idx) < MIN_SPEED_FRAMES:
        return np.nan
    grid = np.arange(fr_idx[0], fr_idx[-1] + 1)
    x = np.interp(grid, fr_idx, xs)
    y = np.interp(grid, fr_idx, ys)
    if len(grid) >= SMOOTH_WIN + 2:
        k = np.ones(SMOOTH_WIN) / SMOOTH_WIN
        x, y = np.convolve(x, k, mode="valid"), np.convolve(y, k, mode="valid")
    step = np.hypot(np.diff(x), np.diff(y))
    return float(step.mean() * FPS) if len(step) else np.nan


# --------------------------------------------------------------------------- labels
def _after(df: pd.DataFrame, col: str, frame_min: int) -> pd.DataFrame:
    return df[df[col] >= frame_min] if len(df) else df


def build_labels(pick: pd.Series, ev: dict[str, pd.DataFrame], idx: dict) -> dict:
    """Outcome of the chance from the pick onwards (same chanceId, event frame >= pick frame).
    Points come exclusively from shots + free_throws."""
    cid, team, f = pick.chanceId, pick.offTeamId, int(pick.frame)
    f_end = f + ADV_WINDOW
    sh = idx["shots"].get(cid, pd.DataFrame())
    ft = idx["free_throws"].get(cid, pd.DataFrame())
    dr = idx["drives"].get(cid, pd.DataFrame())
    co = idx["closeouts"].get(cid, pd.DataFrame())
    if len(sh):
        sh = sh[(sh.offTeamId == team) & (sh.startFrame >= f)]
    if len(ft):
        ft = ft[(ft.offTeamId == team) & (ft.frame >= f)]
    # advantage labels: attacking team events within [pick frame, pick frame + 125] in the same chance
    sh_w = sh[sh.startFrame <= f_end] if len(sh) else sh
    if len(dr):
        dr = dr[(dr.offTeamId == team) & (dr.startFrame >= f) & (dr.startFrame <= f_end)]
    if len(co):
        co = co[(co.offTeamId == team) & (co.startFrame >= f) & (co.startFrame <= f_end)]

    pts = 0
    if len(sh):
        made = sh[sh.outcome == True]
        pts += int(np.where(made.three.astype(bool), 3, 2).sum())
    if len(ft):
        pts += int((ft.outcome == True).sum())
    led_shot = bool(len(sh))
    led_open = bool(len(sh) and sh_w.contestLevel.isin(OPEN_LEVELS).any())
    led_drive = bool(len(dr))
    led_long = bool(len(co) and (co.startDistance > LONG_CLOSEOUT_FT).any())
    return dict(
        pts_scored=pts, led_to_shot=led_shot, led_to_open_shot=led_open,
        led_to_drive=led_drive, led_to_long_closeout=led_long,
        is_advantage_created=bool(led_open or led_drive or led_long),
    )


# --------------------------------------------------------------------------- per game
def process_game(game_id: str, gravity: dict[int, float] | None = None) -> pd.DataFrame:
    gravity = load_gravity() if gravity is None else gravity
    grav = lambda pid: gravity.get(int(pid), DEFAULT_GRAVITY)
    ev, gd = load_events(game_id)
    picks = ev["picks"].copy()
    if picks.empty:
        return pd.DataFrame()
    poss = ev["possessions"].set_index("id")
    chances = ev["chances"].set_index("id")
    home_id = gd["homeTeam"]["teamId"]

    # joins by chanceId for outcome events (pre-grouped for speed)
    idx = {k: {cid: g for cid, g in ev[k].groupby("chanceId")} if len(ev[k]) else {}
           for k in ("shots", "free_throws", "drives", "closeouts")}

    # frames to read: pick window + sampled frames of each possession (hoop detection)
    needed: set[int] = set()
    for f in picks.frame.astype(int):
        needed.update(range(f, f + POST_WINDOW + 1))
    for pid_ in picks.possessionId.unique():
        p = poss.loc[pid_]
        if "leftHoop" in p and not pd.isna(p.leftHoop):
            continue                 # leftHoop is the primary reference; sampling only for the fallback
        needed.update(range(int(p.startFrame), int(p.endFrame) + 1, POSS_STRIDE))
    frames = read_frames(MATCHES_DIR / game_id / f"{game_id}_tracking_data.jsonl.gz", needed)

    hoop_cache: dict[tuple, float] = {}
    rows = []
    for pk in picks.itertuples(index=False):
        pk = pd.Series(pk._asdict())
        f = int(pk.frame)
        off_side = "home" if pk.offTeamId == home_id else "away"
        def_side = "away" if off_side == "home" else "home"
        handler = int(pk.get("ballhandlerId", pk.get("ballHandlerId")))
        screener = int(pk.screenerId)
        p = poss.loc[pk.possessionId]
        ch = chances.loc[pk.chanceId]

        row = dict(
            gameId=game_id, pickId=pk.id, chanceId=pk.chanceId, possessionId=pk.possessionId,
            period=pk.period, frame=f, gameClock=pk.gameClock, shotClock=pk.shotClock,
            offTeamId=pk.offTeamId, defTeamId=pk.defTeamId, handlerId=handler, screenerId=screener,
            direct=pk.direct, handoffPick=pk.handoffPick, locationType=pk.locationType,
            bhrDefType=pk.bhrDefType, scrDefType=pk.scrDefType,
            chance_usable=ch.usable, chance_quality=ch.qualityIndex,
            pick_x=pk.location[0], pick_y=pk.location[1],
        )
        row.update(build_labels(pk, ev, idx))

        fr = frames.get(f, {})
        off, dfn = fr.get(off_side, {}), fr.get(def_side, {})
        ok = len(off) >= 5 and len(dfn) >= 5 and handler in off and screener in off
        row["has_tracking"] = bool(ok)
        if not ok:                       # dead-time / missing frame: keep the row, features NaN
            rows.append(row)
            continue

        # hoop the offense attacks (median of offense mean-x over the possession)
        if "leftHoop" in p and not pd.isna(p.leftHoop):
            sign = -1.0 if bool(p.leftHoop) else 1.0          # primary: possessions.leftHoop
            row["hoop_source"] = "leftHoop"
        else:                                                  # fallback: mean offensive position
            key = (pk.possessionId, off_side)
            if key not in hoop_cache:
                hoop_cache[key] = attacking_hoop_sign(frames, off_side, int(p.startFrame), int(p.endFrame))
            sign = hoop_cache[key]
            if np.isnan(sign):
                sign = 1.0 if np.mean([v[0] for v in off.values()]) > 0 else -1.0
            row["hoop_source"] = "mean_position"
        hoop = np.array([sign * HOOP_X, 0.0])
        row["attack_hoop_x"] = hoop[0]

        xy = lambda d, i: np.array(d[i][:2])
        h_xy, s_xy = xy(off, handler), xy(off, screener)

        # defenders: tracked ids if present in frame, else nearest rival
        def pick_def(def_id, target_xy, exclude=()):
            if def_id is not None and not pd.isna(def_id) and int(def_id) in dfn:
                return int(def_id), True
            cands = [(np.linalg.norm(xy(dfn, d) - target_xy), d) for d in dfn if d not in exclude]
            return min(cands)[1], False

        bhr_def, bhr_given = pick_def(pk.get("ballhandlerDefId"), h_xy)
        scr_def, scr_given = pick_def(pk.get("screenerDefId"), s_xy, exclude=(bhr_def,))
        row.update(bhr_def_id=bhr_def, scr_def_id=scr_def,
                   bhr_def_from_events=bhr_given, scr_def_from_events=scr_given)

        others_off = [i for i in off if i not in (handler, screener)]
        others_def = [i for i in dfn if i not in (bhr_def, scr_def)]

        row["dist_to_basket"] = float(np.linalg.norm(h_xy - hoop))
        row["bhr_def_dist"] = float(np.linalg.norm(h_xy - xy(dfn, bhr_def)))
        row["scr_def_dist"] = float(np.linalg.norm(s_xy - xy(dfn, scr_def)))
        row["handler_screener_dist"] = float(np.linalg.norm(h_xy - s_xy))
        row["screen_angle_deg"] = angle_deg(hoop - s_xy, h_xy - s_xy)
        row["min_help_dist"] = (min(point_segment_dist(xy(dfn, d), h_xy, hoop) for d in others_def)
                                if others_def else np.nan)
        pts = np.array([xy(off, i) for i in others_off])
        row["offball_spacing_hull_area"] = hull_area(pts)
        row["offball_spacing_mean_dist"] = mean_pairwise(pts)
        row["handler_speed_post_1s"] = handler_speed_post(frames, off_side, handler, f)

        # gravity of shooters (default 50 if the player is not in the dictionary)
        row["offball_gravity_mean"] = float(np.mean([grav(i) for i in others_off]))
        if others_def and others_off:
            help_def = min(others_def, key=lambda d: point_segment_dist(xy(dfn, d), h_xy, hoop))
            near_att = min(others_off, key=lambda i: np.linalg.norm(xy(off, i) - xy(dfn, help_def)))
            row["help_defender_id"] = help_def
            row["help_nearest_attacker_id"] = near_att
            row["help_defender_gravity"] = grav(near_att)
            row["effective_help_cost"] = row["help_defender_gravity"] / (row["min_help_dist"] + 1.0)

        # tracking quality at the pick frame
        allv = list(off.values()) + list(dfn.values())
        row["mean_pred_error_frame"] = float(np.nanmean([v[4] for v in allv]))
        inv = [off[handler], off[screener], dfn[bhr_def], dfn[scr_def]]
        row["involved_pred_error"] = float(np.nanmean([v[4] for v in inv]))
        row["involved_detected_frac"] = float(np.mean([v[3] for v in inv]))
        rows.append(row)
    return pd.DataFrame(rows)


def build_dataset(game_ids: list[str] | None = None) -> pd.DataFrame:
    game_ids = game_ids or sorted(p.name for p in MATCHES_DIR.iterdir() if p.is_dir())
    gravity = load_gravity()
    parts = []
    for g in game_ids:
        t = time.time()
        df = process_game(g, gravity=gravity)
        print(f"  game {g}: {len(df):4d} picks, {df.has_tracking.mean():.1%} with tracking ({time.time() - t:.1f}s)")
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main(games: list[str] | None = None) -> pd.DataFrame:
    t0 = time.time()
    print("Processing games...")
    df = build_dataset(games)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)

    print(f"\nTotal: {len(df)} picks, {df.gameId.nunique()} games, {df.shape[1]} columns, "
          f"{time.time() - t0:.1f}s -> {OUT_PATH}")
    print(f"has_tracking: {df.has_tracking.mean():.1%} | "
          f"mean_pred_error_frame median: {df.mean_pred_error_frame.median():.2f} ft")
    print("hoop source:", df.hoop_source.value_counts().to_dict() if "hoop_source" in df else "n/a")
    print(f"advantage window: {ADV_WINDOW} frames ({ADV_WINDOW / FPS:.1f}s)")
    lab = ["led_to_shot", "led_to_open_shot", "led_to_drive", "led_to_long_closeout", "is_advantage_created"]
    print("\nLabel rates (all picks):\n", df[lab].mean().round(3).to_string())
    print("pts_scored mean:", round(df.pts_scored.mean(), 3))
    g = (df.groupby("bhrDefType", dropna=False)
           .agg(n=("pickId", "size"), advantage_rate=("is_advantage_created", "mean"),
                open_shot=("led_to_open_shot", "mean"), pts_per_pick=("pts_scored", "mean"))
           .round(3).sort_values("n", ascending=False))
    print("\nis_advantage_created by bhrDefType:\n", g.to_string())
    feats = ["dist_to_basket", "bhr_def_dist", "scr_def_dist", "screen_angle_deg", "min_help_dist",
             "offball_spacing_hull_area", "offball_spacing_mean_dist", "handler_speed_post_1s",
             "offball_gravity_mean", "help_defender_gravity", "effective_help_cost"]
    print("\nFeature summary:\n", df[feats].describe().T[["count", "mean", "50%", "min", "max"]].round(2).to_string())
    return df


if __name__ == "__main__":
    main(sys.argv[1:] or None)
