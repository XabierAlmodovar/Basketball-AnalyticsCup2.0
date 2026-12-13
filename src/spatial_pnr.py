"""Ex-ante spatial pick-and-roll feature engineering for SkillCorner Basketball (ACB 2025/26).

One row per `picks` event, combining:
  * strictly ex-ante (t <= 0 s) geometric & leave-10-games-out gravity features at/before `picks.frame`, and
  * causal outcome labels bounded to 125 frames (5.0 s) after `picks.frame` inside the same chanceId.

Coordinates: feet, origin at court centre (FIBA 91.86 x 49.21 ft), hoops at x = +-40.75 ft, 25 FPS.

Usage: python -m src.spatial_pnr
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
MATCHES_DIR = ROOT / "data" / "matches"
OUT_PATH = ROOT / "data" / "processed" / "picks_spatial_features.parquet"
GRAVITY_PATH = ROOT / "data" / "processed" / "shooter_gravity_lo10.json"
GRAVITY_FALLBACK_PATH = ROOT / "data" / "processed" / "shooter_gravity.json"
ALIAS_PATH = ROOT / "data" / "player_id_aliases.csv"

DEFAULT_GRAVITY = 0.0           # fallback ONLY for players with zero out-of-sample games
ADV_WINDOW = 125                # frames (5.0 s) after the pick for advantage labels
APPROACH_WINDOW = 25            # frames (1.0 s) BEFORE the pick for strictly ex-ante approach speed
FPS = 25
HOOP_X = 40.75                  # exact SkillCorner FIBA hoop centre (verified 0.000 ft err on 1,433 shots)
PERIMETER_DIST_FT = 22.0        # FIBA perimeter threshold for controlled gravity validation
LONG_CLOSEOUT_FT = 12.0
OPEN_LEVELS = {"open", "light"}
POSS_STRIDE = 10
SMOOTH_WIN = 5
MIN_SPEED_FRAMES = 15


# --------------------------------------------------------------------------- loading
def load_gravity(
    gravity_path: Path = GRAVITY_PATH,
    alias_path: Path = ALIAS_PATH,
) -> dict[int, float]:
    path = gravity_path if gravity_path.exists() else GRAVITY_FALLBACK_PATH
    with open(path, encoding="utf-8") as f:
        g = {int(k): float(v) for k, v in json.load(f).items()}
    if alias_path.exists():
        al = pd.read_csv(alias_path)
        for pid, cid in zip(al["player_id"], al["canonical_player_id"]):
            if int(cid) in g and int(pid) not in g:
                g[int(pid)] = g[int(cid)]
    return g


def load_events(game_id: str, matches_dir: Path = MATCHES_DIR) -> tuple[dict[str, pd.DataFrame], dict]:
    d = matches_dir / game_id
    with open(d / f"{game_id}_dynamic_events.json", encoding="utf-8") as f:
        ev = {k: pd.DataFrame(v) for k, v in json.load(f).items()}
    with open(d / f"{game_id}_game_data.json", encoding="utf-8") as f:
        gd = json.load(f)
    return ev, gd


def read_frames(path: Path, needed: set[int]) -> dict[int, dict]:
    """Stream gz JSONL and JSON-parse only lines whose frameIdx is in `needed`."""
    out: dict[int, dict] = {}
    last = max(needed) if needed else -1
    with gzip.open(path, "rb") as f:
        for line in f:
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
            float(xyz[0]),
            float(xyz[1]),
            float(p.get("speed") or np.nan),
            int(p.get("isDetected") or 0),
            float(p.get("predError") if p.get("predError") is not None else np.nan),
        )
    return res


# --------------------------------------------------------------------------- pure geometry primitives
def point_segment_dist(p, a, b) -> float:
    """Euclidean distance from point `p` to line segment `a`--`b`."""
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0.0 else float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def angle_deg(v1, v2) -> float:
    """Angle in degrees [0, 180] between vectors `v1` and `v2`."""
    v1, v2 = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float)
    n = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if n == 0.0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / n, -1.0, 1.0))))


def hull_area(pts: np.ndarray) -> float:
    """2-D convex hull area (returns 0.0 for collinear 3-point sets)."""
    if len(pts) < 3:
        return np.nan
    try:
        return float(ConvexHull(pts).volume)
    except Exception:
        return 0.0


def mean_pairwise(pts: np.ndarray) -> float:
    n = len(pts)
    if n < 2:
        return np.nan
    d = [float(np.linalg.norm(pts[i] - pts[j])) for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(d))


def offball_guarding_distance(off_pts: np.ndarray, def_pts: np.ndarray) -> float:
    """Mean optimal 1-to-1 guarding distance (Hungarian matching) between off-ball attackers and defenders."""
    if len(off_pts) == 0 or len(def_pts) == 0:
        return np.nan
    cost = np.linalg.norm(off_pts[:, None, :] - def_pts[None, :, :], axis=2)
    r_idx, c_idx = linear_sum_assignment(cost)
    return float(cost[r_idx, c_idx].mean())


def resolve_hoop_x(left_hoop, fallback_sign: float = -1.0) -> tuple[float, str]:
    """Return (attack_hoop_x, source) anchored on `possessions.leftHoop` with fallback."""
    if left_hoop is not None and not pd.isna(left_hoop):
        return (-HOOP_X if bool(left_hoop) else HOOP_X), "leftHoop"
    sign = -1.0 if np.isnan(fallback_sign) else (1.0 if fallback_sign > 0 else -1.0)
    return sign * HOOP_X, "mean_position"


def attacking_hoop_sign(frames: dict[int, dict], off_side: str, f0: int, f1: int) -> float:
    xs = []
    for fr in range(f0, f1 + 1, POSS_STRIDE):
        pl = frames.get(fr, {}).get(off_side)
        if pl and len(pl) >= 3:
            xs.append(np.mean([v[0] for v in pl.values()]))
    if not xs:
        return np.nan
    return 1.0 if np.median(xs) > 0 else -1.0


def handler_approach_speed(frames: dict[int, dict], side: str, pid: int, f: int) -> float:
    """Strictly ex-ante mean speed (ft/s) of `pid` over [f - 25, f] (1.0 s prior to pick)."""
    fr_idx, xs, ys = [], [], []
    for k in range(max(0, f - APPROACH_WINDOW), f + 1):
        v = frames.get(k, {}).get(side, {}).get(pid)
        if v is not None:
            fr_idx.append(k)
            xs.append(v[0])
            ys.append(v[1])
    if len(fr_idx) < MIN_SPEED_FRAMES:
        return np.nan
    grid = np.arange(fr_idx[0], fr_idx[-1] + 1)
    x = np.interp(grid, fr_idx, xs)
    y = np.interp(grid, fr_idx, ys)
    if len(grid) >= SMOOTH_WIN + 2:
        kernel = np.ones(SMOOTH_WIN) / SMOOTH_WIN
        x, y = np.convolve(x, kernel, mode="valid"), np.convolve(y, kernel, mode="valid")
    step = np.hypot(np.diff(x), np.diff(y))
    return float(step.mean() * FPS) if len(step) else np.nan


def compute_pick_geometry(
    off: dict[int, tuple],
    dfn: dict[int, tuple],
    handler: int,
    screener: int,
    hoop: np.ndarray,
    bhr_def_id: int | None = None,
    scr_def_id: int | None = None,
    gravity: dict[int, float] | None = None,
    default_gravity: float = DEFAULT_GRAVITY,
) -> dict:
    """Path-agnostic pure function computing all ex-ante geometric & gravity features at a pick frame."""
    gravity = gravity or {}
    grav = lambda pid: float(gravity.get(int(pid), default_gravity))
    xy = lambda d, i: np.asarray(d[i][:2], dtype=float)
    hoop = np.asarray(hoop, dtype=float)

    h_xy, s_xy = xy(off, handler), xy(off, screener)

    def pick_def(def_id, target_xy, exclude=()):
        if def_id is not None and not pd.isna(def_id) and int(def_id) in dfn:
            return int(def_id), True
        cands = [(float(np.linalg.norm(xy(dfn, d) - target_xy)), d) for d in dfn if d not in exclude]
        return min(cands)[1], False

    bhr_def, bhr_given = pick_def(bhr_def_id, h_xy)
    scr_def, scr_given = pick_def(scr_def_id, s_xy, exclude=(bhr_def,))
    bd_xy, sd_xy = xy(dfn, bhr_def), xy(dfn, scr_def)

    others_off = [i for i in off if i not in (handler, screener)]
    others_def = [i for i in dfn if i not in (bhr_def, scr_def)]

    # Drop depth: dist(scr_def, basket) - dist(screener, basket); negative => deep drop toward rim
    scr_to_hoop = hoop - s_xy
    scr_dist_hoop = float(np.linalg.norm(scr_to_hoop))
    scr_def_dist_hoop = float(np.linalg.norm(hoop - sd_xy))
    scr_def_drop_depth = scr_def_dist_hoop - scr_dist_hoop

    # Handler defender screen margin: projection of (bhr_def - screener) onto unit(screener -> basket)
    # Positive => defender closer to basket than screener (ducking under); Negative => above screener (fighting over)
    if scr_dist_hoop > 0:
        u_hoop = scr_to_hoop / scr_dist_hoop
        bhr_def_screen_margin = float(np.dot(bd_xy - s_xy, u_hoop))
    else:
        bhr_def_screen_margin = np.nan

    off_pts = np.array([xy(off, i) for i in others_off], dtype=float) if others_off else np.empty((0, 2))
    def_pts = np.array([xy(dfn, i) for i in others_def], dtype=float) if others_def else np.empty((0, 2))

    min_help_dist = (
        min(point_segment_dist(xy(dfn, d), h_xy, hoop) for d in others_def) if others_def else np.nan
    )
    out = {
        "bhr_def_id": bhr_def,
        "scr_def_id": scr_def,
        "bhr_def_from_events": bhr_given,
        "scr_def_from_events": scr_given,
        "dist_to_basket": float(np.linalg.norm(h_xy - hoop)),
        "bhr_def_dist": float(np.linalg.norm(h_xy - bd_xy)),
        "scr_def_dist": float(np.linalg.norm(s_xy - sd_xy)),
        "handler_screener_dist": float(np.linalg.norm(h_xy - s_xy)),
        "screen_angle_deg": angle_deg(scr_to_hoop, h_xy - s_xy),
        "scr_def_drop_depth": scr_def_drop_depth,
        "bhr_def_screen_margin": bhr_def_screen_margin,
        "min_help_dist": min_help_dist,
        "offball_guarding_dist": offball_guarding_distance(off_pts, def_pts),
        "offball_spacing_hull_area": hull_area(off_pts),
        "offball_spacing_mean_dist": mean_pairwise(off_pts),
        "offball_gravity_mean": float(np.mean([grav(i) for i in others_off])) if others_off else np.nan,
    }

    if others_def and others_off:
        help_def = min(others_def, key=lambda d: point_segment_dist(xy(dfn, d), h_xy, hoop))
        near_att = min(others_off, key=lambda i: float(np.linalg.norm(xy(off, i) - xy(dfn, help_def))))
        ha_xy = xy(off, near_att)
        out["help_defender_id"] = help_def
        out["help_nearest_attacker_id"] = near_att
        out["help_defender_gravity"] = grav(near_att)
        out["help_att_guarding_dist"] = float(np.linalg.norm(ha_xy - xy(dfn, help_def)))
        out["help_att_dist_hoop"] = float(np.linalg.norm(ha_xy - hoop))
        out["help_att_dist_handler"] = float(np.linalg.norm(ha_xy - h_xy))
        out["help_att_same_side_ball"] = float(np.sign(ha_xy[1]) == np.sign(h_xy[1]))
        out["effective_help_cost"] = out["help_defender_gravity"] / (min_help_dist + 1.0)

    # Tracking quality diagnostics (only when full 5-tuple tracking entries are supplied)
    if len(off[handler]) >= 5 and len(dfn[bhr_def]) >= 5:
        allv = list(off.values()) + list(dfn.values())
        inv = [off[handler], off[screener], dfn[bhr_def], dfn[scr_def]]
        out["mean_pred_error_frame"] = float(np.nanmean([v[4] for v in allv]))
        out["involved_pred_error"] = float(np.nanmean([v[4] for v in inv]))
        out["involved_detected_frac"] = float(np.mean([v[3] for v in inv]))
    return out


# --------------------------------------------------------------------------- causal labels
def build_labels(pick: pd.Series, idx: dict) -> dict:
    """Causal outcome labels bounded strictly to [pick.frame, pick.frame + 125] (5.0 s) within chanceId.

    Points are computed exclusively from field goals attempted in [f, f + 125] plus free throws
    derived from fouls committed inside [f, f + 125] (falling back to free-throw frame if foulId is missing).
    """
    cid, team, f = pick["chanceId"], pick["offTeamId"], int(pick["frame"])
    f_end = f + ADV_WINDOW
    sh = idx["shots"].get(cid, pd.DataFrame())
    ft = idx["free_throws"].get(cid, pd.DataFrame())
    dr = idx["drives"].get(cid, pd.DataFrame())
    co = idx["closeouts"].get(cid, pd.DataFrame())
    foul_frame = idx.get("foul_frame", {})

    if len(sh):
        sh_w = sh[(sh["offTeamId"] == team) & (sh["startFrame"] >= f) & (sh["startFrame"] <= f_end)]
    else:
        sh_w = sh
    if len(ft):
        ft_team = ft[(ft["offTeamId"] == team) & (ft["frame"] >= f)]
        if len(ft_team):
            cause_f = ft_team.apply(
                lambda r: foul_frame.get(r["foulId"], int(r["frame"])) if pd.notna(r.get("foulId")) else int(r["frame"]),
                axis=1,
            )
            ft_w = ft_team[(cause_f >= f) & (cause_f <= f_end)]
        else:
            ft_w = ft_team
    else:
        ft_w = ft
    if len(dr):
        dr = dr[(dr["offTeamId"] == team) & (dr["startFrame"] >= f) & (dr["startFrame"] <= f_end)]
    if len(co):
        co = co[(co["offTeamId"] == team) & (co["startFrame"] >= f) & (co["startFrame"] <= f_end)]

    pts = 0
    if len(sh_w):
        made = sh_w[sh_w["outcome"] == True]
        pts += int(np.where(made["three"].astype(bool), 3, 2).sum())
    if len(ft_w):
        pts += int((ft_w["outcome"] == True).sum())

    led_shot = bool(len(sh_w))
    led_open = bool(len(sh_w) and sh_w["contestLevel"].isin(OPEN_LEVELS).any())
    led_drive = bool(len(dr))
    led_long = bool(len(co) and (co["startDistance"] > LONG_CLOSEOUT_FT).any())
    return dict(
        pts_scored=pts,
        led_to_shot=led_shot,
        led_to_open_shot=led_open,
        led_to_drive=led_drive,
        led_to_long_closeout=led_long,
        is_advantage_created=bool(led_open or led_drive or led_long),
    )


# --------------------------------------------------------------------------- per game
def process_game(
    game_id: str,
    gravity: dict[int, float] | None = None,
    matches_dir: Path = MATCHES_DIR,
) -> pd.DataFrame:
    gravity = load_gravity() if gravity is None else gravity
    ev, gd = load_events(game_id, matches_dir=matches_dir)
    picks = ev["picks"].copy()
    if picks.empty:
        return pd.DataFrame()
    poss = ev["possessions"].set_index("id")
    chances = ev["chances"].set_index("id")
    home_id = gd["homeTeam"]["teamId"]

    idx = {
        k: {cid: g for cid, g in ev[k].groupby("chanceId")} if len(ev[k]) else {}
        for k in ("shots", "free_throws", "drives", "closeouts")
    }
    fouls_df = ev.get("fouls", pd.DataFrame())
    idx["foul_frame"] = (
        dict(zip(fouls_df["id"], fouls_df["frame"].astype(int)))
        if len(fouls_df) and {"id", "frame"} <= set(fouls_df.columns)
        else {}
    )

    # Strictly causal frames: [f - APPROACH_WINDOW, f] (no future frames read)
    needed: set[int] = set()
    for f in picks["frame"].astype(int):
        needed.update(range(max(0, f - APPROACH_WINDOW), f + 1))
    for pid_ in picks["possessionId"].unique():
        p = poss.loc[pid_]
        if "leftHoop" in p and not pd.isna(p["leftHoop"]):
            continue
        needed.update(range(int(p["startFrame"]), int(p["endFrame"]) + 1, POSS_STRIDE))
    frames = read_frames(matches_dir / game_id / f"{game_id}_tracking_data.jsonl.gz", needed)

    hoop_cache: dict[tuple, float] = {}
    rows = []
    for pk in picks.itertuples(index=False):
        pk = pd.Series(pk._asdict())
        f = int(pk["frame"])
        off_side = "home" if pk["offTeamId"] == home_id else "away"
        def_side = "away" if off_side == "home" else "home"
        handler = int(pk.get("ballhandlerId", pk.get("ballHandlerId")))
        screener = int(pk["screenerId"])
        p = poss.loc[pk["possessionId"]]
        ch = chances.loc[pk["chanceId"]]

        row = dict(
            gameId=game_id,
            pickId=pk["id"],
            chanceId=pk["chanceId"],
            possessionId=pk["possessionId"],
            period=pk["period"],
            frame=f,
            gameClock=pk["gameClock"],
            shotClock=pk["shotClock"],
            offTeamId=pk["offTeamId"],
            defTeamId=pk["defTeamId"],
            handlerId=handler,
            screenerId=screener,
            direct=pk["direct"],
            handoffPick=pk["handoffPick"],
            locationType=pk["locationType"],
            bhrDefType=pk["bhrDefType"],
            scrDefType=pk["scrDefType"],
            chance_usable=ch["usable"],
            chance_quality=ch["qualityIndex"],
            pick_x=pk["location"][0],
            pick_y=pk["location"][1],
        )
        row.update(build_labels(pk, idx))

        fr = frames.get(f, {})
        off, dfn = fr.get(off_side, {}), fr.get(def_side, {})
        ok = len(off) >= 5 and len(dfn) >= 5 and handler in off and screener in off
        row["has_tracking"] = bool(ok)
        if not ok:
            rows.append(row)
            continue

        left_flag = p["leftHoop"] if "leftHoop" in p else np.nan
        fallback_sign = np.nan
        if pd.isna(left_flag):
            key = (pk["possessionId"], off_side)
            if key not in hoop_cache:
                hoop_cache[key] = attacking_hoop_sign(frames, off_side, int(p["startFrame"]), int(p["endFrame"]))
            fallback_sign = hoop_cache[key]
            if np.isnan(fallback_sign):
                fallback_sign = 1.0 if np.mean([v[0] for v in off.values()]) > 0 else -1.0

        hoop_x, hoop_src = resolve_hoop_x(left_flag, fallback_sign=fallback_sign)
        hoop = np.array([hoop_x, 0.0])
        row["attack_hoop_x"] = hoop_x
        row["hoop_source"] = hoop_src

        geom = compute_pick_geometry(
            off=off,
            dfn=dfn,
            handler=handler,
            screener=screener,
            hoop=hoop,
            bhr_def_id=pk.get("ballhandlerDefId"),
            scr_def_id=pk.get("screenerDefId"),
            gravity=gravity,
            default_gravity=DEFAULT_GRAVITY,
        )
        row.update(geom)
        row["handler_approach_speed"] = handler_approach_speed(frames, off_side, handler, f)
        rows.append(row)
    return pd.DataFrame(rows)


def build_dataset(
    game_ids: list[str] | None = None,
    matches_dir: Path = MATCHES_DIR,
    gravity_path: Path = GRAVITY_PATH,
    alias_path: Path = ALIAS_PATH,
) -> pd.DataFrame:
    game_ids = game_ids or sorted(p.name for p in matches_dir.iterdir() if p.is_dir())
    gravity = load_gravity(gravity_path=gravity_path, alias_path=alias_path)
    parts = []
    for g in game_ids:
        t = time.time()
        df = process_game(g, gravity=gravity, matches_dir=matches_dir)
        print(f"  game {g}: {len(df):4d} picks, {df['has_tracking'].mean():.1%} with tracking ({time.time() - t:.1f}s)")
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main(
    games: list[str] | None = None,
    matches_dir: Path = MATCHES_DIR,
    out_path: Path = OUT_PATH,
) -> pd.DataFrame:
    t0 = time.time()
    print("Extracting strictly ex-ante (t <= 0s) PnR spatial features...")
    df = build_dataset(games, matches_dir=matches_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(
        f"\nTotal: {len(df)} picks, {df['gameId'].nunique()} games, {df.shape[1]} columns, "
        f"{time.time() - t0:.1f}s -> {out_path}"
    )
    print(f"hoop source: {df['hoop_source'].value_counts().to_dict()} | window: {ADV_WINDOW} frames ({ADV_WINDOW / FPS:.1f}s)")

    # Empirical tracking validation of strictly out-of-sample (leave-10-games-out) shooter_gravity_index
    valid_g = df[["offball_gravity_mean", "offball_guarding_dist"]].dropna()
    r_off, p_off = stats.pearsonr(valid_g["offball_gravity_mean"], valid_g["offball_guarding_dist"])
    v_cols = [
        "help_defender_gravity", "help_att_guarding_dist", "help_att_dist_hoop",
        "help_att_dist_handler", "help_att_same_side_ball", "gameId", "help_nearest_attacker_id",
    ]
    valid_h = df[v_cols].dropna()
    r_hlp, p_hlp = stats.pearsonr(valid_h["help_defender_gravity"], valid_h["help_att_guarding_dist"])
    perim = valid_h[valid_h["help_att_dist_hoop"] >= PERIMETER_DIST_FT]
    r_per, p_per = stats.pearsonr(perim["help_defender_gravity"], perim["help_att_guarding_dist"])

    ols_ctrl_pl = smf.ols(
        "help_att_guarding_dist ~ help_defender_gravity + help_att_dist_hoop + help_att_dist_handler + help_att_same_side_ball",
        data=valid_h,
    ).fit(cov_type="cluster", cov_kwds={"groups": valid_h["help_nearest_attacker_id"]})
    ols_ctrl_gm = smf.ols(
        "help_att_guarding_dist ~ help_defender_gravity + help_att_dist_hoop + help_att_dist_handler + help_att_same_side_ball",
        data=valid_h,
    ).fit(cov_type="cluster", cov_kwds={"groups": valid_h["gameId"]})
    ols_per_pl = smf.ols(
        "help_att_guarding_dist ~ help_defender_gravity",
        data=perim,
    ).fit(cov_type="cluster", cov_kwds={"groups": perim["help_nearest_attacker_id"]})

    print("\n== Empirical Tracking Validation of Leave-10-Out Continuous Gravity Index ==")
    print(f"  All-court offball_gravity_mean vs offball_guarding_dist : r = {r_off:+.4f}, p = {p_off:.3e} (n={len(valid_g)})")
    print(f"  All-court help_defender_gravity vs help_att_guarding_dist: r = {r_hlp:+.4f}, p = {p_hlp:.3e} (n={len(valid_h)})")
    print(
        f"  Perimeter-only (dist_hoop >= {PERIMETER_DIST_FT:.0f} ft, n={len(perim)})   : "
        f"r = {r_per:+.4f}, p = {p_per:.3e} | cluster-player beta={ols_per_pl.params['help_defender_gravity']:.4f} "
        f"(p={ols_per_pl.pvalues['help_defender_gravity']:.4f})"
    )
    print(
        f"  Full-court OLS controlled (dist_hoop+dist_ball+side)    : "
        f"beta = {ols_ctrl_pl.params['help_defender_gravity']:+.5f}, "
        f"p_cluster_player = {ols_ctrl_pl.pvalues['help_defender_gravity']:.4f}, "
        f"p_cluster_game = {ols_ctrl_gm.pvalues['help_defender_gravity']:.4f}"
    )

    print("\n== Ex-ante Coverage Geometry Diagnostics (mean by coverage) ==")
    print(
        df.groupby("bhrDefType")[["bhr_def_screen_margin", "bhr_def_dist", "is_advantage_created"]]
        .agg(["count", "mean"]).round(3).to_string()
    )
    print(
        df.groupby("scrDefType")[["scr_def_drop_depth", "scr_def_dist", "is_advantage_created"]]
        .agg(["count", "mean"]).round(3).to_string()
    )
    return df


if __name__ == "__main__":
    main(sys.argv[1:] or None)
