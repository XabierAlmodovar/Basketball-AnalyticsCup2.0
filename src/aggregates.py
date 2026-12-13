"""Clean season aggregates, continuous shooter gravity index, and PnR coverage matrix (ACB 2025/26).

Inputs : data/aggregates/acb_{shots,drives,picks}aggregates_20252026.csv, data/player_id_aliases.csv
         data/matches/{gameId}/{gameId}_dynamic_events.json (optional, for leave-10-games-out gravity)
Outputs: data/processed/acb_clean_aggregates.parquet
         data/processed/acb_pnr_coverage_matrix.parquet
         data/processed/shooter_gravity.json
         data/processed/shooter_gravity_lo10.json

Usage: python -m src.aggregates
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGG_DIR = ROOT / "data" / "aggregates"
MATCHES_DIR = ROOT / "data" / "matches"
ALIAS_PATH = ROOT / "data" / "player_id_aliases.csv"
OUT_DIR = ROOT / "data" / "processed"
SEASON = "20252026"

ID_COLS = [
    "competition_id", "competition_name", "season_id", "season_name",
    "player_id", "player_name", "team_id", "team_name",
]
RATE_RE = re.compile(r"(percentage|_pct|_rate|ppp|per_pick|per_shot|per_drive|^avg_)")
IMPLIED_RE = {
    "shots": re.compile(r"^(?:(.+)_)?points_per_shot$"),
    "drives": re.compile(r"^(points_per_shot_in_drive)$"),
}

PRIOR_OPEN3_ATT = 25.0      # Bayesian prior strength (pseudo-attempts) toward league open-3P%
SHOOT_GATE_K = 15.0         # smooth shooting-presence gate n / (n + k) so 0-3PA bigs score 0.0
GAMES_PRIOR = 5.0           # volume shrinkage denominator games_played + 5.0 for small-GP stability
GRAVITY_W = {"volume_threat": 0.50, "accuracy": 0.35, "catch_shoot": 0.15}
MIN_PICKS_ROLE = 50
MIN_PICKS_CELL = 25
HANDLER_COV = ["over", "under", "switch", "blitz", "ice"]
SCREENER_COV = ["show", "soft", "switch", "blitz", "ice"]
LOCATIONS = ["middle", "wing", "stepUp"]


# --------------------------------------------------------------------------- loading & cleaning
def load_aliases(alias_path: Path = ALIAS_PATH) -> pd.DataFrame:
    al = pd.read_csv(alias_path)
    return al[["player_id", "canonical_player_id", "canonical_player_name"]]


def load_raw(kind: str, agg_dir: Path = AGG_DIR, season: str = SEASON) -> pd.DataFrame:
    return pd.read_csv(agg_dir / f"acb_{kind}aggregates_{season}.csv")


def _split_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    num = [c for c in df.select_dtypes("number").columns if c not in ID_COLS]
    rates = [c for c in num if RATE_RE.search(c)]
    counts = [c for c in num if c not in rates]
    return counts, rates


def _implied_num(kind: str, col: str):
    m = IMPLIED_RE.get(kind) and IMPLIED_RE[kind].match(col)
    if not m:
        return None
    if kind == "drives":
        return "field_points_in_drive"
    return f"{m.group(1)}_total_points" if m.group(1) else "total_points"


def add_implied_den(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    new = {}
    for c in df.columns:
        num = _implied_num(kind, c)
        if num and num in df:
            r = df[c].where(df[c] > 0)
            new[f"__den__{c}"] = (df[num] / r).fillna(0)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1) if new else df


def canonicalize(
    df: pd.DataFrame,
    aliases: pd.DataFrame,
    kind: str,
    by_team: bool = True,
) -> pd.DataFrame:
    """Drop `total` rows, map alias IDs to canonical IDs, and sum absolute counts.

    by_team=True  -> one row per canonical player x team (no double counting).
    by_team=False -> one row per canonical player (season total across teams).
    """
    d = add_implied_den(df[df["team_name"] != "total"].copy(), kind)
    amap = dict(zip(aliases["player_id"], aliases["canonical_player_id"]))
    nmap = dict(zip(aliases["canonical_player_id"], aliases["canonical_player_name"]))
    d["player_id"] = d["player_id"].map(lambda x: amap.get(x, x)).astype(int)

    den_cols = [c for c in d.columns if c.startswith("__den__")]
    counts, _ = _split_cols(d.drop(columns=den_cols))
    counts += den_cols
    keys = ["player_id", "team_id"] if by_team else ["player_id"]

    agg = {c: "sum" for c in counts}
    agg["player_name"] = "first"
    agg["team_name"] = "first" if by_team else (lambda s: " / ".join(dict.fromkeys(s)))

    if "avg_attempts_distance" in d.columns and "attempts" in d.columns:
        d["_dxa"] = d["avg_attempts_distance"].fillna(0) * d["attempts"]
        agg["_dxa"] = "sum"

    out = d.groupby(keys, as_index=False).agg(agg)
    if "_dxa" in out.columns:
        out["avg_attempts_distance"] = out["_dxa"] / out["attempts"].replace(0, np.nan)
        out = out.drop(columns="_dxa")
    out[counts] = out[counts].fillna(0)
    out["player_name"] = [nmap.get(p, n) for p, n in zip(out["player_id"], out["player_name"])]
    return out


def _div(n: pd.Series, d: pd.Series) -> pd.Series:
    return n / d.replace(0, np.nan)


def rebuild_rates(
    df: pd.DataFrame,
    kind: str,
    original_rate_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Recompute rate columns from summed counts; return (df, columns without a verified rule)."""
    new, failed = {}, []
    have = set(df.columns)
    for col in original_rate_cols:
        if col in have:
            continue
        v = _rule(df, kind, col, have)
        if v is None:
            failed.append(col)
        else:
            new[col] = v
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), failed


def _rule(df: pd.DataFrame, kind: str, col: str, have: set[str]):
    if kind == "shots":
        if col == "avg_attempts_distance":
            return df[col] if col in have else None
        m = re.match(r"^(?:(.+)_)?(fg_percentage|efg_percentage|points_per_shot|attempt_rate)$", col)
        if not m:
            return None
        p, kpi = m.group(1), m.group(2)
        a = f"{p}_attempts" if p else "attempts"
        ma = f"{p}_mades" if p else "mades"
        tp = f"{p}_total_points" if p else "total_points"
        if kpi == "attempt_rate":
            pair = {"cns": "od", "od": "cns", "contested": "uncontested", "uncontested": "contested"}.get(p)
            if pair and {a, f"{pair}_attempts"} <= have:
                return _div(df[a], df[a] + df[f"{pair}_attempts"])
            return _div(df[a], df["attempts"]) if a in have else None
        if kpi == "fg_percentage":
            return _div(df[ma], df[a]) if {a, ma} <= have else None
        if kpi == "points_per_shot":
            if p in ("cns", "od", "contested", "uncontested"):
                fm, fa = f"{p}_ft_mades", f"{p}_ft_attempts"
                return _div(df[tp] + df[fm], df[a] + 0.44 * df[fa]) if {fm, fa, tp, a} <= have else None
            if f"__den__{col}" in have:
                return _div(df[tp], df[f"__den__{col}"])
            return _div(df[tp], df[a]) if {a, tp} <= have else None
        if kpi == "efg_percentage":
            t3 = f"{p}_three_mades" if p else "three_mades"
            if p and p.endswith(("_two", "_three")):
                return None
            return _div(df[ma] + 0.5 * df[t3], df[a]) if {a, ma, t3} <= have else None
    if kind == "drives":
        if col == "points_per_drive":
            return _div(df["points"], df["total_drives"])
        if col == "points_per_shot_in_drive":
            return _div(
                df["field_points_in_drive"] + df["ft_mades_in_drive"],
                df["fga_in_drive"] + 0.44 * df["ft_attempts_in_drive"],
            )
        if col.endswith("_rate"):
            stem = col[:-5]
            for c in (stem + "_count", stem):
                if c in have:
                    return _div(df[c], df["total_drives"])
        return None
    if kind == "picks":
        m = re.match(r"^(handler|screener)_(.+?)((?:_vs_|_at_)\w+)?$", col)
        if not m:
            return None
        role, core, s = m.group(1), m.group(2), m.group(3) or ""
        picks_c = f"{role}_total_picks" if not s else f"{role}_picks{s}"
        if picks_c not in have:
            return None
        P = df[picks_c]
        c = lambda name: f"{role}_{name}{s}"
        if core in ("ppp", "points_per_pick"):
            return _div(df[c("points")], P) if c("points") in have else None
        if core in ("fg2_pct", "fg3_pct"):
            k = core[2] + "pt"
            sc, ms = c(f"score_{k}"), c(f"miss_{k}")
            return _div(df[sc], df[sc] + df[ms]) if {sc, ms} <= have else None
        if core.startswith("shot_rate_"):
            k = core.split("_")[-1]
            o = "3pt" if k == "2pt" else "2pt"
            sc, ms = c(f"score_{k}"), c(f"miss_{k}")
            sc2, ms2 = c(f"score_{o}"), c(f"miss_{o}")
            need = {sc, ms, sc2, ms2}
            return _div(df[sc] + df[ms], df[sc] + df[ms] + df[sc2] + df[ms2]) if need <= have else None
        if core == "pick_rate" and s:
            return _div(df[picks_c], df[f"{role}_total_picks"])
        stem = re.sub(r"_(pct|rate)$", "", core)
        if stem != core and c(stem) in have:
            return _div(df[c(stem)], P)
    return None


def clean_table(
    kind: str,
    aliases: pd.DataFrame,
    by_team: bool = True,
    agg_dir: Path = AGG_DIR,
) -> tuple[pd.DataFrame, dict]:
    raw = load_raw(kind, agg_dir=agg_dir)
    _, rate_cols = _split_cols(raw[raw["team_name"] != "total"])
    clean = canonicalize(raw, aliases, kind, by_team=by_team)
    clean, failed = rebuild_rates(clean, kind, rate_cols)
    clean = clean.drop(columns=[c for c in clean.columns if c.startswith("__den__")])
    ordered = [c for c in clean.columns if c not in rate_cols] + [c for c in rate_cols if c in clean.columns]
    clean = clean[ordered]
    info = {
        "raw_rows": len(raw),
        "total_rows_dropped": int((raw["team_name"] == "total").sum()),
        "clean_rows": len(clean),
        "rate_cols": len(rate_cols),
        "rate_cols_not_rebuilt": failed,
    }
    return clean, info


def player_season_view(kind: str, aliases: pd.DataFrame, agg_dir: Path = AGG_DIR) -> pd.DataFrame:
    """One row per canonical player (all teams summed), rates rebuilt."""
    return clean_table(kind, aliases, by_team=False, agg_dir=agg_dir)[0]


def validate_rebuild(kind: str, aliases: pd.DataFrame, agg_dir: Path = AGG_DIR) -> dict:
    """Compare rebuilt rates against delivered values on unmerged rows."""
    raw = load_raw(kind, agg_dir=agg_dir)
    raw = raw[raw["team_name"] != "total"]
    amap = dict(zip(aliases["player_id"], aliases["canonical_player_id"]))
    raw = raw.assign(cid=raw["player_id"].map(lambda x: amap.get(x, x)))
    single = raw[~raw.duplicated(["cid", "team_id"], keep=False)].copy()
    _, rate_cols = _split_cols(single)
    rb, failed = rebuild_rates(add_implied_den(single, kind).drop(columns=rate_cols), kind, rate_cols)
    ok, bad = 0, []
    for c in rate_cols:
        if c in failed or c not in rb.columns:
            continue
        a, b = single[c].to_numpy(float), rb[c].to_numpy(float)
        m = ~(np.isnan(a) & np.isnan(b))
        a2, b2 = np.nan_to_num(a), np.nan_to_num(b)
        close = np.allclose(a2[m], b2[m], atol=1e-6, rtol=1e-4) or np.allclose(a2[m], 100 * b2[m], atol=1e-4, rtol=1e-4)
        ok += int(close)
        if not close:
            bad.append(c)
    return {"rate_cols": len(rate_cols), "matched": ok, "mismatch": bad, "not_rebuilt": failed}


# --------------------------------------------------------------------------- continuous gravity (pure API)
def build_shooter_gravity(
    shots_ps: pd.DataFrame,
    prior_attempts: float = PRIOR_OPEN3_ATT,
    gate_k: float = SHOOT_GATE_K,
    games_prior: float = GAMES_PRIOR,
) -> pd.DataFrame:
    """Continuous 0-100 perimeter gravity index for ALL players with `games_played > 0`.

    Eliminates artificial cutoff jumps and small-sample game-count inflation:
      1. Consistent `three_attempts` denominator throughout volume, accuracy, and shooting gate.
      2. Bayesian-shrunk open/light 3P% toward league open-3P% (`prior_attempts=25`).
      3. Game-shrunk 3PA/game `three_attempts / (games_played + games_prior)` (`games_prior=5.0`)
         so 1-9 game samples do not artificially top the league, mapped on a concave `log1p` scale.
      4. Smooth shooting-presence gate `three_attempts / (three_attempts + gate_k)` applied to
         shrunk accuracy and catch-and-shoot share so 0-3PA interiors score 0.0 naturally.
    """
    d = shots_ps[shots_ps["games_played"] > 0].copy()
    d["three_attempts"] = d["three_attempts"].clip(lower=0)
    d["three_pa_pg"] = d["three_attempts"] / d["games_played"]
    d["three_pa_pg_shrunk"] = d["three_attempts"] / (d["games_played"] + games_prior)

    d["open3_att"] = (d["three_attempts"] - d["contested_three_attempts"]).clip(lower=0)
    d["open3_made"] = (d["three_mades"] - d["contested_three_mades"]).clip(lower=0)
    d["open3_pct"] = _div(d["open3_made"], d["open3_att"])

    tot_open_att = float(d["open3_att"].sum())
    lg_open3 = float(d["open3_made"].sum()) / tot_open_att if tot_open_att > 0 else 0.35
    d["open3_pct_shrunk"] = (d["open3_made"] + prior_attempts * lg_open3) / (d["open3_att"] + prior_attempts)
    d["cns_three_ratio"] = _div(d["cns_three_attempts"], d["three_attempts"]).fillna(0.0).clip(0.0, 1.0)

    # Smooth continuous components: all evaluate to 0.0 for a 0-3PA non-shooter
    d["expected_open_3pm_pg"] = d["three_pa_pg_shrunk"] * d["open3_pct_shrunk"]
    shoot_gate = d["three_attempts"] / (d["three_attempts"] + gate_k)

    c_vol = np.log1p(d["expected_open_3pm_pg"])
    c_acc = shoot_gate * d["open3_pct_shrunk"]
    c_cns = shoot_gate * d["cns_three_ratio"]

    norm = lambda s: s / s.max() if float(s.max()) > 0 else s * 0.0
    raw = (
        GRAVITY_W["volume_threat"] * norm(c_vol)
        + GRAVITY_W["accuracy"] * norm(c_acc)
        + GRAVITY_W["catch_shoot"] * norm(c_cns)
    )
    span = float(raw.max() - raw.min())
    d["shooter_gravity_index"] = 100.0 * (raw - raw.min()) / span if span > 0 else 0.0
    d["three_pct"] = _div(d["three_mades"], d["three_attempts"])

    cols = [
        "player_id", "player_name", "team_name", "games_played", "three_attempts",
        "three_pa_pg", "three_pa_pg_shrunk", "three_pct", "open3_att", "open3_pct",
        "open3_pct_shrunk", "cns_three_ratio", "expected_open_3pm_pg", "shooter_gravity_index",
    ]
    return d[cols].sort_values("shooter_gravity_index", ascending=False).reset_index(drop=True)


def subtract_tracking_games(
    shots_ps: pd.DataFrame,
    matches_dir: Path = MATCHES_DIR,
    aliases: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Subtract shots and games played from the held-out tracking matches for strictly out-of-sample gravity.

    Removes any in-sample overlap between the 293-game season aggregates and the 10 tracking matches
    by deducting each player's 3-point shooting counts and games appeared in `matches_dir`.
    """
    amap = (
        dict(zip(aliases["player_id"].astype(int), aliases["canonical_player_id"].astype(int)))
        if aliases is not None and not aliases.empty
        else {}
    )
    per_player: dict[int, dict[str, int]] = {}
    if matches_dir.is_dir():
        for gdir in sorted(p for p in matches_dir.iterdir() if p.is_dir()):
            ev_path = gdir / f"{gdir.name}_dynamic_events.json"
            if not ev_path.is_file():
                continue
            with open(ev_path, encoding="utf-8") as f:
                ev = json.load(f)
            appeared: set[int] = set()
            for poss in ev.get("possessions", []):
                for key in ("offPlayerIds", "defPlayerIds"):
                    for pid in poss.get(key) or []:
                        appeared.add(amap.get(int(pid), int(pid)))
            for s in ev.get("shots", []):
                pid = amap.get(int(s["shooterId"]), int(s["shooterId"]))
                appeared.add(pid)
                if not s.get("three"):
                    continue
                rec = per_player.setdefault(
                    pid,
                    {"gp": 0, "three_attempts": 0, "three_mades": 0,
                     "contested_three_attempts": 0, "contested_three_mades": 0, "cns_three_attempts": 0},
                )
                rec["three_attempts"] += 1
                made = int(bool(s.get("outcome")))
                rec["three_mades"] += made
                contested = bool(s.get("contested")) if s.get("contested") is not None else (
                    s.get("contestLevel") not in ("open", "light")
                )
                if contested:
                    rec["contested_three_attempts"] += 1
                    rec["contested_three_mades"] += made
                cns = bool(s.get("catchAndShoot")) or (s.get("shotType") == "catchAndShoot")
                if cns:
                    rec["cns_three_attempts"] += 1
            for pid in appeared:
                rec = per_player.setdefault(
                    pid,
                    {"gp": 0, "three_attempts": 0, "three_mades": 0,
                     "contested_three_attempts": 0, "contested_three_mades": 0, "cns_three_attempts": 0},
                )
                rec["gp"] += 1

    out = shots_ps.copy()
    for col in ("games_played", "three_attempts", "three_mades",
                "contested_three_attempts", "contested_three_mades", "cns_three_attempts"):
        if col in out.columns:
            out[col] = out[col].astype(float)
    for idx_r, r in out.iterrows():
        rec = per_player.get(int(r["player_id"]))
        if not rec:
            continue
        out.at[idx_r, "games_played"] = max(0.0, float(r["games_played"]) - rec["gp"])
        for col in ("three_attempts", "three_mades",
                    "contested_three_attempts", "contested_three_mades", "cns_three_attempts"):
            if col in out.columns:
                out.at[idx_r, col] = max(0.0, float(r[col]) - rec[col])
    return out


# Backwards-compatible alias
shooter_gravity = build_shooter_gravity


def gravity_dict(gravity: pd.DataFrame) -> dict[int, float]:
    """Canonical `player_id -> gravity_score` dictionary for tracking joins."""
    return {int(p): round(float(s), 2) for p, s in zip(gravity["player_id"], gravity["shooter_gravity_index"])}


# --------------------------------------------------------------------------- PnR coverage matrix
def pnr_matrix(picks_ps: pd.DataFrame) -> pd.DataFrame:
    """Points per pick (PPP) by defensive coverage and screen location per role."""
    rows = []
    for role, covs in (("handler", HANDLER_COV), ("screener", SCREENER_COV)):
        d = picks_ps[picks_ps[f"{role}_total_picks"] >= MIN_PICKS_ROLE]
        buckets = [("coverage", c, f"_vs_{c}") for c in covs] + [("location", l, f"_at_{l}") for l in LOCATIONS]
        for dim, name, s in buckets:
            pc, pt = f"{role}_picks{s}", f"{role}_points{s}"
            if pc not in d.columns:
                continue
            x = d[["player_id", "player_name", pc, pt]].rename(columns={pc: "picks", pt: "points"})
            x = x[x["picks"] > 0]
            cell = x[x["picks"] >= MIN_PICKS_CELL].assign(ppp=lambda t: t["points"] / t["picks"])
            top = cell.sort_values("ppp", ascending=False).head(5)
            rows.append(
                dict(
                    role=role,
                    dimension=dim,
                    bucket=name,
                    n_players_role=len(d),
                    n_players=len(x),
                    n_players_ranked=len(cell),
                    total_picks=int(x["picks"].sum()),
                    share_of_role_picks=float(x["picks"].sum() / d[f"{role}_total_picks"].sum()),
                    ppp_pooled=float(x["points"].sum() / x["picks"].sum()) if x["picks"].sum() else np.nan,
                    ppp_mean_players=float(cell["ppp"].mean()) if len(cell) else np.nan,
                    ppp_std_players=float(cell["ppp"].std()) if len(cell) > 1 else np.nan,
                    top5=json.dumps(
                        [
                            {
                                "player_id": int(r.player_id),
                                "player": r.player_name,
                                "picks": int(r.picks),
                                "ppp": round(float(r.ppp), 3),
                            }
                            for r in top.itertuples()
                        ],
                        ensure_ascii=False,
                    ),
                )
            )
    return pd.DataFrame(rows)


def build_clean_wide(aliases: pd.DataFrame, gravity: pd.DataFrame, agg_dir: Path = AGG_DIR) -> pd.DataFrame:
    parts = []
    for kind in ("shots", "drives", "picks"):
        t, _ = clean_table(kind, aliases, by_team=True, agg_dir=agg_dir)
        meta = t[["player_id", "team_id", "player_name", "team_name"]]
        body = t.drop(columns=["player_name", "team_name"]).set_index(["player_id", "team_id"])
        body = body.rename(columns=lambda c: f"{kind}_{c}")
        parts.append((meta, body))
    meta = pd.concat([m for m, _ in parts]).drop_duplicates(["player_id", "team_id"]).set_index(["player_id", "team_id"])
    gp = pd.concat(
        [b[[f"{k}_games_played"]].rename(columns=lambda _: "games_played") for k, (_, b) in zip(("shots", "drives", "picks"), parts)]
    ).groupby(level=[0, 1]).max()
    wide = meta.join([b for _, b in parts], how="left").join(gp).reset_index()
    gmap = gravity_dict(gravity)
    wide["shooter_gravity_index"] = wide["player_id"].map(gmap).fillna(0.0)
    return wide


def main(
    agg_dir: Path = AGG_DIR,
    alias_path: Path = ALIAS_PATH,
    out_dir: Path = OUT_DIR,
    matches_dir: Path = MATCHES_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    aliases = load_aliases(alias_path)

    print("== Canonical Cleaning & Rate Audit ==")
    for kind in ("shots", "drives", "picks"):
        _, info = clean_table(kind, aliases, agg_dir=agg_dir)
        v = validate_rebuild(kind, aliases, agg_dir=agg_dir)
        print(
            f"  {kind:7s} raw={info['raw_rows']} dropped_total={info['total_rows_dropped']} "
            f"clean={info['clean_rows']} | rates {v['matched']}/{v['rate_cols']} verified, "
            f"{len(info['rate_cols_not_rebuilt'])} unverified dropped"
        )

    shots_ps = player_season_view("shots", aliases, agg_dir=agg_dir)
    picks_ps = player_season_view("picks", aliases, agg_dir=agg_dir)
    gravity = build_shooter_gravity(shots_ps)
    gdict = gravity_dict(gravity)

    # Strictly out-of-sample leave-10-games-out gravity for tracking feature joins (zero in-sample leakage)
    shots_lo10 = subtract_tracking_games(shots_ps, matches_dir=matches_dir, aliases=aliases)
    gravity_lo10 = build_shooter_gravity(shots_lo10)
    gdict_lo10 = gravity_dict(gravity_lo10)

    matrix = pnr_matrix(picks_ps)

    wide = build_clean_wide(aliases, gravity, agg_dir=agg_dir)
    wide.to_parquet(out_dir / "acb_clean_aggregates.parquet", index=False)
    matrix.to_parquet(out_dir / "acb_pnr_coverage_matrix.parquet", index=False)
    (out_dir / "shooter_gravity.json").write_text(json.dumps(gdict), encoding="utf-8")
    (out_dir / "shooter_gravity_lo10.json").write_text(json.dumps(gdict_lo10), encoding="utf-8")

    # Compare full-season vs leave-10-games-out gravity
    g_full_i = gravity.set_index("player_id")["shooter_gravity_index"]
    g_lo_i = gravity_lo10.set_index("player_id")["shooter_gravity_index"]
    common = g_full_i.index.intersection(g_lo_i.index)
    r_lo = float(np.corrcoef(g_full_i.loc[common], g_lo_i.loc[common])[0, 1]) if len(common) > 2 else np.nan
    mad_lo = float((g_full_i.loc[common] - g_lo_i.loc[common]).abs().mean()) if len(common) else np.nan

    zero_3pa = gravity[gravity["three_attempts"] == 0]
    print(
        f"\nSaved: acb_clean_aggregates.parquet {wide.shape}, matrix {matrix.shape}, "
        f"season gravity {len(gdict)} players (0-3PA={len(zero_3pa)}, "
        f"max={zero_3pa['shooter_gravity_index'].max() if len(zero_3pa) else 0.0:.2f}), "
        f"leave-10-out gravity {len(gdict_lo10)} players (r={r_lo:.5f}, mean|diff|={mad_lo:.2f})"
    )
    print("\n== Top-10 Continuous shooter_gravity_index (Season, GP+5 shrunk) ==")
    print(
        gravity.head(10)[
            ["player_name", "team_name", "games_played", "three_attempts", "three_pa_pg_shrunk",
             "open3_pct_shrunk", "cns_three_ratio", "shooter_gravity_index"]
        ].round(3).to_string(index=False)
    )
    print("\n== Bottom-5 (non-shooting interiors sanity check) ==")
    print(gravity.tail(5)[["player_name", "team_name", "games_played", "three_attempts", "shooter_gravity_index"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
