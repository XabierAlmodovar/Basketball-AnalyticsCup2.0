"""Clean season aggregates, shooter gravity index and PnR coverage matrix (ACB 2025/26).

Inputs : data/aggregates/acb_{shots,drives,picks}aggregates_20252026.csv, data/player_id_aliases.csv
Outputs: data/processed/acb_clean_aggregates.parquet   (player x team rows, 3 tables side by side)
         data/processed/acb_pnr_coverage_matrix.parquet
         data/processed/shooter_gravity.json           (player_id -> gravity score, 0-100)

Usage: py src/aggregates.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGG_DIR = ROOT / "data" / "aggregates"
ALIAS_PATH = ROOT / "data" / "player_id_aliases.csv"
OUT_DIR = ROOT / "data" / "processed"
SEASON = "20252026"

ID_COLS = ["competition_id", "competition_name", "season_id", "season_name",
           "player_id", "player_name", "team_id", "team_name"]
RATE_RE = re.compile(r"(percentage|_pct|_rate|ppp|per_pick|per_shot|per_drive|^avg_)")

MIN_THREE_ATT = 25          # gravity: minimum 3PA
GRAVITY_W = {"volume": 0.40, "accuracy": 0.40, "catch_shoot": 0.20}
SHRINK_N = 20               # prior strength (attempts) for open-3 accuracy shrinkage
MIN_PICKS_ROLE = 50         # PnR matrix: minimum total picks per role
MIN_PICKS_CELL = 25         # PnR matrix: minimum picks in a coverage/location bucket to rank a player
HANDLER_COV = ["over", "under", "switch", "blitz", "ice"]
SCREENER_COV = ["show", "soft", "switch", "blitz", "ice"]
LOCATIONS = ["middle", "wing", "stepUp"]


# --------------------------------------------------------------------------- cleaning
def load_aliases() -> pd.DataFrame:
    al = pd.read_csv(ALIAS_PATH)
    return al[["player_id", "canonical_player_id", "canonical_player_name"]]


def load_raw(kind: str) -> pd.DataFrame:
    return pd.read_csv(AGG_DIR / f"acb_{kind}aggregates_{SEASON}.csv")


def _split_cols(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    num = [c for c in df.select_dtypes("number").columns if c not in ID_COLS]
    rates = [c for c in num if RATE_RE.search(c)]
    counts = [c for c in num if c not in rates]
    return counts, rates


IMPLIED_RE = {"shots": re.compile(r"^(?:(.+)_)?points_per_shot$"),
              "drives": re.compile(r"^(points_per_shot_in_drive)$")}


def _implied_num(kind: str, col: str):
    """Numerator of ratios whose exact denominator is undocumented (points per shot weights free
    throws). The denominator is recovered as numerator / delivered rate, summed on merge."""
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


def canonicalize(df: pd.DataFrame, aliases: pd.DataFrame, kind: str, by_team: bool = True) -> pd.DataFrame:
    """Drop `total` rows, map alias ids, sum absolute counts. Rates are NOT carried over:
    they are rebuilt from the summed counts by `rebuild_rates`.

    by_team=True  -> one row per canonical player x team (no double counting).
    by_team=False -> one row per canonical player (season total across teams).
    """
    d = add_implied_den(df[df.team_name != "total"].copy(), kind)
    amap = dict(zip(aliases.player_id, aliases.canonical_player_id))
    nmap = dict(zip(aliases.canonical_player_id, aliases.canonical_player_name))
    d["player_id"] = d.player_id.map(lambda x: amap.get(x, x)).astype(int)
    den_cols = [c for c in d if c.startswith("__den__")]
    counts, _ = _split_cols(d.drop(columns=den_cols))
    counts += den_cols
    keys = ["player_id", "team_id"] if by_team else ["player_id"]
    agg = {c: "sum" for c in counts}
    agg.update(player_name="first", team_name=lambda s: " / ".join(dict.fromkeys(s)))
    if by_team:
        agg["team_name"] = "first"
    # attempts-weighted average shot distance (summed rates would be wrong)
    if "avg_attempts_distance" in d:
        d["_dxa"] = d.avg_attempts_distance.fillna(0) * d.attempts
    g = d.groupby(keys, as_index=False)
    out = g.agg({**agg, **({"_dxa": "sum"} if "_dxa" in d else {})})
    if "_dxa" in out:
        out["avg_attempts_distance"] = out._dxa / out.attempts.replace(0, np.nan)
        out = out.drop(columns="_dxa")
    out[counts] = out[counts].fillna(0)
    out["player_name"] = [nmap.get(p, n) for p, n in zip(out.player_id, out.player_name)]
    return out


def _div(n, d):
    return n / d.replace(0, np.nan)


def rebuild_rates(df: pd.DataFrame, kind: str, original_rate_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Recompute rate columns from counts. Returns (df, columns that could not be rebuilt)."""
    new, failed = {}, []
    have = set(df.columns)
    for col in original_rate_cols:
        if col in have:           # already rebuilt upstream (e.g. weighted avg distance)
            continue
        v = _rule(df, kind, col, have)
        if v is None:
            failed.append(col)
        else:
            new[col] = v
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), failed


def _rule(df, kind, col, have):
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
            if pair:
                return _div(df[a], df[a] + df[f"{pair}_attempts"])
            return _div(df[a], df["attempts"]) if a in have else None
        if kpi == "fg_percentage":
            return _div(df[ma], df[a]) if {a, ma} <= have else None
        if kpi == "points_per_shot":
            # verified exactly: (points + FT made) / (FGA + 0.44 * FTA) for these buckets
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
            return _div(df["field_points_in_drive"] + df["ft_mades_in_drive"],
                        df["fga_in_drive"] + 0.44 * df["ft_attempts_in_drive"])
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
            sc, ms = c(f"score_{k}"), c(f"miss_{k}")
            o = "3pt" if k == "2pt" else "2pt"
            sc2, ms2 = c(f"score_{o}"), c(f"miss_{o}")
            need = {sc, ms, sc2, ms2}
            return _div(df[sc] + df[ms], df[sc] + df[ms] + df[sc2] + df[ms2]) if need <= have else None
        if core == "pick_rate" and s:
            return _div(df[picks_c], df[f"{role}_total_picks"])
        stem = re.sub(r"_(pct|rate)$", "", core)
        if stem != core and c(stem) in have:
            return _div(df[c(stem)], P)
    return None


def clean_table(kind: str, aliases: pd.DataFrame, by_team: bool = True) -> tuple[pd.DataFrame, dict]:
    raw = load_raw(kind)
    _, rate_cols = _split_cols(raw[raw.team_name != "total"])
    clean = canonicalize(raw, aliases, kind, by_team)
    clean, failed = rebuild_rates(clean, kind, rate_cols)
    clean = clean.drop(columns=[c for c in clean if c.startswith("__den__")])
    ordered = [c for c in clean.columns if c not in rate_cols] + [c for c in rate_cols if c in clean.columns]
    clean = clean[ordered]
    info = {"raw_rows": len(raw), "total_rows_dropped": int((raw.team_name == "total").sum()),
            "clean_rows": len(clean), "rate_cols": len(rate_cols), "rate_cols_not_rebuilt": failed}
    return clean, info


def player_season_view(kind: str, aliases: pd.DataFrame) -> pd.DataFrame:
    """One row per canonical player (all teams summed), rates rebuilt. Replaces the `total` rows."""
    return clean_table(kind, aliases, by_team=False)[0]


def validate_rebuild(kind: str, aliases: pd.DataFrame) -> dict:
    """Rebuild rates for rows that were NOT merged and compare with the delivered values."""
    raw = load_raw(kind)
    raw = raw[raw.team_name != "total"]
    amap = dict(zip(aliases.player_id, aliases.canonical_player_id))
    raw = raw.assign(cid=raw.player_id.map(lambda x: amap.get(x, x)))
    single = raw[~raw.duplicated(["cid", "team_id"], keep=False)].copy()
    _, rate_cols = _split_cols(single)
    rb, failed = rebuild_rates(add_implied_den(single, kind).drop(columns=rate_cols), kind, rate_cols)
    ok, bad = 0, []
    for c in rate_cols:
        if c in failed or c not in rb:
            continue
        a, b = single[c].to_numpy(float), rb[c].to_numpy(float)
        m = ~(np.isnan(a) & np.isnan(b))
        # tolerate percent-vs-fraction scale and zero-division NaN vs 0
        a2, b2 = np.nan_to_num(a), np.nan_to_num(b)
        close = np.allclose(a2[m], b2[m], atol=1e-6, rtol=1e-4) or np.allclose(a2[m], 100 * b2[m], atol=1e-4, rtol=1e-4)
        ok += close
        if not close:
            bad.append(c)
    return {"rate_cols": len(rate_cols), "matched": ok, "mismatch": bad, "not_rebuilt": failed}


# --------------------------------------------------------------------------- gravity
def shooter_gravity(shots_ps: pd.DataFrame) -> pd.DataFrame:
    """Gravity index for players with >= MIN_THREE_ATT 3PA (corner 3 + above-the-break 3).

    Components (all from season shots aggregates):
      volume      3PA per game
      accuracy    open/light 3P% (3PA - contested 3PA; contested = average/plus/blocked), shrunk to the
                  league mean with SHRINK_N pseudo-attempts
      catch_shoot share of 3PA that are catch-and-shoot (what a PnR kick-out produces)
    Each component -> percentile rank among qualified players, weighted, then min-max scaled to 0-100.
    """
    d = shots_ps.copy()
    d["three_zone_att"] = d.zone_corner_3_attempts + d.zone_above_break_3_attempts
    d = d[(d.three_zone_att >= MIN_THREE_ATT) & (d.games_played > 0)].copy()
    d["three_pa_pg"] = d.three_zone_att / d.games_played
    d["open3_att"] = d.three_attempts - d.contested_three_attempts
    d["open3_made"] = d.three_mades - d.contested_three_mades
    d["open3_pct"] = _div(d.open3_made, d.open3_att)
    lg = d.open3_made.sum() / d.open3_att.sum()
    d["open3_pct_shrunk"] = (d.open3_made + SHRINK_N * lg) / (d.open3_att + SHRINK_N)
    d["cns_three_ratio"] = _div(d.cns_three_attempts, d.three_attempts)
    comp = {"volume": d.three_pa_pg, "accuracy": d.open3_pct_shrunk, "catch_shoot": d.cns_three_ratio.fillna(0)}
    raw = sum(GRAVITY_W[k] * v.rank(pct=True) for k, v in comp.items())
    d["shooter_gravity_index"] = 100 * (raw - raw.min()) / (raw.max() - raw.min())
    d["three_pct"] = _div(d.three_mades, d.three_attempts)
    cols = ["player_id", "player_name", "team_name", "games_played", "three_zone_att", "three_pa_pg",
            "three_pct", "open3_att", "open3_pct", "open3_pct_shrunk", "cns_three_ratio", "shooter_gravity_index"]
    return d[cols].sort_values("shooter_gravity_index", ascending=False).reset_index(drop=True)


def gravity_dict(gravity: pd.DataFrame) -> dict[int, float]:
    """player_id (canonical) -> gravity score, for joining with tracking data."""
    return {int(p): round(float(s), 2) for p, s in zip(gravity.player_id, gravity.shooter_gravity_index)}


# --------------------------------------------------------------------------- PnR coverage matrix
def pnr_matrix(picks_ps: pd.DataFrame) -> pd.DataFrame:
    """PPP (points per pick) by defensive coverage and by screen location, per role.

    Note: the aggregates only provide coverage and location as separate marginals; the
    coverage x location cross-tab is not available at season level (needs event-level picks).
    """
    rows = []
    for role, covs in (("handler", HANDLER_COV), ("screener", SCREENER_COV)):
        d = picks_ps[picks_ps[f"{role}_total_picks"] >= MIN_PICKS_ROLE]
        buckets = [("coverage", c, f"_vs_{c}") for c in covs] + [("location", l, f"_at_{l}") for l in LOCATIONS]
        for dim, name, s in buckets:
            pc, pt = f"{role}_picks{s}", f"{role}_points{s}"
            if pc not in d:
                continue
            x = d[["player_id", "player_name", pc, pt]].rename(columns={pc: "picks", pt: "points"})
            x = x[x.picks > 0]
            cell = x[x.picks >= MIN_PICKS_CELL].assign(ppp=lambda t: t.points / t.picks)
            top = cell.sort_values("ppp", ascending=False).head(5)
            rows.append(dict(
                role=role, dimension=dim, bucket=name, n_players_role=len(d), n_players=len(x),
                n_players_ranked=len(cell), total_picks=int(x.picks.sum()),
                share_of_role_picks=x.picks.sum() / d[f"{role}_total_picks"].sum(),
                ppp_pooled=x.points.sum() / x.picks.sum() if x.picks.sum() else np.nan,
                ppp_mean_players=cell.ppp.mean(), ppp_std_players=cell.ppp.std(),
                top5=json.dumps([{"player_id": int(r.player_id), "player": r.player_name,
                                  "picks": int(r.picks), "ppp": round(float(r.ppp), 3)}
                                 for r in top.itertuples()], ensure_ascii=False),
            ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- assembly / report
def build_clean_wide(aliases, gravity) -> pd.DataFrame:
    parts = []
    for kind in ("shots", "drives", "picks"):
        t, _ = clean_table(kind, aliases, by_team=True)
        meta = t[["player_id", "team_id", "player_name", "team_name"]]
        body = t.drop(columns=["player_name", "team_name"]).set_index(["player_id", "team_id"])
        body = body.rename(columns=lambda c: f"{kind}_{c}")
        parts.append((meta, body))
    meta = pd.concat([m for m, _ in parts]).drop_duplicates(["player_id", "team_id"]).set_index(["player_id", "team_id"])
    gp = pd.concat([b[[f"{k}_games_played"]].rename(columns=lambda _: "games_played")
                    for k, (_, b) in zip(("shots", "drives", "picks"), parts)]).groupby(level=[0, 1]).max()
    wide = meta.join([b for _, b in parts], how="left").join(gp)
    wide = wide.reset_index()
    gmap = gravity_dict(gravity)
    wide["shooter_gravity_index"] = wide.player_id.map(gmap)
    return wide


def conclusions(shots_ps, picks_ps, gravity, matrix) -> list[str]:
    out = []
    for role in ("handler", "screener"):
        m = matrix[(matrix.role == role) & (matrix.dimension == "coverage") & (matrix.total_picks >= 1000)]
        b, w = m.loc[m.ppp_pooled.idxmax()], m.loc[m.ppp_pooled.idxmin()]
        out.append(f"{role.capitalize()}: mejor cobertura rival para el atacante = '{b.bucket}' ({b.ppp_pooled:.3f} PPP, "
                   f"{int(b.total_picks)} picks) vs peor = '{w.bucket}' ({w.ppp_pooled:.3f} PPP, {int(w.total_picks)} picks); "
                   f"brecha {b.ppp_pooled - w.ppp_pooled:+.3f} PPP.")
    s = shots_ps
    three_pct = s.three_mades.sum() / s.three_attempts.sum()
    op_a = (s.three_attempts - s.contested_three_attempts).sum()
    op_m = (s.three_mades - s.contested_three_mades).sum()
    ct_pct = s.contested_three_mades.sum() / s.contested_three_attempts.sum()
    out.append(f"Triples liga: abiertos/ligeros {op_m / op_a:.1%} ({op_a / s.three_attempts.sum():.0%} del volumen) vs "
               f"contestados {ct_pct:.1%}; media global {three_pct:.1%}.")
    cns = s.cns_three_mades.sum() / s.cns_three_attempts.sum()
    od = s.od_three_mades.sum() / s.od_three_attempts.sum()
    out.append(f"Triples catch&shoot {cns:.1%} ({s.cns_three_attempts.sum() / s.three_attempts.sum():.0%} del volumen) vs "
               f"tras bote {od:.1%}.")
    t = gravity.head(3)
    top = "; ".join(f"{r.player_name} ({r.shooter_gravity_index:.0f}: {r.three_pa_pg:.1f} 3PA/p, {r.open3_pct:.1%} abierto)"
                    for r in t.itertuples())
    out.append(f"Gravedad perimetral: {len(gravity)} tiradores cualificados (>= {MIN_THREE_ATT} 3PA); top-3 -> {top}.")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    aliases = load_aliases()

    print("== Limpieza ==")
    for kind in ("shots", "drives", "picks"):
        _, info = clean_table(kind, aliases)
        v = validate_rebuild(kind, aliases)
        print(f"{kind:7s} raw={info['raw_rows']} total_dropped={info['total_rows_dropped']} clean={info['clean_rows']} | "
              f"tasas {v['matched']}/{v['rate_cols']} verificadas vs original (filas sin fusionar), "
              f"{len(info['rate_cols_not_rebuilt'])} sin regla (descartadas)")
        if v["mismatch"] or info["rate_cols_not_rebuilt"]:
            print("   no coinciden:", v["mismatch"][:8], "| sin regla:", info["rate_cols_not_rebuilt"])

    shots_ps = player_season_view("shots", aliases)
    picks_ps = player_season_view("picks", aliases)
    gravity = shooter_gravity(shots_ps)
    gdict = gravity_dict(gravity)
    matrix = pnr_matrix(picks_ps)

    wide = build_clean_wide(aliases, gravity)
    wide.to_parquet(OUT_DIR / "acb_clean_aggregates.parquet", index=False)
    matrix.to_parquet(OUT_DIR / "acb_pnr_coverage_matrix.parquet", index=False)
    (OUT_DIR / "shooter_gravity.json").write_text(json.dumps(gdict), encoding="utf-8")
    print(f"\nGuardado: acb_clean_aggregates.parquet {wide.shape}, matriz PnR {matrix.shape}, gravity {len(gdict)} jugadores")

    print("\n== Top-10 shooter_gravity_index ==")
    print(gravity.head(10).round(3).to_string(index=False))
    print("\n== Matriz PnR (PPP = puntos por pick) ==")
    print(matrix.drop(columns="top5").round(3).to_string(index=False))
    print("\n== Top-5 por cobertura (handler) ==")
    for r in matrix[(matrix.role == "handler") & (matrix.dimension == "coverage")].itertuples():
        print(f"  {r.bucket:7s}", [f"{t['player']} {t['ppp']} ({t['picks']})" for t in json.loads(r.top5)])

    print("\n== 5 conclusiones numericas ACB 2025/26 ==")
    for i, c in enumerate(conclusions(shots_ps, picks_ps, gravity, matrix), 1):
        print(f"{i}. {c}")


if __name__ == "__main__":
    main()
