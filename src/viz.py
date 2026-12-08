"""Publication-grade figures for SkillCorner Open Data Basketball (ACB 2025/26).

Generates two 300-DPI figures in outputs/:
  1. outputs/fig1_spatial_geometry_court.png
  2. outputs/fig2_model_shap_and_acb_matrix.png

Usage: py src/viz.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplbasketball import Court

ROOT = Path(__file__).resolve().parents[1]
MATCHES_DIR = ROOT / "data" / "matches"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_DARK_BLUE = "#004470"
C_VERMILION = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_GREY = "#595959"
C_LIGHT_BG = "#F8F9FA"

HOOP_X = 41.75
POST_FRAMES = 25  # +1.0 s at 25 FPS

FEAT_LABELS = {
    "offball_spacing_mean_dist": "Spacing sin balon (dist. media)",
    "handler_speed_post_1s": "Velocidad handler (+1.0s)",
    "handler_screener_dist": "Dist. handler-bloqueador",
    "scrDefType_soft": "Cobertura bloqueador: Soft",
    "shotClock": "Reloj de posesion restante",
    "screen_angle_deg": "Angulo del bloqueo (deg)",
    "scr_def_dist": "Dist. bloqueador-defensor",
    "bhr_def_dist": "Dist. handler-defensor",
    "offball_gravity_mean": "Gravedad media sin balon",
    "dist_to_basket": "Distancia al aro (handler)",
    "effective_help_cost": "Coste efectivo de ayuda",
    "help_defender_gravity": "Gravedad en defensor de ayuda",
    "min_help_dist": "Dist. minima ayuda al pasillo",
    "offball_spacing_hull_area": "Area convex hull sin balon",
    "bhrDefType_switch": "Cobertura handler: Switch",
    "bhrDefType_over": "Cobertura handler: Over",
    "bhrDefType_under": "Cobertura handler: Under",
    "scrDefType_show": "Cobertura bloqueador: Show",
    "scrDefType_switch": "Cobertura bloqueador: Switch",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_game_meta(game_id: str) -> tuple[int, str, str, dict[int, tuple[str, str]]]:
    with open(MATCHES_DIR / game_id / f"{game_id}_game_data.json", encoding="utf-8") as f:
        gd = json.load(f)
    ht, at = gd["homeTeam"], gd["awayTeam"]
    roster = {}
    for team in (ht, at):
        for p in team.get("players", []):
            name = p.get("shortName") or p.get("name") or str(p["playerId"])
            jersey = str(p.get("jersey", p.get("number", "")))
            roster[int(p["playerId"])] = (name, jersey)
    return int(ht["teamId"]), ht["teamName"], at["teamName"], roster


def load_two_frames(game_id: str, f0: int, f1: int) -> dict[int, dict]:
    needed = {f0, f1}
    last = max(needed)
    out = {}
    path = MATCHES_DIR / game_id / f"{game_id}_tracking_data.jsonl.gz"
    with gzip.open(path, "rb") as f:
        for line in f:
            try:
                idx = int(line[12:line.index(b",")])
            except ValueError:
                continue
            if idx in needed:
                r = json.loads(line)
                out[idx] = {
                    "home": {int(p["playerId"]): (float(p["xyz"][0]), float(p["xyz"][1]), str(p.get("jersey", "")))
                             for p in (r.get("homePlayers") or []) if p.get("xyz")},
                    "away": {int(p["playerId"]): (float(p["xyz"][0]), float(p["xyz"][1]), str(p.get("jersey", "")))
                             for p in (r.get("awayPlayers") or []) if p.get("xyz")},
                }
            elif idx > last:
                break
    return out


def select_plays(preds: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    hi_pool = preds[
        preds["bhrDefType"].isin(["over", "under"])
        & (preds["is_advantage_created"] == True)
        & (preds["pts_scored"] > 0)
        & (preds["involved_pred_error"] < 1.5)
        & (preds["help_defender_gravity"] >= 80.0)
    ].sort_values("xPnR_advantage_prob", ascending=False)
    if hi_pool.empty:
        hi_pool = preds[
            preds["bhrDefType"].isin(["over", "under"]) & (preds["is_advantage_created"] == True)
        ].sort_values("xPnR_advantage_prob", ascending=False)

    lo_pool = preds[
        (preds["bhrDefType"] == "switch")
        & (preds["is_advantage_created"] == False)
        & (preds["pts_scored"] == 0)
        & (preds["involved_pred_error"] < 1.5)
    ].sort_values("xPnR_advantage_prob", ascending=True)
    if lo_pool.empty:
        lo_pool = preds[preds["bhrDefType"] == "switch"].sort_values("xPnR_advantage_prob", ascending=True)

    return hi_pool.iloc[0], lo_pool.iloc[0]


def _fmt_clock(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d}"


def draw_play_panel(ax: plt.Axes, play: pd.Series, panel_tag: str) -> dict:
    game_id = str(play["gameId"])
    f0 = int(play["frame"])
    f1 = f0 + POST_FRAMES
    home_id, home_name, away_name, roster = load_game_meta(game_id)
    frames = load_two_frames(game_id, f0, f1)

    off_side = "home" if int(play["offTeamId"]) == home_id else "away"
    def_side = "away" if off_side == "home" else "home"
    off_team = home_name if off_side == "home" else away_name
    def_team = away_name if off_side == "home" else home_name

    # Flip coordinates if attacking +x so both panels consistently attack left hoop (-41.75, 0)
    flip = -1.0 if float(play["attack_hoop_x"]) > 0 else 1.0
    t_xy = lambda xy: np.array([flip * xy[0], flip * xy[1]], dtype=float)

    court = Court(court_type="fiba", origin="center", units="ft")
    court.draw(ax=ax, orientation="hl", court_color="#FAF8F5", paint_color="#EFECE6",
               line_color="#444444", line_alpha=0.85, line_width=1.1, pad=2.5)

    hoop = np.array([-HOOP_X, 0.0])
    off0, dfn0 = frames[f0][off_side], frames[f0][def_side]
    off1, dfn1 = frames.get(f1, {}).get(off_side, {}), frames.get(f1, {}).get(def_side, {})

    handler_id = int(play["handlerId"])
    screener_id = int(play["screenerId"])
    help_def_id = int(play["help_defender_id"]) if pd.notna(play.get("help_defender_id")) else -1
    help_att_id = int(play["help_nearest_attacker_id"]) if pd.notna(play.get("help_nearest_attacker_id")) else -1

    h0 = t_xy(off0[handler_id][:2])
    s0 = t_xy(off0[screener_id][:2])

    # Screen angle triangle: screener -> hoop and screener -> handler
    tri = patches.Polygon([s0, h0, hoop], closed=True, facecolor=C_AMBER, alpha=0.10, edgecolor="none", zorder=2)
    ax.add_patch(tri)
    ax.plot([s0[0], hoop[0]], [s0[1], hoop[1]], color=C_AMBER, ls="--", lw=1.6, zorder=3)
    ax.plot([s0[0], h0[0]], [s0[1], h0[1]], color=C_AMBER, ls="-", lw=2.0, zorder=3)
    # Drive corridor (handler -> hoop)
    ax.plot([h0[0], hoop[0]], [h0[1], hoop[1]], color=C_GREY, ls=":", lw=1.2, alpha=0.8, zorder=2)

    # Angle annotation near screener
    v_hoop = hoop - s0
    v_hand = h0 - s0
    a1 = np.degrees(np.arctan2(v_hoop[1], v_hoop[0]))
    a2 = np.degrees(np.arctan2(v_hand[1], v_hand[0]))
    diff = (a2 - a1) % 360
    t1, t2 = (a1, a1 + diff) if diff <= 180 else (a2, a2 + (360 - diff))
    arc = patches.Arc(s0, width=7.5, height=7.5, angle=0, theta1=t1, theta2=t2,
                      color=C_AMBER, lw=2.0, zorder=4)
    ax.add_patch(arc)
    mid_ang = np.radians(0.5 * (t1 + t2))
    ax.text(s0[0] + 5.6 * np.cos(mid_ang), s0[1] + 5.6 * np.sin(mid_ang),
            f"{play['screen_angle_deg']:.0f}°", color="#9A6700", fontsize=8.5,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_AMBER, lw=0.8, alpha=0.9), zorder=8)

    # Plot displacement vectors (+1.0s) and players
    for side_dict0, side_dict1, base_col, is_off in (
        (off0, off1, C_BLUE, True),
        (dfn0, dfn1, C_VERMILION, False),
    ):
        for pid, (x0, y0, jrs) in side_dict0.items():
            p0 = t_xy((x0, y0))
            if pid in side_dict1:
                p1 = t_xy(side_dict1[pid][:2])
                if np.linalg.norm(p1 - p0) > 0.4:
                    lw_arr = 2.0 if pid in (handler_id, screener_id) else 1.2
                    ax.annotate(
                        "", xy=p1, xytext=p0,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25",
                                        color=base_col, lw=lw_arr, alpha=0.85, shrinkA=6, shrinkB=1),
                        zorder=5,
                    )

            # Player marker styling
            size = 210
            ec, lw_m = "white", 1.2
            fc = base_col
            if pid == handler_id:
                size, fc, ec, lw_m = 270, C_DARK_BLUE, C_AMBER, 2.2
            elif pid == screener_id:
                size, ec, lw_m = 240, "#111111", 1.8
            elif pid == help_def_id:
                ec, lw_m = "#111111", 2.0
            elif pid == help_att_id:
                ec, lw_m = C_TEAL, 2.2

            ax.scatter(p0[0], p0[1], s=size, c=fc, edgecolors=ec, linewidths=lw_m, zorder=6)
            label_txt = jrs if jrs else roster.get(pid, ("", ""))[1]
            ax.text(p0[0], p0[1], label_txt, color="white", fontsize=7.5, fontweight="bold",
                    ha="center", va="center", zorder=7)

    # Highlight help defender -> guarded shooter gravity link
    if help_def_id in dfn0 and help_att_id in off0:
        hd_xy = t_xy(dfn0[help_def_id][:2])
        ha_xy = t_xy(off0[help_att_id][:2])
        ax.plot([hd_xy[0], ha_xy[0]], [hd_xy[1], ha_xy[1]], color=C_TEAL, ls="-.", lw=1.3, alpha=0.9, zorder=4)
        dx_off = 9.0 if ha_xy[0] < -25 else (-6.5 if ha_xy[0] > -12 else 6.0)
        dy_off = -5.5 if ha_xy[1] > 8 else (5.5 if ha_xy[1] < -8 else 7.0)
        ax.annotate(
            f"Grav. tirador: {play['help_defender_gravity']:.0f}",
            xy=ha_xy, xytext=(ha_xy[0] + dx_off, ha_xy[1] + dy_off),
            fontsize=8, fontweight="bold", color="#00664B",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.9, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
            zorder=9,
        )

    # Clean in-panel title & KPI box
    cov_str = f"{play['bhrDefType'].upper()} / {play['scrDefType'].upper()}"
    ax.set_title(
        f"{panel_tag}  {off_team} vs {def_team}  (Q{int(play['period'])} {_fmt_clock(play['gameClock'])}) — {cov_str}",
        fontsize=10, fontweight="bold", pad=8, color="#1A1A1A",
    )

    outcome_str = f"Ventaja: {'SI' if play['is_advantage_created'] else 'NO'} ({int(play['pts_scored'])} pts)"
    badge = (
        f"xPnR P(ventaja): {play['xPnR_advantage_prob']:.1%}\n"
        f"Grav. ayuda: {play['help_defender_gravity']:.1f}  |  Dist. ayuda: {play['min_help_dist']:.1f} ft\n"
        f"Spacing sin balon: {play['offball_spacing_mean_dist']:.1f} ft  |  Vel. +1s: {play['handler_speed_post_1s']:.1f} ft/s\n"
        f"{outcome_str}"
    )
    ax.text(
        0.98, 0.03, badge, transform=ax.transAxes, fontsize=8.0, ha="right", va="bottom",
        family="DejaVu Sans", color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#BBBBBB", lw=0.9, alpha=0.93),
        zorder=10,
    )
    return {
        "gameId": game_id,
        "pickId": play["pickId"],
        "matchup": f"{off_team} vs {def_team}",
        "period": int(play["period"]),
        "clock": _fmt_clock(play["gameClock"]),
        "frame": f0,
        "coverage": cov_str,
        "xPnR": float(play["xPnR_advantage_prob"]),
        "help_gravity": float(play["help_defender_gravity"]),
        "screen_angle": float(play["screen_angle_deg"]),
        "pts": int(play["pts_scored"]),
    }


def make_fig1(preds: pd.DataFrame) -> tuple[dict, dict]:
    hi_play, lo_play = select_plays(preds)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=300)
    info_hi = draw_play_panel(axes[0], hi_play, "A.")
    info_lo = draw_play_panel(axes[1], lo_play, "B.")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_DARK_BLUE,
                   markeredgecolor=C_AMBER, markeredgewidth=2, markersize=9, label="Ball-handler"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE,
                   markeredgecolor="#111111", markeredgewidth=1.5, markersize=9, label="Bloqueador / Ataque"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_VERMILION,
                   markeredgecolor="white", markersize=9, label="Defensa (borde negro = ayuda)"),
        plt.Line2D([0], [0], color=C_AMBER, lw=2, ls="-", label="Angulo del bloqueo"),
        plt.Line2D([0], [0], color=C_TEAL, lw=1.5, ls="-.", label="Gravedad en defensor de ayuda"),
        plt.Line2D([0], [0], color=C_GREY, lw=1.6, marker=">", markersize=6, label="Vector desplazamiento (+1.0 s)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True,
               facecolor="white", edgecolor="#DDDDDD", fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 1.0])
    out = OUT_DIR / "fig1_spatial_geometry_court.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardada: {out}")
    return info_hi, info_lo


def make_fig2() -> None:
    shap_df = pd.read_parquet(PROC_DIR / "shap_summary.parquet").head(10).copy()
    wide = pd.read_parquet(PROC_DIR / "acb_clean_aggregates.parquet")
    mat = pd.read_parquet(PROC_DIR / "acb_pnr_coverage_matrix.parquet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=300,
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})

    # --- Panel A: SHAP horizontal bar chart ---
    shap_plot = shap_df.iloc[::-1].reset_index(drop=True)
    labels = [FEAT_LABELS.get(f, f) for f in shap_plot["feature"]]
    colors = [C_BLUE if d == "+" else C_VERMILION for d in shap_plot["direction"]]
    y_pos = np.arange(len(shap_plot))

    bars = ax1.barh(y_pos, shap_plot["mean_abs_shap"], color=colors, height=0.68, alpha=0.90, edgecolor="none")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Importancia SHAP media absoluta |SHAP| (log-odds OOF)", fontsize=9.5, fontweight="bold")
    model_name = shap_df["model"].iloc[0]
    ax1.set_title(f"A. Drivers espaciales de ventaja PnR ({model_name}, 10-Fold CV)",
                  fontsize=10, fontweight="bold", pad=10, loc="left")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(0, shap_plot["mean_abs_shap"].max() * 1.24)

    for bar, val, d in zip(bars, shap_plot["mean_abs_shap"], shap_plot["direction"]):
        sign_txt = "(+)" if d == "+" else "(-)"
        ax1.text(val + 0.004, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f} {sign_txt}", va="center", ha="left", fontsize=8.3, color="#222222")

    leg_a = [
        patches.Patch(color=C_BLUE, label="Mayor valor -> + P(ventaja)"),
        patches.Patch(color=C_VERMILION, label="Mayor valor -> - P(ventaja)"),
    ]
    ax1.legend(handles=leg_a, loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3)

    # --- Panel B: ACB 2025/26 (293 games) PnR Coverage x Shooter Gravity ---
    covs = ["over", "under", "switch"]
    cov_labels = ["Over\n(66% vol.)", "Under\n(15% vol.)", "Switch\n(18% vol.)"]
    cols = ["picks_handler_total_picks"] + [
        f"picks_handler_{k}_vs_{c}" for c in covs for k in ("picks", "points")
    ]
    ps = wide.groupby("player_id", as_index=False).agg(
        {**{c: "sum" for c in cols}, "shooter_gravity_index": "first", "player_name": "first"}
    )
    h = ps[ps["picks_handler_total_picks"] >= 50].copy()
    h["grav_high"] = h["shooter_gravity_index"].fillna(0) >= 60.0

    # Pooled PPP by gravity tier per coverage + individual player scatter
    x = np.arange(len(covs))
    w_bar = 0.34
    rng = np.random.default_rng(42)

    ppp_high, ppp_low, n_high, n_low = [], [], [], []
    for i, c in enumerate(covs):
        sub = h[h[f"picks_handler_picks_vs_{c}"] >= 15].copy()
        sub["ppp"] = sub[f"picks_handler_points_vs_{c}"] / sub[f"picks_handler_picks_vs_{c}"]
        g_hi = sub[sub["grav_high"]]
        g_lo = sub[~sub["grav_high"]]
        ppp_high.append(g_hi[f"picks_handler_points_vs_{c}"].sum() / g_hi[f"picks_handler_picks_vs_{c}"].sum())
        ppp_low.append(g_lo[f"picks_handler_points_vs_{c}"].sum() / g_lo[f"picks_handler_picks_vs_{c}"].sum())
        n_high.append(len(g_hi))
        n_low.append(len(g_lo))

        # Individual player points (subtle jitter)
        ax2.scatter(
            np.full(len(g_hi), i - w_bar / 2) + rng.uniform(-0.07, 0.07, len(g_hi)),
            g_hi["ppp"], s=np.clip(g_hi[f"picks_handler_picks_vs_{c}"] * 0.45, 14, 95),
            color=C_BLUE, alpha=0.28, edgecolors="none", zorder=3,
        )
        ax2.scatter(
            np.full(len(g_lo), i + w_bar / 2) + rng.uniform(-0.07, 0.07, len(g_lo)),
            g_lo["ppp"], s=np.clip(g_lo[f"picks_handler_picks_vs_{c}"] * 0.45, 14, 95),
            color=C_AMBER, alpha=0.32, edgecolors="none", zorder=3,
        )

    b1 = ax2.bar(x - w_bar / 2, ppp_high, width=w_bar, color=C_BLUE, alpha=0.82,
                 edgecolor=C_DARK_BLUE, lw=0.8, label="Handlers Alta Gravedad (indice >= 60)", zorder=2)
    b2 = ax2.bar(x + w_bar / 2, ppp_low, width=w_bar, color=C_AMBER, alpha=0.82,
                 edgecolor="#9A6700", lw=0.8, label="Handlers Media/Baja Gravedad (< 60)", zorder=2)

    # Overlay season-pooled ACB PPP from acb_pnr_coverage_matrix.parquet
    mat_h = mat[(mat["role"] == "handler") & (mat["dimension"] == "coverage")].set_index("bucket")
    pooled_vals = [float(mat_h.loc[c, "ppp_pooled"]) for c in covs]
    ax2.plot(x, pooled_vals, color=C_TEAL, marker="D", markersize=6.5, lw=1.8, ls="--",
             label="Media ponderada Liga ACB (293 partidos)", zorder=5)

    for rect, val, n_p in zip(b1, ppp_high, n_high):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.03, f"{val:.3f}\n(n={n_p})",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARK_BLUE)
    for rect, val, n_p in zip(b2, ppp_low, n_low):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.04, f"{val:.3f}\n(n={n_p})",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#8A5A00")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cov_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Puntos por Pick (PPP, solo handler)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0.0, 1.25)
    ax2.set_title("B. Eficiencia PnR por cobertura y gravedad (ACB 2025/26, 293 part.)",
                  fontsize=10, fontweight="bold", pad=10, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    fig.tight_layout(w_pad=2.5)
    out = OUT_DIR / "fig2_model_shap_and_acb_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardada: {out}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(PROC_DIR / "model_predictions.parquet")
    info_hi, info_lo = make_fig1(preds)
    make_fig2()
    print("\nJugadas seleccionadas para Fig 1:")
    print("  Panel A (Alto xPnR):", info_hi)
    print("  Panel B (Bajo xPnR):", info_lo)


if __name__ == "__main__":
    main()
