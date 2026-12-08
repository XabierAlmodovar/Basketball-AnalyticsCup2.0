# Geometry of Advantage: Ex-Ante Pick-and-Roll Spacing, Continuous Gravity, and ACOE in Liga ACB 2025/26

## Executive Summary

Pick-and-roll (PnR) coverage tables (`over`, `under`, `switch`) describe final scoring but hide the pre-action geometry creating or neutralizing advantage. Bridging SkillCorner 25 FPS tracking from 10 Liga Endesa ACB 2025/26 games with 293-game season aggregates, we ask: **how do ex-ante screen geometry and continuous shooter gravity govern PnR advantage creation across coverages?** We combine an ex-ante spatial model (`xPnR`), Bayesian-shrunk **Advantage Created Over Expected (`ACOE`)**, and a continuous 0–100 `shooter_gravity_index`, packaged as `acb-spatial-pnr`.

## Methodology

Our pipeline connects both SkillCorner scales on a FIBA court (91.86 × 49.21 ft, center origin, hoops at `x = ±41.75 ft`):

- **Canonical Cleaning & Gravity (`src/aggregates.py`):** Across 293-game `shots`, `drives`, and `picks` aggregates, we resolve split IDs via `data/player_id_aliases.csv`, drop `"total"` rows, sum counts, and audit rebuilt rates. Avoiding cutoff jumps (e.g., defaulting non-shooters to 50.0), `build_shooter_gravity()` scores all 307 players (`games_played > 0`) continuously from 0 to 100. Open 3P% is shrunk toward league mean (`m = 25` prior) and combined with log-scaled expected open 3PM/game plus a smooth shooting gate, placing 47 zero-3PA interiors at 0.0 and elite snipers up to 100.0 (Matt Thomas, Francisco Alonso, Derek Needham, Álex Reyes, Patty Mills).
- **Ex-Ante Spatial Extraction (`src/spatial_pnr.py`):** Across 1,520 tracked picks (25 FPS; hoop anchored on `possessions.leftHoop`), we compute exclusively `t <= 0 s` features: pre-screen `handler_approach_speed` (`[f - 25, f]`), `scr_def_drop_depth`, `bhr_def_screen_margin` (`over` −1.80 ft, `switch` −0.16 ft, `under` +1.25 ft), `screen_angle_deg`, `handler_screener_dist`, `min_help_dist`, 1-to-1 `offball_guarding_dist`, off-ball spacing, `help_defender_gravity`, and `effective_help_cost`. Causal outcomes (`led_to_open_shot`, `led_to_drive`, `led_to_long_closeout > 12 ft` -> `is_advantage_created`) and `pts_scored` (field goals plus free throws from in-window fouls) are strictly bounded to 125 frames (5.0 s) inside the same `chanceId`. Tracking confirms `help_defender_gravity` correlates with `t = 0 s` help-defender guarding distance (`help_att_guarding_dist`: `r = +0.171, p = 1.85 × 10⁻¹¹`; `offball_gravity_mean` vs. `offball_guarding_dist`: `r = +0.085, p = 9.19 × 10⁻⁴`).
- **GroupKFold CV & Shrunk ACOE (`src/model.py`):** Filtering to `involved_pred_error < 4.0 ft` (1,517 picks) and excluding post-hoc `picks.direct`, `fit_xpnr_model()` models 5 s advantage from strictly `t <= 0 s` features conditioned on coverage (`bhrDefType`, `scrDefType`), comparing `LogisticRegression` vs. regularized `LGBMClassifier` via 10-fold `GroupKFold` (`gameId`) for OOF SHAP and Bayesian-shrunk `ACOE` (`acoe_shrunk_pp = acoe_per_pick * n / (n + 15)`).

## Key Findings, Scouting ACOE & Tactical Implications

Within 5.0 s, 41.3% of ACB picks create advantage (24.1% drive, 14.4% long closeout, 11.3% open/light shot). Defenses going `over` (42.9%) vs. `switch` (35.2%) show a directional advantage gap (+7.7 pp; unadjusted z-test p = 0.036; omnibus chi-square p = 0.101; `under` = 40.1%), echoed in 5 s scoring (0.526 vs. 0.389 PPP; `under` = 0.444; Mann-Whitney p = 0.054).

![Spatial comparison of Tenerife vs Real Madrid Over/Soft PnR and Valencia vs Malaga Switch PnR](outputs/fig1_spatial_geometry_court.png)
*Figure 1: Contrasting ACB 2025/26 ball screens on a FIBA half-court (+1.0 s vectors). Left: Bruno Fitipaldo and Giorgi Shermadini attack Facundo Campazzo (`OVER`) and Walter Tavares (`SOFT`, −8.0 ft drop) with 39.9 ft spacing and Aaron Doornekamp (gravity 80) stretching Trey Lyles (`xPnR` = 64.7%, advantage created, 0 pts in 5 s). Right: Kameron Taylor and Braxton Key face Jonathan Barreiro / James Webb `SWITCH` (−1.7 ft drop, 17.2 ft spacing, `xPnR` = 8.3%, 0 pts).*

Under 10-game `GroupKFold`, `LogisticRegression` beats `LGBMClassifier` on every metric (ROC-AUC 0.561 vs. 0.540; Brier 0.2416 vs. 0.2450, beating the 0.2424 constant baseline and 0.2430 OOF baseline; Log-Loss 0.6766 vs. 0.6839). Top OOF SHAP drivers: off-ball spacing (`0.208`, `+`), handler–screener distance (`0.159`, `−`), screener–defender distance (`0.130`, `+`), `scr_def_drop_depth` (`0.093`, `+`), shot clock (`0.092`, `−`), `bhr_def_dist` (`0.082`, `+`), `bhr_def_screen_margin` (`0.073`, `−`), `handler_approach_speed` (`0.066`, `+`), `soft` coverage (`0.064`, `−`), and `effective_help_cost` (`0.060`, `+`).

![OOF SHAP feature importances and 293-game ACB coverage efficiency by shooter gravity](outputs/fig2_model_shap_and_acb_matrix.png)
*Figure 2: Left—top ten OOF SHAP drivers of 5 s PnR advantage. Right—293-game ACB handler PPP across `over`, `under`, and `switch`, split by top-tertile gravity (`index >= 70`) with 10-game shrunk ACOE leaders.*

As a scalable proof-of-concept for expanded EULA datasets, 10-game shrunk `ACOE` (≥ 15 picks, `k = 15`) ranks handlers **Kendrick Perry** (+14.9 pp shrunk / +23.6 raw), **Hugo Benitez** (+13.0 / +22.8), **Gonzalo Corbalán** (+11.5 / +23.0), **Melwin Pantzar** (+10.9 / +15.9), and **Théo Maledon** (+9.9 / +17.7); screeners **Bassala Bagayoko** (+16.2 / +27.8), **Jordan Sakho** (+13.7 / +22.3), and **Konstantin Kostadinov** (+11.8 / +21.6). Across 293 games, elite-gravity handlers (`>= 70`) punish `under` for **0.869 PPP** (+0.114 over `< 70` peers at 0.755 PPP), while switching holds lower-gravity handlers to **0.636 PPP**.

## Open-Source Potential & PySport Ecosystem Integration

Packaged via `pyproject.toml` as `acb-spatial-pnr` (Python ≥ 3.10, MIT), this library exposes pure, path-agnostic functions (`compute_pick_geometry`, `build_shooter_gravity`, `fit_xpnr_model`) verified by `pytest` (`tests/test_geometry.py`) and GitHub Actions CI, designed for integration with `kloppy` and `mplbasketball` as a reusable FIBA/NBA PnR toolkit.

## Reproduction Instructions

1. Clone this repository into Python 3.10+.
2. Install: `pip install -e ".[dev]"` (or `pip install -r requirements.txt`).
3. Place SkillCorner Open Data under `data/` (`player_id_aliases.csv`, `aggregates/`, `matches/{gameId}/`).
4. Run: `pytest && python run_pipeline.py`

## License

MIT License — see [LICENSE.md](LICENSE.md).
