# Geometry of Advantage: Ex-Ante Pick-and-Roll Spacing, Continuous Gravity, and ACOE in Liga ACB 2025/26

## Executive Summary

Pick-and-roll (PnR) tables by defensive coverage (`over`, `under`, `switch`) describe final scoring but hide the pre-action geometry that creates or neutralizes advantage. Bridging SkillCorner 25 FPS tracking from 10 Liga Endesa ACB 2025/26 games with 293-game season aggregates, we ask: **how do ex-ante screen geometry and continuous shooter gravity govern PnR advantage creation across coverages?** We combine an ex-ante spatial advantage model (`xPnR`), an **Advantage Created Over Expected (`ACOE`)** scouting metric, and a continuous 0–100 `shooter_gravity_index`, packaged as `acb-spatial-pnr`.

## Methodology

Our pipeline connects both SkillCorner Basketball scales on a FIBA court (91.86 × 49.21 ft, center origin, hoops at `x = ±41.75 ft`):

- **Canonical Cleaning & Continuous Gravity (`src/aggregates.py`):** Across the 293-game `shots`, `drives`, and `picks` aggregates, we resolve split IDs via `data/player_id_aliases.csv`, drop `"total"` rows, sum counts, and audit rebuilt rates against delivered values. Avoiding cutoff jumps (like defaulting non-shooting centers to 50.0), `build_shooter_gravity()` scores all 307 players (`games_played > 0`) continuously from 0 to 100. Open three-point accuracy is shrunk toward the league mean (`m = 25` Bayesian prior) and combined with log-scaled expected open threes per game plus a smooth shooting gate, placing 0-3PA interiors at 0.0 (47 players) and elite snipers up to 100.0 (Matt Thomas, Francisco Alonso, Derek Needham, Álex Reyes, Patty Mills).
- **Ex-Ante Spatial Extraction & Gravity Validation (`src/spatial_pnr.py`):** Across 1,520 tracked picks (25 FPS; attacking hoop anchored on `possessions.leftHoop`), we compute exclusively ex-ante spatial features (`t <= 0 s`) without reading future frames: pre-screen `handler_approach_speed` (`[f - 25, f]`), `scr_def_drop_depth`, `bhr_def_screen_margin` (separating `over` at −1.80 ft, `switch` at −0.16 ft, `under` at +1.25 ft), `screen_angle_deg`, `handler_screener_dist`, `min_help_dist`, optimal 1-to-1 `offball_guarding_dist`, off-ball spacing, `help_defender_gravity`, and `effective_help_cost`. Causal labels (`led_to_open_shot`, `led_to_drive`, `led_to_long_closeout > 12 ft`, combined into `is_advantage_created`) span 125 frames (5.0 s) inside the same `chanceId`, with points computed from `shots` plus `free_throws`. Tracking validation confirms `help_defender_gravity` correlates with help recovery distance (`r = +0.171, p = 1.85 × 10⁻¹¹`; `offball_gravity_mean` vs. `offball_guarding_dist`: `r = +0.085, p = 9.19 × 10⁻⁴`), showing high-gravity shooters stretch weak-side defenders and inflate closeout cost.
- **GroupKFold CV & ACOE (`src/model.py`):** Filtering to `involved_pred_error < 4.0 ft` (1,517 picks), `fit_xpnr_model()` models 5-second advantage from strictly `t <= 0 s` spatial covariates conditioned on the assigned coverage scheme (`bhrDefType`, `scrDefType`), comparing `LogisticRegression` against regularized `LGBMClassifier` under 10-fold `GroupKFold` by `gameId` to produce OOF SHAP attributions and `ACOE` residuals (`actual - xPnR_advantage_prob`).

## Key Findings, Scouting ACOE & Tactical Implications

Within 5.0 seconds, 41.3% of ACB picks create advantage (24.1% drive, 14.4% long closeout, 11.3% open/light shot). Defenses going `over` concede advantage on 42.9% of picks versus 35.2% against `switch` (+7.7 pp; z = 2.10, p = 0.036; `under` = 40.1%, chi-square p = 0.101), echoed in scoring yield (0.891 vs. 0.736 PPP; Mann-Whitney p = 0.073).

![Spatial comparison of Tenerife vs Real Madrid Over/Soft PnR and Valencia vs Malaga Switch PnR](outputs/fig1_spatial_geometry_court.png)
*Figure 1: Contrasting ACB 2025/26 ball screens on a FIBA half-court with +1.0 s movement vectors. Left: Bruno Fitipaldo and Giorgi Shermadini attack Facundo Campazzo (`OVER`) and Walter Tavares (`SOFT`, −8.0 ft drop) with 39.9 ft spacing and Aaron Doornekamp (gravity 80) stretching Trey Lyles (`xPnR` = 64.7%, 2 pts). Right: Kameron Taylor and Braxton Key face a tight Jonathan Barreiro / James Webb `SWITCH` (−1.7 ft drop, 17.2 ft spacing, `xPnR` = 8.3%, 0 pts).*

Under 10-game `GroupKFold`, `LogisticRegression` beats `LGBMClassifier` on every metric (ROC-AUC 0.561 vs. 0.540; Brier 0.2416 vs. 0.2450; Log-Loss 0.6766 vs. 0.6839). OOF SHAP identifies off-ball spacing (`|SHAP| = 0.208`, `+`), handler–screener distance (`0.159`, `−`), screener–defender distance (`0.130`, `+`), `scr_def_drop_depth` (`0.093`, `+`), shot clock (`0.092`, `−`), `bhr_def_dist` (`0.082`, `+`), `bhr_def_screen_margin` (`0.073`, `−`), `handler_approach_speed` (`0.066`, `+`), `soft` coverage (`0.064`, `−`), and `effective_help_cost` (`0.060`, `+`) as top drivers.

![OOF SHAP feature importances and 293-game ACB coverage efficiency by shooter gravity](outputs/fig2_model_shap_and_acb_matrix.png)
*Figure 2: Left—top ten OOF SHAP drivers of 5-second PnR advantage. Right—293-game ACB handler PPP across `over`, `under`, and `switch`, split by top-tertile gravity (`index >= 70`) with 10-game ACOE scouting leaders.*

As a scalable proof-of-concept for expanded EULA datasets, 10-game `ACOE` (≥ 15 picks) highlights creators outperforming geometry: handlers **Kendrick Perry** (+23.6 pp/pick, +6.13 total), **Gonzalo Corbalán** (+23.0 pp), **Hugo Benitez** (+22.8 pp), **Théo Maledon** (+17.7 pp), and **Melwin Pantzar** (+15.9 pp); screeners **Bassala Bagayoko** (+27.8 pp, +5.83 total), **Jordan Sakho** (+22.3 pp), and **Konstantin Kostadinov** (+21.6 pp). Across 293 games, elite-gravity handlers (`>= 70`) punish `under` for **0.869 PPP** (+0.114 over `< 70` peers at 0.755 PPP), while switching holds lower-gravity handlers to **0.636 PPP**.

## Open-Source Potential & PySport Ecosystem Integration

Packaged via `pyproject.toml` as `acb-spatial-pnr` (Python ≥ 3.10, MIT), this library exposes pure, path-agnostic functions (`compute_pick_geometry`, `build_shooter_gravity`, `fit_xpnr_model`) verified by `pytest` (`tests/test_geometry.py`). With expanded EULA tracking data or PySport's grant, it can plug directly into `kloppy` loaders and `mplbasketball` plots as a reusable FIBA/NBA PnR toolkit.

## Reproduction Instructions

1. Clone this repository into a Python 3.10+ environment.
2. Install dependencies: `pip install -e ".[dev]"` (or `pip install -r requirements.txt`).
3. Place SkillCorner Open Data under `data/` (`player_id_aliases.csv`, `aggregates/`, `matches/{gameId}/`).
4. Run tests and pipeline (~18 s): `pytest && python run_pipeline.py`

## License

MIT License — see [LICENSE.md](LICENSE.md).
