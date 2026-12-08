# Geometry of Advantage: Pick-and-Roll Spacing, Coverage, and Perimeter Gravity in Liga ACB 2025/26

## Executive Summary

Ball screens anchor half-court offense in Liga ACB, yet box-score counts cannot separate whether pick-and-roll (PnR) efficiency comes from defensive scheme, screen geometry, or perimeter shooting gravity. This project bridges SkillCorner 25 FPS broadcast tracking from 10 ACB 2025/26 games with season aggregates across 293 games to answer one tactical question: **how do pick-frame court geometry and perimeter shooter gravity jointly govern advantage creation across defensive coverages?** Pairing a causal 5.0-second advantage model (`xPnR`) with a season-calibrated `shooter_gravity_index`, we quantify how off-ball spacing, screen angle, and help-defender opportunity cost determine when `switch` neutralizes ball screens and when going `under` becomes prohibitive.

## Methodology

Our pipeline connects two scales of SkillCorner Open Data Basketball (FIBA court, 91.86 × 49.21 ft, origin at center, hoops at `x = ±41.75 ft`):

- **Season Aggregates & Shooter Gravity (`src/aggregates.py`):** We clean the 293-game `shots`, `drives`, and `picks` aggregates by resolving split player IDs via `data/player_id_aliases.csv`, removing traded-player `"total"` rows to avoid double counting, summing raw counts, and recomputing rate metrics. For 182 qualified shooters (`≥ 25` three-point attempts across corner and above-the-break zones), we build a 0–100 `shooter_gravity_index` weighting three-point attempts per game (40%), open/light three-point accuracy shrunk toward the league mean with a 20-attempt prior (40%), and catch-and-shoot three-point share (20%); non-qualifying players default to 50.0 in tracking joins.
- **Spatial PnR Extraction & 5-Second Causal Window (`src/spatial_pnr.py`):** Across all 10 tracked games (1,520 picks; 100% synced at 25 FPS), we orient attacks using `possessions.leftHoop` (mean offensive x-coordinate as fallback). To isolate screen-induced advantage, `led_to_open_shot` (`open`/`light` contest), `led_to_drive`, and `led_to_long_closeout` (`startDistance > 12 ft`) are bounded strictly to attacking events within 125 frames (5.0 s) after `picks.frame` inside the same `chanceId`. Any of these three sets `is_advantage_created = True`; team points are reconstructed solely from `shots` plus `free_throws`. At each pick frame we compute handler-to-basket distance, defender separations (`bhr_def_dist`, `scr_def_dist`), screen tightness (`handler_screener_dist`), `screen_angle_deg`, minimum help distance to the drive lane (`min_help_dist`), off-ball spacing spread, smoothed 1.0-second post-screen handler speed, mean off-ball gravity, help-defender gravity, and `effective_help_cost`.
- **Leakage-Free Validation (`src/model.py`):** Filtering to `involved_pred_error < 4.0 ft` (1,517 picks), we compare `LogisticRegression` (standardized numerics, one-hot `bhrDefType`/`scrDefType`) against regularized `LGBMClassifier` (`max_depth=3`, `num_leaves=7`, `min_child_samples=30`, `learning_rate=0.03`, `n_estimators=150`) using 10-fold `GroupKFold` grouped by `gameId`, computing out-of-fold SHAP attributions on the winning model.

## Key Findings & Tactical Implications

Within 5.0 seconds of a screen, 41.3% of ACB picks generate an advantage (11.2% open/light shot, 24.1% drive, 14.3% long closeout). Defenses going `over` concede advantage on 42.9% of picks versus 35.2% against `switch` (+7.7 percentage points; two-proportion z = 2.10, p = 0.036; `under` = 40.1%, chi-square p = 0.101), mirrored in scoring yield (0.891 vs 0.736 points per pick; Mann-Whitney p = 0.073).

![Spatial geometry comparison of high-advantage Over/Soft PnR vs contained Switch PnR](outputs/fig1_spatial_geometry_court.png)
*Figure 1: Real ACB 2025/26 ball screens on a FIBA half-court with +1.0 s displacement vectors and screen-angle geometry. Left: Lenovo Tenerife vs Real Madrid (Q3 5:41, `OVER/SOFT`, `xPnR` = 66.9%, 161° angle, 39.9 ft spacing, 83.0 help gravity, 2 pts). Right: Valencia BC vs Malaga (Q2 3:17, `SWITCH/SWITCH`, `xPnR` = 12.3%, 81° angle, 17.2 ft spacing, 0 pts).*

In 10-game `GroupKFold`, `LogisticRegression` beats `LGBMClassifier` across every metric (ROC-AUC 0.569 vs 0.543; Brier 0.240 vs 0.245; Log-Loss 0.674 vs 0.683), showing that linear spatial geometry generalizes better than boosted trees at 10-game scale. Out-of-fold SHAP highlights off-ball spacing mean distance (`|SHAP| = 0.220`, positive) and 1.0-second post-screen handler speed (`0.136`, positive) as the dominant advantage drivers, followed by tighter handler–screener contact (`0.109`), `soft` drop coverage (`0.100`, negative), lower shot clock (`0.086`), wider screen angle (`0.072`, positive), and defender separations (`0.068` and `0.057`).

![Out-of-fold SHAP feature importances and 293-game ACB coverage efficiency by shooter gravity](outputs/fig2_model_shap_and_acb_matrix.png)
*Figure 2: Left—top out-of-fold SHAP drivers of 5-second PnR advantage creation. Right—293-game ACB 2025/26 handler PPP across `over`, `under`, and `switch`, split by `shooter_gravity_index` (102 handlers with ≥ 50 picks).*

Across all 293 ACB games, handler PPP reaches 0.778 vs `under`, 0.701 vs `over`, and 0.663 vs `switch`. High-gravity handlers (`shooter_gravity_index >= 60`) punish `under` for **0.878 PPP** (+0.125 PPP above medium/low-gravity peers at 0.753 PPP), whereas switching suppresses both tiers (0.698 and 0.652 PPP). Tactically, offenses gain more from widening off-ball spacing and tightening screen contact than from adding raw PnR volume, while defenses should reserve `under` for low-gravity handlers and switch with compact weak-side positioning against high-gravity lineups.

## Reproduction Instructions

1. Clone the repository and create a clean Python 3.11+ virtual environment.
2. Install packages: `pip install -r requirements.txt`
3. Place SkillCorner Basketball Open Data files under `data/` (`player_id_aliases.csv`, `aggregates/acb_*aggregates_20252026.csv`, and `matches/{gameId}/`).
4. Run the full end-to-end pipeline (~1 minute): `python run_pipeline.py`

Processed tables are saved to `data/processed/` and both 300-DPI figures to `outputs/`.

## License

Released under the **MIT License** — see [LICENSE](LICENSE).
