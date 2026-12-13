# Geometry of Advantage: Ex-Ante Pick-and-Roll Spacing, Out-of-Sample Gravity, and Empirical-Bayes ACOE in Liga ACB 2025/26

## Executive Summary

Pick-and-roll (PnR) coverage tables (`over`, `under`, `switch`) report final scoring while hiding pre-screen geometry. Bridging SkillCorner 25 FPS tracking from 10 Liga Endesa ACB 2025/26 games with 293-game aggregates, we ask: **how do strictly ex-ante screen geometry and shooter gravity govern PnR advantage across coverages?** We deliver a pure ex-ante spatial model (`xPnR`), Empirical-Bayes **Advantage Created Over Expected (`ACOE`)**, and an out-of-sample `shooter_gravity_index`, packaged as `acb-spatial-pnr`.

## Methodology

Our pipeline connects both datasets on a FIBA court (91.86 × 49.21 ft, center origin, SkillCorner hoops at `x = ±40.75 ft`, 0.000 ft error across 1,433 shots):

- **Cleaning & Leave-10-Out Gravity (`src/aggregates.py`):** Across 293-game aggregates, we resolve aliases, drop `"total"` rows, sum counts, and audit rates. Using `three_attempts`, `build_shooter_gravity()` scores 307 players from 0 to 100 via Bayesian open 3P% (`m = 25`), game-shrunk log-volume (`three_attempts / (games_played + 5.0)`), and a shooting gate (`k = 15`), placing 45 zero-3PA interiors at 0.0 and snipers up to 100.0 (Francisco Alonso, Matt Thomas, Álex Reyes). `subtract_tracking_games()` deducts the 10 tracking games (`r = 0.9986`) to prevent leakage.
- **Ex-Ante Spatial Extraction (`src/spatial_pnr.py`):** Across 1,520 picks (100% anchored on `possessions.leftHoop`), we compute exclusively `t <= 0 s` features: approach speed, drop depth, `bhr_def_screen_margin` (clean `n = 1,517`: `over` −1.81 ft, `switch` −0.25 ft, `under` +1.20 ft), screen angle, pairwise distances, Hungarian guarding distance, off-ball spacing, leave-10-out gravity, and help cost. Outcomes (`open`/`light` shot, `drive`, or `closeout > 12 ft`) and `pts_scored` (field goals plus `foulId` free throws) are bounded to 5.0 s within `chanceId`, excluding contested makes lacking spatial advantage. On perimeter attackers (`dist_hoop >= 22 ft`, `n = 746`), out-of-sample gravity stretches guarding distance (`r = +0.135, p = 2.18e-4`; player-clustered `p = 0.016`), while full-court correlation (`r = +0.165`) attenuates once controlled for rim proximity (`p = 0.54`).
- **Pure Ex-Ante CV & Empirical-Bayes ACOE (`src/model.py`):** Filtering to `involved_pred_error < 4.0 ft` (1,517 picks), we exclude post-hoc `picks.direct` and coverage tags (`bhrDefType`, `scrDefType`) from `xPnR`, reserving coverages for post-hoc stratification. `fit_xpnr_model()` compares nested `GroupKFold`-tuned `LogisticRegression` (median `C = 0.005`) against `LGBMClassifier` via 10-fold `GroupKFold` (`gameId`) with full-fold deterministic SHAP and ANOVA Empirical-Bayes shrinkage (`k* = MSW / tau^2`).

## Key Findings, Empirical-Bayes ACOE & Tactical Implications

Within 5.0 s, 41.3% of picks create advantage (24.1% drive, 14.4% closeout, 11.3% open shot). Stratified post-hoc, `over` (42.9%) beats `switch` (35.2%) by +7.7 pp (`under` 40.1%; z-test `p = 0.036`; chi-square `p = 0.101`; 5 s scoring 0.526 vs. 0.389 PPP, `under` 0.444, Mann-Whitney `p = 0.054`). This gap strengthens under game-bootstrap (`p = 0.0020` adv / `0.021` PPP), `chanceId` OLS (`p = 0.037` / `0.047`), and deduplicated last-pick-per-`chanceId` plays (`n = 1,097`, removing 18.9% overlapping windows: `over` 48.3% vs. `switch` 37.1%, `p = 0.0072`).

![Spatial PnR comparison](outputs/fig1_spatial_geometry_court.png)
*Figure 1: FIBA half-court screens (`x = -40.75 ft`, +1.0 s vectors). Left: Fitipaldo / Shermadini vs. Campazzo (`OVER`) and Tavares (`SOFT`, −7.9 ft drop); despite deep drop, 39.9 ft spacing and Doornekamp (gravity 84) stretching Lyles yield `xPnR` = 58.3%, immediate advantage (+0.88 s closeout, +1.28 s drive), and 0 pts in 5 s (basket at +8.48 s after another screen). Right: Taylor / Key vs. Barreiro / Webb `SWITCH` (−1.7 ft drop, 17.2 ft spacing, `xPnR` = 20.7%, 0 pts).*

Pure ex-ante `LogisticRegression` beats `LGBMClassifier` and baselines everywhere: ROC-AUC **0.555** vs. 0.541 (per-game mean 0.559, 9/10 > 0.50, `p = 0.0018`), Brier **0.2403** vs. 0.2454 LGBM, **0.2425** global constant, and **0.2430** OOF baseline (improving 8/10 games), Log-Loss **0.6734** vs. 0.6846, ECE **0.0068**, and Calibration Slope **0.824** (vs. 0.341). Leading SHAP drivers (Figure 2A) are off-ball spacing (0.100, +), handler–screener distance (0.066, −), shot clock (0.052, −), hull area (0.047, +), help cost (0.030, +), and help gravity (0.026, +).

![SHAP and ACB matrix](outputs/fig2_model_shap_and_acb_matrix.png)
*Figure 2: Left—top ten pure ex-ante SHAP drivers. Right—293-game handler PPP across coverages (`>= 15` filter for bars and pooled diamonds), split by gravity (`>= 70`), with EB ACOE leaders.*

Across 293 games, elite-gravity handlers (`>= 70`) punish `under` for **0.875 PPP** (+0.123 over `< 70` at 0.752 PPP), while switching holds `< 70` peers to **0.637 PPP** (vs. 0.721; `over` 0.714 vs. 0.694). For 10-game scouting (`>= 15` picks), ANOVA calibrates `k* = 51.9` for handlers (`p = 0.034`) and `k* = 60.3` for screeners (`p = 0.069`), led by **Kendrick Perry** (+8.8 pp EB / +26.4 raw, SE 5.5), **Hugo Benitez** (+6.3), **Melwin Pantzar** (+6.1), and **Gonzalo Corbalán** (+5.7); screeners **Bassala Bagayoko** (+7.1 / +27.5, SE 5.4), **Jordan Sakho** (+6.2), and **Tryggvi Hlinason** (+5.5). Since 77.5% of handlers and 83.3% of screeners play one game (split-half `r = +0.15 / +0.12`), ACOE targets full-season EULA scaling.

## Open-Source & Reproduction

`acb-spatial-pnr` (MIT) provides pure functions, a `kloppy` adapter (`extract_pnr_frame_from_kloppy`, meters/feet), and `mplbasketball` plotting, verified by 13 `pytest` tests and CI (`.github/workflows/ci.yml`). Run `pip install -e ".[dev]" && pytest -v && python run_pipeline.py` with data in `data/`. [LICENSE.md](LICENSE.md).
