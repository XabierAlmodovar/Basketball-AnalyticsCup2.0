# Geometry of Advantage: Ex-Ante Pick-and-Roll Spacing, Out-of-Sample Gravity, and Empirical-Bayes ACOE in Liga ACB 2025/26

**Authors:** Unai Maguregui and Xabier Almodovar  

## Executive Summary

Standard pick-and-roll (PnR) coverage tables (`over`, `under`, `switch`) report points scored while hiding the floor spacing that exists before the screen is set. Combining SkillCorner 25 FPS tracking from 10 Liga Endesa ACB 2025/26 games with 293-game season aggregates, we ask: **how do pre-screen geometry and shooter gravity shape PnR advantage across coverages?** We release `acb-spatial-pnr`, an open-source Python package containing a strictly pre-screen spatial model (`xPnR`), an out-of-sample `shooter_gravity_index`, and an illustrative Empirical-Bayes **Advantage Created Over Expected (`ACOE`)** framework.

## Methodology

Our pipeline connects both datasets on an exact FIBA court (91.86 × 49.21 ft, center origin, SkillCorner hoops verified at `x = ±40.75 ft` with 0.000 ft median error across 1,433 shots):

- **Cleaning & Leave-10-Out Gravity (`src/aggregates.py`):** Across 293-game aggregates, we resolve player aliases, drop `"total"` rows, sum raw counts, and verify rebuilt rates. Using `three_attempts`, `build_shooter_gravity()` scores 307 players (0–100) via Bayesian open 3P% (`m = 25`), game-shrunk log-volume (`three_attempts / (games_played + 5.0)`), and a smooth gate (`k = 15`), placing 45 zero-3PA bigs at 0.0 and top snipers up to 100.0 (Francisco Alonso, Matt Thomas, Álex Reyes). `subtract_tracking_games()` deducts the 10 tracking games (`r = 0.9986`) to prevent in-sample leakage.
- **Ex-Ante Geometry & 5 s Outcomes (`src/spatial_pnr.py`):** Across 1,520 picks (100% anchored on `possessions.leftHoop`), we compute strictly `t <= 0 s` features: approach speed, drop depth, `bhr_def_screen_margin` (clean `n = 1,517`: `over` −1.81 ft, `switch` −0.25 ft, `under` +1.20 ft), screen angle, pairwise distances, Hungarian guarding distance, off-ball spacing, leave-10-out gravity, and effective help cost. Process-based advantage (`open`/`light` shot, `drive`, or `closeout > 12 ft`) and `pts_scored` (field goals plus `foulId` free throws) are strictly bounded to 5.0 s inside `chanceId`, excluding contested makes without spatial advantage. On perimeter attackers (`dist_hoop >= 22 ft`, `n = 746`), out-of-sample gravity stretches guarding distance (`r = +0.135, p = 2.18e-4`; player-clustered `p = 0.016`), while full-court correlation (`r = +0.165`) attenuates after controlling for rim proximity (`p = 0.54`).
- **Pure Ex-Ante CV & Empirical-Bayes ACOE (`src/model.py`):** Filtering to `involved_pred_error < 4.0 ft` (1,517 picks), we exclude post-hoc `picks.direct` and coverage labels (`bhrDefType`, `scrDefType`) from `xPnR`, reserving coverages strictly for post-hoc stratification. `fit_xpnr_model()` evaluates nested `GroupKFold`-tuned `LogisticRegression` (median `C = 0.005`) against `LGBMClassifier` under 10-fold `GroupKFold` (`gameId`) with full-fold deterministic SHAP and ANOVA Empirical-Bayes shrinkage (`k* = MSW / tau^2`).

## Key Findings & Tactical Implications

- **Coverage Contrast (10 Tracking Games):** Within 5.0 s, 41.3% of picks create advantage (24.1% drive, 14.4% closeout, 11.3% open shot). Offenses generate advantage on **42.9%** of `over` picks (0.526 PPP) versus **35.2%** against `switch` (0.389 PPP; `under` 40.1%, 0.444 PPP)—a **+7.7 pp** gap (`z-test p = 0.036`; chi-square `p = 0.101`; Mann-Whitney `p = 0.054`). This gap strengthens under game-bootstrap (`p = 0.0020` adv / `0.021` PPP), `chanceId` OLS (`p = 0.037` / `0.047`), and last-pick-per-`chanceId` deduplication (`n = 1,097`, removing 18.9% overlapping windows: 48.3% vs. 37.1%, `p = 0.0072`).

![Spatial PnR comparison](outputs/fig1_spatial_geometry_court.png)
*Figure 1: FIBA half-court screens (`x = -40.75 ft`, +1.0 s vectors). Left: Fitipaldo / Shermadini vs. Campazzo (`OVER`) and Tavares (`SOFT`, −7.9 ft drop); 39.9 ft spacing and Doornekamp (gravity 84) stretching Lyles drive `xPnR` = 58.3%, immediate advantage (+0.88 s closeout, +1.28 s drive), and 0 pts in 5 s (basket at +8.48 s after a second screen). Right: Taylor / Key vs. Barreiro / Webb `SWITCH` (−1.7 ft drop, 17.2 ft spacing, `xPnR` = 20.7%, 0 pts).*

- **Pure Ex-Ante Model & SHAP:** `LogisticRegression` beats `LGBMClassifier` and constant baselines on every metric: ROC-AUC **0.555** vs. 0.541 (per-game mean 0.559, 9/10 > 0.50, `p = 0.0018`), Brier **0.2403** vs. 0.2454 LGBM, **0.2425** global constant, and **0.2430** OOF baseline (improving 8/10 games), Log-Loss **0.6734** vs. 0.6846, ECE **0.0068**, and Calibration Slope **0.824** (vs. 0.341). Top SHAP drivers (Figure 2A) are off-ball spacing (0.100, +), handler–screener distance (0.066, −), shot clock (0.052, −), hull area (0.047, +), help cost (0.030, +), and help gravity (0.026, +).

![SHAP and ACB matrix](outputs/fig2_model_shap_and_acb_matrix.png)
*Figure 2: Left—top ten pure ex-ante SHAP drivers. Right—293-game handler PPP across coverages (`>= 15` filter for bars and pooled diamonds), split by gravity (`>= 70`), with EB ACOE leaders.*

- **293-Game Scouting Matrix:** Elite-gravity handlers (`>= 70`) punish `under` for **0.875 PPP** (+0.123 over `< 70` at 0.752 PPP), while switching holds `< 70` peers to **0.637 PPP** (vs. 0.721; `over` 0.714 vs. 0.694).
- **Empirical-Bayes ACOE (`>= 15` picks):** ANOVA calibrates `k* = 51.9` for handlers (`p = 0.034`) and `k* = 60.3` for screeners (`p = 0.069`), led by **Kendrick Perry** (+8.8 pp EB / +26.4 raw, SE 5.5), **Hugo Benitez** (+6.3), **Melwin Pantzar** (+6.1), and **Gonzalo Corbalán** (+5.7); screeners **Bassala Bagayoko** (+7.1 / +27.5, SE 5.4), **Jordan Sakho** (+6.2), and **Tryggvi Hlinason** (+5.5). Because 77.5% of handlers and 83.3% of screeners appear in one tracking game (split-half `r = +0.15 / +0.12`), ACOE is built to scale to full-season EULA data.

## Open-Source & Reproduction

`acb-spatial-pnr` (MIT) ships pure functions, a `kloppy` adapter (`extract_pnr_frame_from_kloppy`, meters/feet), and `mplbasketball` FIBA plotting, verified by 13 `pytest` tests and GitHub Actions CI (`.github/workflows/ci.yml`). Run `pip install -e ".[dev]" && pytest -v && python run_pipeline.py` with SkillCorner files in `data/`. [LICENSE.md](LICENSE.md).
