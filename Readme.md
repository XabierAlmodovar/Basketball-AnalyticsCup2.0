# Geometry of Advantage: Ex-Ante Pick-and-Roll Spacing, Out-of-Sample Gravity, and Empirical-Bayes ACOE in Liga ACB 2025/26

**Authors:** Unai Maguregui and Xabier Almodovar

## Executive Summary

Standard pick-and-roll (PnR) coverage tables (`over`, `under`, `switch`) report points scored while hiding the floor spacing that exists before the screen is set. Combining SkillCorner 25 FPS tracking from 10 Liga Endesa ACB 2025/26 games with 293-game season aggregates, we ask: **how do pre-screen geometry and shooter gravity shape PnR advantage across coverages?** We release `acb-spatial-pnr`, an open-source Python package containing a strictly pre-screen spatial model (`xPnR`), an out-of-sample `shooter_gravity_index`, and an illustrative Empirical-Bayes **Advantage Created Over Expected (`ACOE`)** framework.

## Methodology

Our pipeline links both datasets on an exact FIBA court (`91.86 × 49.21 ft`, center origin, SkillCorner hoops verified at `x = ±40.75 ft` with `0.000 ft` median error across 1,433 shots):

- **Out-of-Sample Shooter Gravity (`src/aggregates.py`):** Across 293-game aggregates, we resolve player aliases, drop `"total"` rows, rebuild rates from raw counts, and score 307 players (`0–100`) using Bayesian open 3P% (`m = 25`), game-shrunk log-volume (`three_attempts / (games_played + 5.0)`), and a smooth volume gate (`k = 15`). This places 45 zero-3PA interiors at `0.0` and top snipers up to `100.0` (Francisco Alonso, Matt Thomas, Álex Reyes). To prevent in-sample leakage, `subtract_tracking_games()` removes the 10 tracking games before merging (`r = 0.9986`).
- **Pre-Screen Geometry & 5 s Outcomes (`src/spatial_pnr.py`):** Across 1,520 picks (anchored on `possessions.leftHoop`), we extract features strictly at or before the screen (`t <= 0 s`): approach speed, drop depth, `bhr_def_screen_margin` (`n = 1,517` clean picks: `over` −1.81 ft, `switch` −0.25 ft, `under` +1.20 ft), screen angle, pairwise distances, Hungarian off-ball guarding distance, off-ball spacing, leave-10-out gravity, and effective help cost. Outcomes—process-based advantage (`open`/`light` shot, `drive`, or `closeout > 12 ft`) and `pts_scored` (field goals plus `foulId` free throws)—are strictly bounded to 5.0 s within `chanceId`, excluding tough contested makes without spatial advantage. On perimeter attackers (`dist_hoop >= 22 ft`, `n = 746`), out-of-sample gravity stretches help-defender guarding distance (`r = +0.135, p = 2.18e-4`; player-clustered `p = 0.016`), whereas full-court correlation (`r = +0.165`) attenuates once controlling for rim proximity (`p = 0.54`).
- **Pure Pre-Screen Validation & Empirical-Bayes ACOE (`src/model.py`):** Keeping 1,517 clean picks (`involved_pred_error < 4.0 ft`), we exclude post-hoc `picks.direct` and coverage labels (`bhrDefType`, `scrDefType`) from `xPnR`, using coverages only for post-hoc stratification. Under 10-fold `GroupKFold` by `gameId`, `fit_xpnr_model()` compares nested-CV `LogisticRegression` (median `C = 0.005`) against `LGBMClassifier` with full-fold deterministic SHAP and ANOVA Empirical-Bayes shrinkage (`k* = MSW / tau^2`).

## Key Findings & Limitations

- **Coverage Contrast (10 Tracking Games):** Within 5.0 s, 41.3% of picks generate advantage (24.1% drive, 14.4% closeout, 11.3% open shot). Offenses create advantage on **42.9%** of `over` screens (0.526 PPP) versus **35.2%** against `switch` (0.389 PPP; `under` 40.1%, 0.444 PPP)—a +7.7 pp gap that persists when deduplicating to the last pick per `chanceId` (`n = 1,097`: 48.3% vs. 37.1%). The direction is consistent, but statistical evidence across 10 games remains modest (omnibus chi-square `p = 0.101`; uncorrected pairwise `p = 0.036`; Mann-Whitney PPP `p = 0.054`).

![Spatial PnR comparison](outputs/fig1_spatial_geometry_court.png)
*Figure 1: FIBA half-court screens (`x = -40.75 ft`, +1.0 s vectors). Left: Fitipaldo / Shermadini vs. Campazzo (`OVER`) and Tavares (`SOFT`, −7.9 ft drop); 39.9 ft spacing and Doornekamp (gravity 84) stretching Lyles yield `xPnR` = 58.3%, immediate advantage (+0.88 s closeout, +1.28 s drive), and 0 pts within 5 s (basket at +8.48 s after a second screen). Right: Taylor / Key vs. Barreiro / Webb `SWITCH` (−1.7 ft drop, 17.2 ft spacing, `xPnR` = 20.7%, 0 pts).*

- **Pre-Screen Model & Directional Signals:** Pre-screen basketball is inherently noisy, so predictive lift is modest (~1% Brier gain over a constant baseline), yet pure ex-ante `LogisticRegression` outperforms `LGBMClassifier` and constant baselines on every metric: ROC-AUC **0.555** vs. 0.541 (per-game mean 0.559, 9/10 > 0.50), Brier **0.2403** vs. 0.2454 LGBM, **0.2425** global constant, and **0.2430** OOF baseline (improving 8/10 games), Log-Loss **0.6734** vs. 0.6846, ECE **0.0068**, and Calibration Slope **0.824** (vs. 0.341). Within this noisy setting, the clearest directional SHAP signals (Figure 2A) align with coaching intuition: wider off-ball spacing (0.100, +), tighter handler–screener distance (0.066, −), shot clock (0.052, −), hull area (0.047, +), help cost (0.030, +), and help gravity (0.026, +).

![SHAP and ACB matrix](outputs/fig2_model_shap_and_acb_matrix.png)
*Figure 2: Left—top ten pure pre-screen SHAP signals. Right—293-game handler PPP by coverage (`>= 15` picks filter), split by gravity (`>= 70`), alongside illustrative EB ACOE leaders.*

- **293-Game Context & Illustrative ACOE:** Across 293 games, elite-gravity handlers (`>= 70`, `n = 18` facing `under`) average **0.875 PPP** against `under` versus **0.752 PPP** for `< 70` peers (`n = 54`, +0.123 PPP), while switching holds `< 70` handlers to **0.637 PPP** (`n = 57`) vs. **0.721 PPP** (`n = 30`, with wider uncertainty; `over` 0.714 vs. 0.694). For 10-game scouting (`>= 15` picks), ANOVA shrinkage sets `k* = 51.9` for handlers (`p = 0.034`) and `k* = 60.3` for screeners (`p = 0.069`), with illustrative leaders **Kendrick Perry** (+8.8 pp EB / +26.4 raw, SE 5.5), **Hugo Benitez** (+6.3), **Melwin Pantzar** (+6.1), **Gonzalo Corbalán** (+5.7), and screeners **Bassala Bagayoko** (+7.1 / +27.5, SE 5.4), **Jordan Sakho** (+6.2), and **Tryggvi Hlinason** (+5.5). Because 77.5% of handlers and 83.3% of screeners appear in only one tracking game (split-half `r = +0.15 / +0.12`), ACOE rankings are illustrative and designed to stabilize on full-season EULA data.

## Open-Source & Reproduction

`acb-spatial-pnr` (MIT, [LICENSE.md](LICENSE.md)) requires **Python 3.10–3.12** (`numpy<2` compatibility) and ships pure Python functions, a metric/imperial `kloppy` adapter (`extract_pnr_frame_from_kloppy`), and `mplbasketball` plotting, verified by 13 `pytest` tests in GitHub Actions CI (`.github/workflows/ci.yml`).

```bash
git lfs install
git clone [https://github.com/SkillCorner/opendata-basketball.git](https://github.com/SkillCorner/opendata-basketball.git)
# Copy opendata-basketball/data/ into the root of this repository, then run:
pip install -e ".[dev]"
pytest -v
python run_pipeline.py
