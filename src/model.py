"""Strictly ex-ante PnR advantage modeling, GroupKFold validation, SHAP, and ACOE rankings (ACB 2025/26).

Inputs : data/processed/picks_spatial_features.parquet
         data/processed/acb_clean_aggregates.parquet
         data/player_id_aliases.csv
Outputs: data/processed/model_predictions.parquet
         data/processed/shap_summary.parquet
         data/processed/acoe_rankings.parquet

Usage: python -m src.model
"""
from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.proportion import proportions_ztest

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "picks_spatial_features.parquet"
AGG_CLEAN_PATH = ROOT / "data" / "processed" / "acb_clean_aggregates.parquet"
ALIAS_PATH = ROOT / "data" / "player_id_aliases.csv"
PRED_PATH = ROOT / "data" / "processed" / "model_predictions.parquet"
SHAP_PATH = ROOT / "data" / "processed" / "shap_summary.parquet"
ACOE_PATH = ROOT / "data" / "processed" / "acoe_rankings.parquet"

MAX_INVOLVED_ERR = 4.0
TARGET = "is_advantage_created"
MAIN_COVERAGES = ["over", "under", "switch"]
MIN_ACOE_PICKS = 15
DEFAULT_EB_FALLBACK_K = 60.0
LR_C_GRID = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)

# Strictly ex-ante features (measured at or before t = 0 s; zero post-pick coverage or outcome leakage)
NUM_FEATURES = [
    "dist_to_basket",
    "bhr_def_dist",
    "scr_def_dist",
    "handler_screener_dist",
    "screen_angle_deg",
    "scr_def_drop_depth",
    "bhr_def_screen_margin",
    "min_help_dist",
    "offball_guarding_dist",
    "offball_spacing_hull_area",
    "offball_spacing_mean_dist",
    "handler_approach_speed",
    "offball_gravity_mean",
    "help_defender_gravity",
    "effective_help_cost",
    "shotClock",
]
# Post-hoc SkillCorner coverage tags (`bhrDefType`, `scrDefType`) are intentionally EXCLUDED from xPnR
CAT_FEATURES: list[str] = []


def load_filtered(in_path: Path = IN_PATH, max_err: float = MAX_INVOLVED_ERR) -> pd.DataFrame:
    df = pd.read_parquet(in_path)
    n_raw = len(df)
    mask = (df["has_tracking"] == True) & (df["involved_pred_error"] < max_err)
    out = df[mask].copy().reset_index(drop=True)
    print(
        f"Loaded {n_raw} picks -> filtered to {len(out)} "
        f"(has_tracking=True & involved_pred_error<{max_err} ft, dropped {n_raw - len(out)})."
    )
    return out


def run_coverage_tests(df: pd.DataFrame) -> dict:
    sub = df[df["bhrDefType"].isin(MAIN_COVERAGES)].copy()
    print("\n== Coverage Hypothesis Tests (over / under / switch, 5.0 s causal window) ==")
    summary = (
        sub.groupby("bhrDefType")
        .agg(
            n=("pickId", "size"),
            adv_rate=(TARGET, "mean"),
            pts_mean=("pts_scored", "mean"),
            pts_std=("pts_scored", "std"),
        )
        .reindex(MAIN_COVERAGES)
    )
    print(summary.round(4).to_string())

    ct = pd.crosstab(sub["bhrDefType"], sub[TARGET]).reindex(MAIN_COVERAGES)
    chi2, p_chi2, dof, _ = stats.chi2_contingency(ct)
    print(f"\n[is_advantage_created] Omnibus Chi-square (df={dof}): chi2={chi2:.4f}, p={p_chi2:.5f}")
    pair_adv = {}
    for a, b in combinations(MAIN_COVERAGES, 2):
        ga = sub.loc[sub["bhrDefType"] == a, TARGET].astype(int)
        gb = sub.loc[sub["bhrDefType"] == b, TARGET].astype(int)
        z_stat, p_val = proportions_ztest([ga.sum(), gb.sum()], [len(ga), len(gb)])
        pair_adv[f"{a}_vs_{b}"] = (float(z_stat), float(p_val))
        print(f"  Proportions {a:6s} vs {b:6s}: diff={ga.mean() - gb.mean():+.4f}, z={z_stat:+.3f}, p={p_val:.5f}")

    groups_pts = [sub.loc[sub["bhrDefType"] == c, "pts_scored"].to_numpy() for c in MAIN_COVERAGES]
    kw_stat, p_kw = stats.kruskal(*groups_pts)
    print(f"\n[pts_scored] Omnibus Kruskal-Wallis: H={kw_stat:.4f}, p={p_kw:.5f}")
    pair_pts = {}
    for a, b in combinations(MAIN_COVERAGES, 2):
        ga = sub.loc[sub["bhrDefType"] == a, "pts_scored"].to_numpy()
        gb = sub.loc[sub["bhrDefType"] == b, "pts_scored"].to_numpy()
        u_stat, p_val = stats.mannwhitneyu(ga, gb, alternative="two-sided")
        pair_pts[f"{a}_vs_{b}"] = (float(u_stat), float(p_val))
        print(f"  Mann-Whitney {a:6s} vs {b:6s}: diff={ga.mean() - gb.mean():+.4f}, U={u_stat:.1f}, p={p_val:.5f}")

    return {"p_chi2": float(p_chi2), "pair_adv": pair_adv, "p_kw": float(p_kw), "pair_pts": pair_pts}


def make_preprocessor(
    num_features: list[str],
    cat_features: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    transformers = []
    if num_features:
        num_steps = [("imp", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("sc", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num_features))
    if cat_features:
        cat_steps = [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), cat_features))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_shap_2d(sv) -> np.ndarray:
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=float)
    arr = np.asarray(sv, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def calibration_metrics(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute ECE (10 equal-width bins), logistic calibration intercept, and calibration slope."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1]) if i < n_bins - 1 else (p >= bins[i]) & (p <= bins[i + 1])
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    logit_p = np.log(p / (1.0 - p))
    if np.std(logit_p) > 1e-8:
        try:
            cal = sm.GLM(y, sm.add_constant(logit_p), family=sm.families.Binomial()).fit()
            cal_int, cal_slope = float(cal.params[0]), float(cal.params[1])
        except Exception:
            cal_int, cal_slope = np.nan, np.nan
    else:
        cal_int, cal_slope = np.nan, np.nan
    return {"ece": float(ece), "cal_intercept": cal_int, "cal_slope": cal_slope}


def _select_lr_c_grouped(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    num_f: list[str],
    cat_f: list[str],
    c_grid: tuple[float, ...] = LR_C_GRID,
) -> float:
    """Select L2 regularization `C` strictly inside the training fold via inner GroupKFold minimizing log-loss."""
    n_groups = int(pd.Series(g_tr).nunique())
    if n_groups < 2:
        return 0.05
    inner_k = min(5, n_groups)
    igkf = GroupKFold(n_splits=inner_k)
    best_c, best_ll = float(c_grid[0]), np.inf
    for c_val in c_grid:
        inner_oof = np.zeros(len(y_tr), dtype=float)
        for itr, iva in igkf.split(X_tr, y_tr, g_tr):
            pre_in = make_preprocessor(num_f, cat_f, scale_numeric=True)
            X_itr = pre_in.fit_transform(X_tr.iloc[itr])
            X_iva = pre_in.transform(X_tr.iloc[iva])
            clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=42)
            clf.fit(X_itr, y_tr[itr])
            inner_oof[iva] = clf.predict_proba(X_iva)[:, 1]
        ll = float(log_loss(y_tr, np.clip(inner_oof, 1e-12, 1.0 - 1e-12)))
        if ll < best_ll:
            best_ll, best_c = ll, float(c_val)
    return best_c


def fit_xpnr_model(
    df: pd.DataFrame,
    num_features: list[str] | None = None,
    cat_features: list[str] | None = None,
    target_col: str = TARGET,
    group_col: str = "gameId",
    n_splits: int = 10,
    c_grid: tuple[float, ...] = LR_C_GRID,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Path-agnostic pure function comparing nested-CV LogisticRegression vs LGBMClassifier via GroupKFold.

    By default uses strictly ex-ante numeric features (t <= 0 s) with zero post-hoc coverage labels.
    Returns (predictions_df, shap_summary_df, metrics_dict).
    """
    num_f = list(NUM_FEATURES if num_features is None else num_features)
    cat_f = list(CAT_FEATURES if cat_features is None else cat_features)
    X = df[num_f + cat_f].copy()
    y = df[target_col].astype(int).to_numpy()
    groups = df[group_col].to_numpy()

    k = min(n_splits, int(df[group_col].nunique()))
    gkf = GroupKFold(n_splits=k)

    oof_lr = np.zeros(len(df), dtype=float)
    oof_lgb = np.zeros(len(df), dtype=float)
    oof_base = np.zeros(len(df), dtype=float)
    selected_cs: list[float] = []

    pre_schema = make_preprocessor(num_f, cat_f, scale_numeric=True)
    pre_schema.fit(X)
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in pre_schema.get_feature_names_out()]

    shap_lr_oof = pd.DataFrame(0.0, index=df.index, columns=clean_names)
    shap_lgb_oof = pd.DataFrame(0.0, index=df.index, columns=clean_names)
    X_trans_lr_oof = pd.DataFrame(np.nan, index=df.index, columns=clean_names)
    X_trans_lgb_oof = pd.DataFrame(np.nan, index=df.index, columns=clean_names)

    for tr_idx, va_idx in gkf.split(X, y, groups):
        X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        X_va = X.iloc[va_idx]
        oof_base[va_idx] = float(np.mean(y_tr))

        # Model 1: Nested GroupKFold-tuned Regularized Logistic Regression
        best_c = _select_lr_c_grouped(X_tr, y_tr, g_tr, num_f, cat_f, c_grid=c_grid)
        selected_cs.append(best_c)

        pre_lr = make_preprocessor(num_f, cat_f, scale_numeric=True)
        X_tr_lr = pre_lr.fit_transform(X_tr)
        X_va_lr = pre_lr.transform(X_va)
        fn_lr = [n.replace("num__", "").replace("cat__", "") for n in pre_lr.get_feature_names_out()]

        lr = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
        lr.fit(X_tr_lr, y_tr)
        oof_lr[va_idx] = lr.predict_proba(X_va_lr)[:, 1]

        # Deterministic exact LinearExplainer using the FULL training fold as background (no 100-row subsample)
        masker = shap.maskers.Independent(X_tr_lr, max_samples=len(X_tr_lr))
        exp_lr = shap.LinearExplainer(lr, masker)
        sv_lr = _extract_shap_2d(exp_lr.shap_values(X_va_lr))
        for j, col in enumerate(fn_lr):
            if col in shap_lr_oof.columns:
                shap_lr_oof.iloc[va_idx, shap_lr_oof.columns.get_loc(col)] = sv_lr[:, j]
                X_trans_lr_oof.iloc[va_idx, X_trans_lr_oof.columns.get_loc(col)] = X_va_lr[:, j]

        # Model 2: Regularized LightGBM
        pre_lgb = make_preprocessor(num_f, cat_f, scale_numeric=False)
        X_tr_lgb = pre_lgb.fit_transform(X_tr)
        X_va_lgb = pre_lgb.transform(X_va)
        fn_lgb = [n.replace("num__", "").replace("cat__", "") for n in pre_lgb.get_feature_names_out()]

        lgb = LGBMClassifier(
            max_depth=3,
            num_leaves=7,
            min_child_samples=30,
            learning_rate=0.03,
            n_estimators=150,
            random_state=42,
            verbose=-1,
        )
        lgb.fit(X_tr_lgb, y_tr)
        oof_lgb[va_idx] = lgb.predict_proba(X_va_lgb)[:, 1]

        exp_lgb = shap.TreeExplainer(lgb)
        sv_lgb = _extract_shap_2d(exp_lgb.shap_values(X_va_lgb))
        for j, col in enumerate(fn_lgb):
            if col in shap_lgb_oof.columns:
                shap_lgb_oof.iloc[va_idx, shap_lgb_oof.columns.get_loc(col)] = sv_lgb[:, j]
                X_trans_lgb_oof.iloc[va_idx, X_trans_lgb_oof.columns.get_loc(col)] = X_va_lgb[:, j]

    global_const = np.full(len(y), float(np.mean(y)), dtype=float)
    metrics = {}
    for name, probs in [
        ("GlobalConstantBaseline", global_const),
        ("OOFConstantBaseline", oof_base),
        ("LogisticRegression", oof_lr),
        ("LGBMClassifier", oof_lgb),
    ]:
        cal = calibration_metrics(y, probs)
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y, probs)),
            "brier": float(brier_score_loss(y, probs)),
            "log_loss": float(log_loss(y, np.clip(probs, 1e-12, 1.0 - 1e-12))),
            **cal,
        }

    candidates = ["LogisticRegression", "LGBMClassifier"]
    best_name = max(candidates, key=lambda m: (metrics[m]["roc_auc"], -metrics[m]["brier"]))
    if best_name == "LGBMClassifier":
        best_probs, best_shap, best_X = oof_lgb, shap_lgb_oof, X_trans_lgb_oof
    else:
        best_probs, best_shap, best_X = oof_lr, shap_lr_oof, X_trans_lr_oof

    shap_rows = []
    for col in best_shap.columns:
        sv_col = best_shap[col].to_numpy(dtype=float)
        xv_col = best_X[col].to_numpy(dtype=float)
        valid = ~np.isnan(xv_col)
        mean_abs = float(np.mean(np.abs(sv_col)))
        if valid.sum() > 2 and np.std(xv_col[valid]) > 0 and np.std(sv_col[valid]) > 0:
            corr = float(np.corrcoef(xv_col[valid], sv_col[valid])[0, 1])
        else:
            corr = 0.0
        shap_rows.append(
            {
                "feature": col,
                "mean_abs_shap": mean_abs,
                "mean_shap": float(np.mean(sv_col)),
                "shap_feature_corr": corr,
                "direction": "+" if corr >= 0 else "-",
                "model": best_name,
            }
        )
    shap_df = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    pred_df = df.copy()
    pred_df["prob_oof_base"] = oof_base
    pred_df["prob_logreg"] = oof_lr
    pred_df["prob_lgbm"] = oof_lgb
    pred_df["xPnR_advantage_prob"] = best_probs
    pred_df["residual"] = pred_df[target_col].astype(float) - pred_df["xPnR_advantage_prob"]
    pred_df["best_model"] = best_name
    metrics["_meta"] = {
        "selected_lr_C_per_fold": selected_cs,
        "median_lr_C": float(np.median(selected_cs)),
    }
    return pred_df, shap_df, metrics


def evaluate_per_game_oof(pred_df: pd.DataFrame, target_col: str = TARGET, group_col: str = "gameId") -> dict:
    """Evaluate per-game OOF discrimination (AUC vs 0.50) and Brier gain vs OOF Constant Baseline."""
    rows = []
    for gid, gdf in pred_df.groupby(group_col):
        gy = gdf[target_col].astype(int).to_numpy()
        gp = gdf["xPnR_advantage_prob"].to_numpy()
        gb = gdf["prob_oof_base"].to_numpy()
        rows.append(
            {
                "gameId": gid,
                "n": len(gdf),
                "auc": float(roc_auc_score(gy, gp)),
                "brier_model": float(brier_score_loss(gy, gp)),
                "brier_base": float(brier_score_loss(gy, gb)),
                "brier_diff": float(brier_score_loss(gy, gp) - brier_score_loss(gy, gb)),
            }
        )
    gdf_res = pd.DataFrame(rows)
    t_auc, p_auc = stats.ttest_1samp(gdf_res["auc"], 0.5)
    t_br, p_br = stats.ttest_1samp(gdf_res["brier_diff"], 0.0)
    return {
        "per_game_df": gdf_res,
        "mean_game_auc": float(gdf_res["auc"].mean()),
        "sd_game_auc": float(gdf_res["auc"].std(ddof=1)),
        "games_auc_gt_05": int((gdf_res["auc"] > 0.5).sum()),
        "t_auc": float(t_auc),
        "p_auc": float(p_auc),
        "mean_brier_diff": float(gdf_res["brier_diff"].mean()),
        "games_brier_improved": int((gdf_res["brier_diff"] < 0).sum()),
        "t_brier": float(t_br),
        "p_brier": float(p_br),
    }


def estimate_empirical_bayes_k(
    residuals: pd.Series | np.ndarray,
    player_ids: pd.Series | np.ndarray,
    fallback_k: float = DEFAULT_EB_FALLBACK_K,
) -> dict[str, float]:
    """Estimate optimal Empirical Bayes shrinkage `k* = MSW / tau^2` via one-way random-effects ANOVA."""
    tmp = pd.DataFrame({"pid": np.asarray(player_ids), "res": np.asarray(residuals, dtype=float)}).dropna()
    g = tmp.groupby("pid")["res"].agg(["count", "mean", "var"])
    g = g[g["count"] >= 2]
    K = len(g)
    N = int(g["count"].sum())
    if K < 2 or N <= K:
        return {"k_star": float(fallback_k), "msw": np.nan, "msb": np.nan, "tau2": np.nan, "f_stat": np.nan, "p_val": np.nan}

    grand_mean = float(tmp[tmp["pid"].isin(g.index)]["res"].mean())
    ssb = float((g["count"] * (g["mean"] - grand_mean) ** 2).sum())
    ssw = float(((g["count"] - 1) * g["var"]).sum())
    msb = ssb / (K - 1)
    msw = ssw / (N - K)
    n0 = float((N - (g["count"] ** 2).sum() / N) / (K - 1))
    tau2 = (msb - msw) / n0 if n0 > 0 else 0.0
    f_stat = msb / msw if msw > 0 else np.nan
    p_val = float(1.0 - stats.f.cdf(f_stat, K - 1, N - K)) if np.isfinite(f_stat) else np.nan
    k_star = float(msw / tau2) if tau2 > 0 else float(fallback_k)
    return {
        "k_star": k_star,
        "msw": float(msw),
        "msb": float(msb),
        "tau2": float(tau2),
        "f_stat": float(f_stat),
        "p_val": p_val,
        "n_players_anova": K,
        "n_picks_anova": N,
    }


def build_acoe_rankings(
    pred_df: pd.DataFrame,
    alias_path: Path = ALIAS_PATH,
    agg_clean_path: Path = AGG_CLEAN_PATH,
    min_picks: int = MIN_ACOE_PICKS,
    shrink_k: float | None = None,
) -> pd.DataFrame:
    """Compute Advantage Created Over Expected (ACOE = actual - xPnR_advantage_prob) by handler & screener.

    When `shrink_k is None` (default), calibrates `k* = MSW / tau^2` per role via Empirical Bayes
    random-effects ANOVA so small single-game samples are shrunk proportionally to true signal-to-noise.
    """
    amap = {}
    if alias_path.exists():
        al = pd.read_csv(alias_path)
        amap = dict(zip(al["player_id"].astype(int), al["canonical_player_id"].astype(int)))
    nmap, tmap, gmap = {}, {}, {}
    if agg_clean_path.exists():
        agg = pd.read_parquet(agg_clean_path)
        for r in agg.drop_duplicates("player_id").itertuples(index=False):
            pid = int(r.player_id)
            nmap[pid] = r.player_name
            tmap[pid] = r.team_name
            gmap[pid] = float(r.shooter_gravity_index) if pd.notna(r.shooter_gravity_index) else 0.0

    has_game = "gameId" in pred_df.columns
    frames = []
    for role, col in (("handler", "handlerId"), ("screener", "screenerId")):
        d = pred_df.copy()
        d["canonical_player_id"] = d[col].astype(int).map(lambda x: amap.get(x, x))
        eb_info = (
            estimate_empirical_bayes_k(d["residual"], d["canonical_player_id"])
            if shrink_k is None
            else {"k_star": float(shrink_k), "msw": float(d["residual"].var(ddof=1)), "tau2": np.nan, "f_stat": np.nan, "p_val": np.nan}
        )
        k_use = float(eb_info["k_star"])

        agg_spec = dict(
            picks=("pickId", "size"),
            actual_adv_rate=(TARGET, "mean"),
            expected_adv_rate=("xPnR_advantage_prob", "mean"),
            acoe_per_pick=("residual", "mean"),
            acoe_total=("residual", "sum"),
            res_std=("residual", "std"),
            pts_per_pick=("pts_scored", "mean"),
        )
        if has_game:
            agg_spec["games_in_sample"] = ("gameId", "nunique")
        g = d.groupby("canonical_player_id", as_index=False).agg(**agg_spec)
        if not has_game:
            g["games_in_sample"] = np.nan

        g = g[g["picks"] >= min_picks].copy()
        g["eb_shrink_k"] = round(k_use, 2)
        g["acoe_shrunk_pp"] = g["acoe_per_pick"] * (g["picks"] / (g["picks"] + k_use))
        # Empirical Bayes posterior standard error: sqrt(MSW / (n + k*))
        msw_use = eb_info["msw"] if np.isfinite(eb_info.get("msw", np.nan)) else float(d["residual"].var(ddof=1))
        g["acoe_post_se"] = np.sqrt(msw_use / (g["picks"] + k_use))
        g["role"] = role
        g["player_name"] = g["canonical_player_id"].map(lambda x: nmap.get(x, str(x)))
        g["team_name"] = g["canonical_player_id"].map(lambda x: tmap.get(x, ""))
        g["shooter_gravity_index"] = g["canonical_player_id"].map(lambda x: gmap.get(x, 0.0))
        frames.append(g)

    cols = [
        "role", "canonical_player_id", "player_name", "team_name", "games_in_sample", "picks",
        "actual_adv_rate", "expected_adv_rate", "acoe_per_pick", "acoe_shrunk_pp",
        "acoe_post_se", "eb_shrink_k", "acoe_total", "pts_per_pick", "shooter_gravity_index",
    ]
    out = pd.concat(frames, ignore_index=True)[cols]
    return out.sort_values(["role", "acoe_shrunk_pp"], ascending=[True, False]).reset_index(drop=True)


def run_acoe_diagnostics(
    pred_df: pd.DataFrame,
    alias_path: Path = ALIAS_PATH,
    min_picks: int = MIN_ACOE_PICKS,
) -> dict:
    """Compute EB ANOVA parameters, single-game share, and split-half reliability for ACOE transparency."""
    amap = {}
    if alias_path.exists():
        al = pd.read_csv(alias_path)
        amap = dict(zip(al["player_id"].astype(int), al["canonical_player_id"].astype(int)))

    out = {}
    for role, col in (("handler", "handlerId"), ("screener", "screenerId")):
        d = pred_df.sort_values(["gameId", "period", "frame"]).copy()
        d["cid"] = d[col].astype(int).map(lambda x: amap.get(x, x))
        eb = estimate_empirical_bayes_k(d["residual"], d["cid"])
        cnt = d.groupby("cid").size()
        qual = cnt[cnt >= min_picks].index
        g_cnt = d.groupby("cid")["gameId"].nunique().loc[qual]
        one_game_share = float((g_cnt == 1).mean()) if len(g_cnt) else np.nan

        d["p_seq"] = d.groupby("cid").cumcount()
        odd_m = d[d["p_seq"] % 2 == 0].groupby("cid")["residual"].mean().reindex(qual)
        evn_m = d[d["p_seq"] % 2 == 1].groupby("cid")["residual"].mean().reindex(qual)
        r_oe, p_oe = stats.pearsonr(odd_m, evn_m) if len(qual) >= 3 else (np.nan, np.nan)

        d["half"] = d["p_seq"] >= (d.groupby("cid")["p_seq"].transform("max") / 2.0)
        h1_m = d[~d["half"]].groupby("cid")["residual"].mean().reindex(qual)
        h2_m = d[d["half"]].groupby("cid")["residual"].mean().reindex(qual)
        r_h12, p_h12 = stats.pearsonr(h1_m, h2_m) if len(qual) >= 3 else (np.nan, np.nan)

        out[role] = {
            **eb,
            "n_qualified": int(len(qual)),
            "one_game_count": int((g_cnt == 1).sum()),
            "one_game_share": one_game_share,
            "split_half_odd_even_r": float(r_oe),
            "split_half_odd_even_p": float(p_oe),
            "split_half_first_second_r": float(r_h12),
            "split_half_first_second_p": float(p_h12),
        }
    return out


def run_sensitivity_checks(df: pd.DataFrame, n_boot: int = 2000) -> dict:
    """Clustered inference (gameId / chanceId) and deduplicated last-pick-per-chanceId sensitivity check."""
    # 1. Multi-pick chance overlap stats
    df_s = df.sort_values(["chanceId", "frame"]).copy()
    dt_prev = df_s.groupby("chanceId")["frame"].diff() / 25.0
    n_overlap_5s = int((dt_prev <= 5.0).sum())
    pct_overlap_5s = float(n_overlap_5s / len(df))

    # 2. Cluster-robust OLS + game-cluster bootstrap for Over vs Switch
    sub_os = df[df["bhrDefType"].isin(["over", "switch"])].copy()
    sub_os["is_over"] = (sub_os["bhrDefType"] == "over").astype(int)
    sub_os["y_int"] = sub_os[TARGET].astype(int)
    ols_g_adv = smf.ols("y_int ~ is_over", data=sub_os).fit(cov_type="cluster", cov_kwds={"groups": sub_os["gameId"]})
    ols_g_pts = smf.ols("pts_scored ~ is_over", data=sub_os).fit(cov_type="cluster", cov_kwds={"groups": sub_os["gameId"]})
    ols_c_adv = smf.ols("y_int ~ is_over", data=sub_os).fit(cov_type="cluster", cov_kwds={"groups": sub_os["chanceId"]})
    ols_c_pts = smf.ols("pts_scored ~ is_over", data=sub_os).fit(cov_type="cluster", cov_kwds={"groups": sub_os["chanceId"]})

    rng = np.random.default_rng(42)
    games = df["gameId"].unique()
    g_idx = {g: np.where(df["gameId"].to_numpy() == g)[0] for g in games}
    bhr_arr = df["bhrDefType"].to_numpy()
    y_arr = df[TARGET].astype(int).to_numpy()
    pts_arr = df["pts_scored"].to_numpy()
    b_adv, b_pts = [], []
    for _ in range(n_boot):
        idx_b = np.concatenate([g_idx[g] for g in rng.choice(games, size=len(games), replace=True)])
        m_ov = bhr_arr[idx_b] == "over"
        m_sw = bhr_arr[idx_b] == "switch"
        if np.any(m_ov) and np.any(m_sw):
            b_adv.append(float(y_arr[idx_b][m_ov].mean() - y_arr[idx_b][m_sw].mean()))
            b_pts.append(float(pts_arr[idx_b][m_ov].mean() - pts_arr[idx_b][m_sw].mean()))
    b_adv_a, b_pts_a = np.asarray(b_adv), np.asarray(b_pts)
    boot_p_adv = float(2.0 * min((b_adv_a <= 0).mean(), (b_adv_a >= 0).mean()))
    boot_p_pts = float(2.0 * min((b_pts_a <= 0).mean(), (b_pts_a >= 0).mean()))

    # 3. Last-pick-per-chanceId deduplicated dataset (eliminating all overlapping 5s windows)
    last_df = df_s.groupby("chanceId", as_index=False).tail(1).reset_index(drop=True)
    _, _, last_metrics = fit_xpnr_model(last_df)
    last_os = last_df[last_df["bhrDefType"].isin(["over", "switch"])]
    last_ov = last_os[last_os["bhrDefType"] == "over"]
    last_sw = last_os[last_os["bhrDefType"] == "switch"]
    _, last_p_z = proportions_ztest(
        [int(last_ov[TARGET].sum()), int(last_sw[TARGET].sum())],
        [len(last_ov), len(last_sw)],
    )

    return {
        "n_unique_chances": int(df["chanceId"].nunique()),
        "n_overlap_5s": n_overlap_5s,
        "pct_overlap_5s": pct_overlap_5s,
        "ols_game_adv_p": float(ols_g_adv.pvalues["is_over"]),
        "ols_game_pts_p": float(ols_g_pts.pvalues["is_over"]),
        "ols_chance_adv_p": float(ols_c_adv.pvalues["is_over"]),
        "ols_chance_pts_p": float(ols_c_pts.pvalues["is_over"]),
        "boot_game_adv_p": boot_p_adv,
        "boot_game_adv_ci": (float(np.percentile(b_adv_a, 2.5)), float(np.percentile(b_adv_a, 97.5))),
        "boot_game_pts_p": boot_p_pts,
        "boot_game_pts_ci": (float(np.percentile(b_pts_a, 2.5)), float(np.percentile(b_pts_a, 97.5))),
        "last_pick_n": int(len(last_df)),
        "last_pick_over_adv": float(last_ov[TARGET].mean()),
        "last_pick_switch_adv": float(last_sw[TARGET].mean()),
        "last_pick_over_vs_switch_p": float(last_p_z),
        "last_pick_lr_metrics": last_metrics["LogisticRegression"],
        "last_pick_oof_base_brier": last_metrics["OOFConstantBaseline"]["brier"],
    }


def main(
    in_path: Path = IN_PATH,
    pred_path: Path = PRED_PATH,
    shap_path: Path = SHAP_PATH,
    acoe_path: Path = ACOE_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = load_filtered(in_path=in_path)
    run_coverage_tests(df)
    pred_df, shap_df, metrics = fit_xpnr_model(df)
    acoe_df = build_acoe_rankings(pred_df)
    pg_eval = evaluate_per_game_oof(pred_df)
    acoe_diag = run_acoe_diagnostics(pred_df)
    sens = run_sensitivity_checks(df)

    print("\n== Strictly Ex-Ante Pure Model (t <= 0 s, NO coverage labels; 10-Fold GroupKFold) ==")
    met_tbl = pd.DataFrame({k: v for k, v in metrics.items() if not k.startswith("_")}).T
    print(met_tbl.round(4).to_string())
    print(f"Inner GroupKFold selected LR C per fold: {metrics['_meta']['selected_lr_C_per_fold']} (median={metrics['_meta']['median_lr_C']})")
    best_name = pred_df["best_model"].iloc[0]
    print(f"Best OOF model (by ROC-AUC): {best_name}")
    print(
        f"Per-game OOF AUC: mean={pg_eval['mean_game_auc']:.4f} (SD={pg_eval['sd_game_auc']:.4f}, "
        f"{pg_eval['games_auc_gt_05']}/10 > 0.50, t={pg_eval['t_auc']:.2f}, p={pg_eval['p_auc']:.4f})"
    )
    print(
        f"Per-game Brier diff (Model - OOF Base): mean={pg_eval['mean_brier_diff']:+.5f} "
        f"({pg_eval['games_brier_improved']}/10 games improved, t={pg_eval['t_brier']:.2f}, p={pg_eval['p_brier']:.4f})"
    )

    print("\n== Sensitivity: Clustered Inference & Deduplicated Last-Pick-per-ChanceId ==")
    print(
        f"  Unique chances={sens['n_unique_chances']} | Picks within <=5.0s of prior pick in same chance: "
        f"{sens['n_overlap_5s']} ({sens['pct_overlap_5s']:.1%})"
    )
    print(
        f"  Over vs Switch clustered p-values: gameId OLS adv={sens['ols_game_adv_p']:.4f} / pts={sens['ols_game_pts_p']:.4f} | "
        f"chanceId OLS adv={sens['ols_chance_adv_p']:.4f} / pts={sens['ols_chance_pts_p']:.4f} | "
        f"game-bootstrap adv p={sens['boot_game_adv_p']:.4f} (95% CI [{sens['boot_game_adv_ci'][0]:+.3f}, {sens['boot_game_adv_ci'][1]:+.3f}]), "
        f"pts p={sens['boot_game_pts_p']:.4f}"
    )
    lm = sens["last_pick_lr_metrics"]
    print(
        f"  Last-pick-per-chanceId (n={sens['last_pick_n']}): Over={sens['last_pick_over_adv']:.3f} vs Switch={sens['last_pick_switch_adv']:.3f} "
        f"(z-test p={sens['last_pick_over_vs_switch_p']:.4f}) | LR AUC={lm['roc_auc']:.4f}, Brier={lm['brier']:.4f} "
        f"(vs OOF base {sens['last_pick_oof_base_brier']:.4f}), CalSlope={lm['cal_slope']:.3f}"
    )

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(pred_path, index=False)
    shap_df.to_parquet(shap_path, index=False)
    acoe_df.to_parquet(acoe_path, index=False)

    print("\n== Top-10 Strictly Ex-Ante OOF SHAP Feature Importances (Full-Fold Background) ==")
    print(shap_df.head(10).round(4).to_string(index=False))

    for role in ("handler", "screener"):
        d_r = acoe_diag[role]
        print(
            f"\n== Top-5 {role.upper()} ACOE (Empirical Bayes k*={d_r['k_star']:.1f}, ANOVA F={d_r['f_stat']:.2f}, "
            f"p={d_r['p_val']:.4f}, >= {MIN_ACOE_PICKS} picks) =="
        )
        print(
            f"  [Sample Caveat] {d_r['one_game_count']}/{d_r['n_qualified']} ({d_r['one_game_share']:.1%}) appear in only 1 game | "
            f"Split-half r: odd/even={d_r['split_half_odd_even_r']:+.3f} (p={d_r['split_half_odd_even_p']:.3f}), "
            f"1st/2nd half={d_r['split_half_first_second_r']:+.3f} (p={d_r['split_half_first_second_p']:.3f})"
        )
        sub = acoe_df[acoe_df["role"] == role].head(5)
        print(
            sub[["player_name", "team_name", "games_in_sample", "picks", "actual_adv_rate", "expected_adv_rate",
                 "acoe_per_pick", "acoe_shrunk_pp", "acoe_post_se", "acoe_total"]]
            .round(3).to_string(index=False)
        )

    print(f"\nSaved: {pred_path} ({len(pred_df)} rows), {shap_path} ({len(shap_df)} features), {acoe_path} ({len(acoe_df)} players)")
    return pred_df, shap_df, acoe_df


if __name__ == "__main__":
    main()
