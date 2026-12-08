"""Statistical tests, GroupKFold PnR advantage models and SHAP analysis (ACB 2025/26).

Inputs : data/processed/picks_spatial_features.parquet
Outputs: data/processed/model_predictions.parquet
         data/processed/shap_summary.parquet

Usage: py src/model.py
"""
from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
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
import shap

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "picks_spatial_features.parquet"
PRED_PATH = ROOT / "data" / "processed" / "model_predictions.parquet"
SHAP_PATH = ROOT / "data" / "processed" / "shap_summary.parquet"

MAX_INVOLVED_ERR = 4.0
TARGET = "is_advantage_created"
MAIN_COVERAGES = ["over", "under", "switch"]

NUM_FEATURES = [
    "dist_to_basket",
    "bhr_def_dist",
    "scr_def_dist",
    "handler_screener_dist",
    "screen_angle_deg",
    "min_help_dist",
    "offball_spacing_hull_area",
    "offball_spacing_mean_dist",
    "handler_speed_post_1s",
    "offball_gravity_mean",
    "help_defender_gravity",
    "effective_help_cost",
    "shotClock",
]
CAT_FEATURES = ["bhrDefType", "scrDefType"]


def load_filtered() -> pd.DataFrame:
    df = pd.read_parquet(IN_PATH)
    n_raw = len(df)
    mask = (df["has_tracking"] == True) & (df["involved_pred_error"] < MAX_INVOLVED_ERR)
    out = df[mask].copy().reset_index(drop=True)
    print(f"Loaded {n_raw} picks -> filtered to {len(out)} "
          f"(has_tracking=True & involved_pred_error<{MAX_INVOLVED_ERR} ft, dropped {n_raw - len(out)}).")
    return out


def run_coverage_tests(df: pd.DataFrame) -> dict:
    sub = df[df["bhrDefType"].isin(MAIN_COVERAGES)].copy()
    print("\n== Contrastes estadisticos entre coberturas (over / under / switch) ==")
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

    # 1. Advantage created: chi-square omnibus + pairwise z-test of proportions
    ct = pd.crosstab(sub["bhrDefType"], sub[TARGET]).reindex(MAIN_COVERAGES)
    chi2, p_chi2, dof, _ = stats.chi2_contingency(ct)
    print(f"\n[is_advantage_created] Chi-cuadrado omnibus (df={dof}): chi2={chi2:.4f}, p={p_chi2:.5f}")
    pair_adv = {}
    for a, b in combinations(MAIN_COVERAGES, 2):
        ga = sub.loc[sub["bhrDefType"] == a, TARGET].astype(int)
        gb = sub.loc[sub["bhrDefType"] == b, TARGET].astype(int)
        z_stat, p_val = proportions_ztest([ga.sum(), gb.sum()], [len(ga), len(gb)])
        pair_adv[f"{a}_vs_{b}"] = (float(z_stat), float(p_val))
        print(f"  Proporciones {a:6s} vs {b:6s}: diff={ga.mean() - gb.mean():+.4f}, z={z_stat:+.3f}, p={p_val:.5f}")

    # 2. Points scored: Kruskal-Wallis omnibus + pairwise Mann-Whitney U
    groups_pts = [sub.loc[sub["bhrDefType"] == c, "pts_scored"].to_numpy() for c in MAIN_COVERAGES]
    kw_stat, p_kw = stats.kruskal(*groups_pts)
    print(f"\n[pts_scored] Kruskal-Wallis omnibus: H={kw_stat:.4f}, p={p_kw:.5f}")
    pair_pts = {}
    for a, b in combinations(MAIN_COVERAGES, 2):
        ga = sub.loc[sub["bhrDefType"] == a, "pts_scored"].to_numpy()
        gb = sub.loc[sub["bhrDefType"] == b, "pts_scored"].to_numpy()
        u_stat, p_val = stats.mannwhitneyu(ga, gb, alternative="two-sided")
        pair_pts[f"{a}_vs_{b}"] = (float(u_stat), float(p_val))
        print(f"  Mann-Whitney {a:6s} vs {b:6s}: diff={ga.mean() - gb.mean():+.4f}, U={u_stat:.1f}, p={p_val:.5f}")

    return {"p_chi2": float(p_chi2), "pair_adv": pair_adv, "p_kw": float(p_kw), "pair_pts": pair_pts}


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("sc", StandardScaler()))
    cat_steps = [
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUM_FEATURES),
            ("cat", Pipeline(cat_steps), CAT_FEATURES),
        ],
        remainder="drop",
    )


def _extract_shap_2d(sv) -> np.ndarray:
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=float)
    arr = np.asarray(sv, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def evaluate_models(df: pd.DataFrame):
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = df[TARGET].astype(int).to_numpy()
    groups = df["gameId"].to_numpy()

    n_splits = min(10, df["gameId"].nunique())
    gkf = GroupKFold(n_splits=n_splits)

    oof_lr = np.zeros(len(df), dtype=float)
    oof_lgb = np.zeros(len(df), dtype=float)

    # Fit canonical feature names once on full data for consistent SHAP aggregation across folds
    pre_full_lr = make_preprocessor(scale_numeric=True)
    pre_full_lr.fit(X)
    all_feat_names = list(pre_full_lr.get_feature_names_out())
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in all_feat_names]

    shap_lr_oof = pd.DataFrame(0.0, index=df.index, columns=clean_names)
    shap_lgb_oof = pd.DataFrame(0.0, index=df.index, columns=clean_names)
    X_trans_lr_oof = pd.DataFrame(np.nan, index=df.index, columns=clean_names)
    X_trans_lgb_oof = pd.DataFrame(np.nan, index=df.index, columns=clean_names)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]

        # --- Model 1: Logistic Regression ---
        pre_lr = make_preprocessor(scale_numeric=True)
        X_tr_lr = pre_lr.fit_transform(X_tr)
        X_va_lr = pre_lr.transform(X_va)
        fn_lr = [n.replace("num__", "").replace("cat__", "") for n in pre_lr.get_feature_names_out()]

        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        lr.fit(X_tr_lr, y_tr)
        oof_lr[va_idx] = lr.predict_proba(X_va_lr)[:, 1]

        exp_lr = shap.LinearExplainer(lr, X_tr_lr)
        sv_lr = _extract_shap_2d(exp_lr.shap_values(X_va_lr))
        for j, col in enumerate(fn_lr):
            if col in shap_lr_oof.columns:
                shap_lr_oof.iloc[va_idx, shap_lr_oof.columns.get_loc(col)] = sv_lr[:, j]
                X_trans_lr_oof.iloc[va_idx, X_trans_lr_oof.columns.get_loc(col)] = X_va_lr[:, j]

        # --- Model 2: Regularized LightGBM ---
        pre_lgb = make_preprocessor(scale_numeric=False)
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

    metrics = {}
    for name, probs in [("LogisticRegression", oof_lr), ("LGBMClassifier", oof_lgb)]:
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y, probs)),
            "brier": float(brier_score_loss(y, probs)),
            "log_loss": float(log_loss(y, probs)),
        }

    print(f"\n== Validacion cruzada GroupKFold (n_splits={n_splits}, por gameId) ==")
    met_df = pd.DataFrame(metrics).T
    print(met_df.round(4).to_string())

    best_name = max(metrics, key=lambda m: (metrics[m]["roc_auc"], -metrics[m]["brier"]))
    print(f"\nMejor modelo OOF (por ROC-AUC): {best_name}")

    if best_name == "LGBMClassifier":
        best_probs, best_shap, best_X = oof_lgb, shap_lgb_oof, X_trans_lgb_oof
    else:
        best_probs, best_shap, best_X = oof_lr, shap_lr_oof, X_trans_lr_oof

    # Build SHAP summary table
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

    # Save predictions
    pred_df = df.copy()
    pred_df["prob_logreg"] = oof_lr
    pred_df["prob_lgbm"] = oof_lgb
    pred_df["xPnR_advantage_prob"] = best_probs
    pred_df["residual"] = pred_df[TARGET].astype(float) - pred_df["xPnR_advantage_prob"]
    pred_df["best_model"] = best_name

    PRED_PATH.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(PRED_PATH, index=False)
    shap_df.to_parquet(SHAP_PATH, index=False)

    print("\n== Top-10 variables por importancia SHAP (OOF) ==")
    print(shap_df.head(10).round(4).to_string(index=False))
    print(f"\nGuardado: {PRED_PATH} ({len(pred_df)} filas)")
    print(f"Guardado: {SHAP_PATH} ({len(shap_df)} variables)")
    return pred_df, shap_df, metrics


def main() -> None:
    df = load_filtered()
    run_coverage_tests(df)
    evaluate_models(df)


if __name__ == "__main__":
    main()
