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
ACOE_SHRINK_K = 15.0

# Strictly ex-ante features (measured at or before t = 0 s; zero post-pick leakage)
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
CAT_FEATURES = ["bhrDefType", "scrDefType"]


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
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("sc", StandardScaler()))
    cat_steps = [
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_features),
            ("cat", Pipeline(cat_steps), cat_features),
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


def fit_xpnr_model(
    df: pd.DataFrame,
    num_features: list[str] | None = None,
    cat_features: list[str] | None = None,
    target_col: str = TARGET,
    group_col: str = "gameId",
    n_splits: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Path-agnostic pure function comparing LogisticRegression vs LGBMClassifier via GroupKFold.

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

    pre_full = make_preprocessor(num_f, cat_f, scale_numeric=True)
    pre_full.fit(X)
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in pre_full.get_feature_names_out()]

    shap_lr_oof = pd.DataFrame(0.0, index=df.index, columns=clean_names)
    shap_lgb_oof = pd.DataFrame(0.0, index=df.index, columns=clean_names)
    X_trans_lr_oof = pd.DataFrame(np.nan, index=df.index, columns=clean_names)
    X_trans_lgb_oof = pd.DataFrame(np.nan, index=df.index, columns=clean_names)

    for tr_idx, va_idx in gkf.split(X, y, groups):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va = X.iloc[va_idx]
        oof_base[va_idx] = float(np.mean(y_tr))

        # Model 1: Regularized Logistic Regression
        pre_lr = make_preprocessor(num_f, cat_f, scale_numeric=True)
        X_tr_lr = pre_lr.fit_transform(X_tr)
        X_va_lr = pre_lr.transform(X_va)
        fn_lr = [n.replace("num__", "").replace("cat__", "") for n in pre_lr.get_feature_names_out()]

        lr = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
        lr.fit(X_tr_lr, y_tr)
        oof_lr[va_idx] = lr.predict_proba(X_va_lr)[:, 1]

        exp_lr = shap.LinearExplainer(lr, X_tr_lr)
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

    metrics = {}
    for name, probs in [
        ("ConstantBaseline", oof_base),
        ("LogisticRegression", oof_lr),
        ("LGBMClassifier", oof_lgb),
    ]:
        metrics[name] = {
            "roc_auc": float(roc_auc_score(y, probs)),
            "brier": float(brier_score_loss(y, probs)),
            "log_loss": float(log_loss(y, probs)),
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
    pred_df["prob_logreg"] = oof_lr
    pred_df["prob_lgbm"] = oof_lgb
    pred_df["xPnR_advantage_prob"] = best_probs
    pred_df["residual"] = pred_df[target_col].astype(float) - pred_df["xPnR_advantage_prob"]
    pred_df["best_model"] = best_name
    return pred_df, shap_df, metrics


def build_acoe_rankings(
    pred_df: pd.DataFrame,
    alias_path: Path = ALIAS_PATH,
    agg_clean_path: Path = AGG_CLEAN_PATH,
    min_picks: int = MIN_ACOE_PICKS,
    shrink_k: float = ACOE_SHRINK_K,
) -> pd.DataFrame:
    """Compute Advantage Created Over Expected (ACOE = actual - xPnR_advantage_prob) by handler & screener.

    Adds Bayesian sample-size shrinkage `acoe_shrunk_pp = acoe_per_pick * (picks / (picks + shrink_k))`
    and sorts exploratory rankings by `acoe_shrunk_pp` to penalize small samples while keeping raw values.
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

    frames = []
    for role, col in (("handler", "handlerId"), ("screener", "screenerId")):
        d = pred_df.copy()
        d["canonical_player_id"] = d[col].astype(int).map(lambda x: amap.get(x, x))
        g = (
            d.groupby("canonical_player_id", as_index=False)
            .agg(
                picks=("pickId", "size"),
                actual_adv_rate=(TARGET, "mean"),
                expected_adv_rate=("xPnR_advantage_prob", "mean"),
                acoe_per_pick=("residual", "mean"),
                acoe_total=("residual", "sum"),
                pts_per_pick=("pts_scored", "mean"),
            )
        )
        g = g[g["picks"] >= min_picks].copy()
        g["acoe_shrunk_pp"] = g["acoe_per_pick"] * (g["picks"] / (g["picks"] + shrink_k))
        g["role"] = role
        g["player_name"] = g["canonical_player_id"].map(lambda x: nmap.get(x, str(x)))
        g["team_name"] = g["canonical_player_id"].map(lambda x: tmap.get(x, ""))
        g["shooter_gravity_index"] = g["canonical_player_id"].map(lambda x: gmap.get(x, 0.0))
        frames.append(g)

    cols = [
        "role", "canonical_player_id", "player_name", "team_name", "picks",
        "actual_adv_rate", "expected_adv_rate", "acoe_per_pick", "acoe_shrunk_pp",
        "acoe_total", "pts_per_pick", "shooter_gravity_index",
    ]
    out = pd.concat(frames, ignore_index=True)[cols]
    return out.sort_values(["role", "acoe_shrunk_pp"], ascending=[True, False]).reset_index(drop=True)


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

    print("\n== Strictly Ex-Ante GroupKFold Validation (n_splits=10, grouped by gameId) ==")
    print(pd.DataFrame(metrics).T.round(4).to_string())
    best_name = pred_df["best_model"].iloc[0]
    print(f"\nBest OOF model (by ROC-AUC): {best_name}")

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_parquet(pred_path, index=False)
    shap_df.to_parquet(shap_path, index=False)
    acoe_df.to_parquet(acoe_path, index=False)

    print("\n== Top-10 Ex-Ante OOF SHAP Feature Importances ==")
    print(shap_df.head(10).round(4).to_string(index=False))

    for role in ("handler", "screener"):
        print(f"\n== Top-5 {role.upper()} ACOE (Shrunk Bayesian Ranking, >= {MIN_ACOE_PICKS} picks, k={int(ACOE_SHRINK_K)}) ==")
        sub = acoe_df[acoe_df["role"] == role].head(5)
        print(
            sub[["player_name", "team_name", "picks", "actual_adv_rate", "expected_adv_rate", "acoe_per_pick", "acoe_shrunk_pp", "acoe_total"]]
            .round(3).to_string(index=False)
        )

    print(f"\nSaved: {pred_path} ({len(pred_df)} rows), {shap_path} ({len(shap_df)} features), {acoe_path} ({len(acoe_df)} players)")
    return pred_df, shap_df, acoe_df


if __name__ == "__main__":
    main()
