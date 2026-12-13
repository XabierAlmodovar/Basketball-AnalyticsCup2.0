"""End-to-end reproducible pipeline for SkillCorner x PySport Analytics Cup 2.0 (ACB 2025/26).

Usage:
    python run_pipeline.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import aggregates, model, spatial_pnr, viz

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"

REQUIRED_AGG_FILES = [
    DATA_DIR / "player_id_aliases.csv",
    DATA_DIR / "aggregates" / "acb_shotsaggregates_20252026.csv",
    DATA_DIR / "aggregates" / "acb_drivesaggregates_20252026.csv",
    DATA_DIR / "aggregates" / "acb_picksaggregates_20252026.csv",
]

EXPECTED_OUTPUTS = [
    PROCESSED_DIR / "acb_clean_aggregates.parquet",
    PROCESSED_DIR / "acb_pnr_coverage_matrix.parquet",
    PROCESSED_DIR / "shooter_gravity.json",
    PROCESSED_DIR / "shooter_gravity_lo10.json",
    PROCESSED_DIR / "picks_spatial_features.parquet",
    PROCESSED_DIR / "model_predictions.parquet",
    PROCESSED_DIR / "shap_summary.parquet",
    PROCESSED_DIR / "acoe_rankings.parquet",
    OUTPUTS_DIR / "fig1_spatial_geometry_court.png",
    OUTPUTS_DIR / "fig2_model_shap_and_acb_matrix.png",
]


def verify_inputs() -> list[str]:
    missing = [p for p in REQUIRED_AGG_FILES if not p.is_file()]
    matches_dir = DATA_DIR / "matches"
    if not matches_dir.is_dir():
        missing.append(matches_dir)

    if missing:
        lines = "\n".join(f"  - {p.relative_to(ROOT)}" for p in missing)
        raise FileNotFoundError(
            "Required SkillCorner Open Data inputs are missing:\n"
            f"{lines}\n"
            "Place the official SkillCorner Basketball Open Data files under data/ and re-run."
        )

    game_dirs = sorted(p for p in matches_dir.iterdir() if p.is_dir())
    if not game_dirs:
        raise FileNotFoundError(f"No match subdirectories found under {matches_dir}.")

    valid_games: list[str] = []
    for gdir in game_dirs:
        gid = gdir.name
        req = [
            gdir / f"{gid}_dynamic_events.json",
            gdir / f"{gid}_game_data.json",
            gdir / f"{gid}_tracking_data.jsonl.gz",
        ]
        if all(r.is_file() for r in req):
            valid_games.append(gid)
        else:
            missing_m = [r.name for r in req if not r.is_file()]
            raise FileNotFoundError(f"Incomplete match directory {gid}; missing: {missing_m}")

    print(
        f"[OK] Verified input data: 3 season aggregate CSVs, player_id_aliases.csv, "
        f"and {len(valid_games)} complete match directories."
    )
    return valid_games


def verify_outputs() -> None:
    missing = [p for p in EXPECTED_OUTPUTS if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Pipeline finished but expected outputs are missing/empty: {missing}")


def main() -> None:
    t_total = time.perf_counter()
    print("=" * 72)
    print("SkillCorner x PySport Analytics Cup 2.0 — ACB 2025/26 Ex-Ante PnR Pipeline")
    print("=" * 72)

    verify_inputs()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    stages = [
        ("1. Season Aggregates & Continuous Gravity (src.aggregates)", aggregates.main),
        ("2. Strictly Ex-Ante Spatial PnR Features (src.spatial_pnr)", spatial_pnr.main),
        ("3. Statistical Tests, GroupKFold, SHAP & ACOE (src.model)", model.main),
        ("4. Publication Figures @ 300 DPI in English (src.viz)", viz.main),
    ]

    timings: list[tuple[str, float]] = []
    for label, fn in stages:
        print("\n" + "-" * 72)
        print(f"STAGE {label}")
        print("-" * 72)
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        timings.append((label, dt))
        print(f"[DONE] {label} finished in {dt:.1f}s")

    verify_outputs()
    total_dt = time.perf_counter() - t_total

    print("\n" + "=" * 72)
    print("PIPELINE VERIFICATION SUMMARY")
    print("=" * 72)
    for label, dt in timings:
        print(f"  {label:<58s} {dt:6.1f}s")
    print(f"  {'TOTAL RUNTIME':<58s} {total_dt:6.1f}s")
    print("\nGenerated artifacts:")
    for p in EXPECTED_OUTPUTS:
        size_kb = p.stat().st_size / 1024
        print(f"  [OK] {p.relative_to(ROOT)} ({size_kb:,.1f} KB)")
    print("=" * 72)


if __name__ == "__main__":
    main()
