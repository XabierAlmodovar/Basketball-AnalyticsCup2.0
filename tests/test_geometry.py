"""Unit tests for spatial PnR geometry, alias canonicalization, and continuous shooter gravity."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.aggregates import build_shooter_gravity, canonicalize, rebuild_rates, subtract_tracking_games
from src.kloppy_adapter import M_TO_FT, compute_kloppy_pick_geometry, extract_pnr_frame_from_kloppy
from src.model import (
    CAT_FEATURES,
    NUM_FEATURES,
    build_acoe_rankings,
    estimate_empirical_bayes_k,
    fit_xpnr_model,
)
from src.spatial_pnr import (
    HOOP_X,
    angle_deg,
    build_labels,
    compute_pick_geometry,
    point_segment_dist,
    resolve_hoop_x,
)


def test_screen_angle_deg() -> None:
    # 90 degrees: screener at origin, hoop along -x, handler along +y
    assert angle_deg([-10.0, 0.0], [0.0, 10.0]) == pytest.approx(90.0, abs=1e-6)
    # 180 degrees: perfectly aligned handler -> screener -> hoop
    assert angle_deg([-10.0, 0.0], [5.0, 0.0]) == pytest.approx(180.0, abs=1e-6)
    # 0 degrees: same direction
    assert angle_deg([-10.0, 0.0], [-3.0, 0.0]) == pytest.approx(0.0, abs=1e-6)


def test_min_help_dist_point_segment() -> None:
    a = np.array([-20.0, 0.0])
    b = np.array([-HOOP_X, 0.0])
    # Perpendicular interior projection -> distance = 6.0 ft
    assert point_segment_dist([-30.0, 6.0], a, b) == pytest.approx(6.0, abs=1e-6)
    # Past endpoint a -> clamps to endpoint a, distance = 5.0 ft
    assert point_segment_dist([-15.0, 0.0], a, b) == pytest.approx(5.0, abs=1e-6)
    # Exactly on segment -> 0.0 ft
    assert point_segment_dist([-35.0, 0.0], a, b) == pytest.approx(0.0, abs=1e-6)


def test_hoop_orientation_left_hoop() -> None:
    assert HOOP_X == pytest.approx(40.75, abs=1e-6)
    hx_left, src_left = resolve_hoop_x(True)
    hx_right, src_right = resolve_hoop_x(False)
    hx_fb, src_fb = resolve_hoop_x(np.nan, fallback_sign=1.0)
    assert hx_left == pytest.approx(-40.75) and src_left == "leftHoop"
    assert hx_right == pytest.approx(40.75) and src_right == "leftHoop"
    assert hx_fb == pytest.approx(40.75) and src_fb == "mean_position"


def test_alias_deduplication_no_double_counting() -> None:
    raw = pd.DataFrame(
        [
            # Player 100 appears under two alias IDs (100, 101) for Team 1
            {"player_id": 100, "player_name": "Alex Old", "team_id": 1.0, "team_name": "Team A",
             "games_played": 10, "attempts": 20, "mades": 10, "three_mades": 4, "total_points": 24,
             "fg_percentage": 0.50, "efg_percentage": 0.60, "avg_attempts_distance": 15.0},
            {"player_id": 101, "player_name": "Alex New", "team_id": 1.0, "team_name": "Team A",
             "games_played": 5, "attempts": 10, "mades": 8, "three_mades": 2, "total_points": 18,
             "fg_percentage": 0.80, "efg_percentage": 0.90, "avg_attempts_distance": 12.0},
            # Traded player 200 has Team A, Team B, and a redundant "total" row
            {"player_id": 200, "player_name": "Traded Guard", "team_id": 1.0, "team_name": "Team A",
             "games_played": 8, "attempts": 10, "mades": 5, "three_mades": 2, "total_points": 12,
             "fg_percentage": 0.50, "efg_percentage": 0.60, "avg_attempts_distance": 18.0},
            {"player_id": 200, "player_name": "Traded Guard", "team_id": 2.0, "team_name": "Team B",
             "games_played": 8, "attempts": 10, "mades": 5, "three_mades": 2, "total_points": 12,
             "fg_percentage": 0.50, "efg_percentage": 0.60, "avg_attempts_distance": 18.0},
            {"player_id": 200, "player_name": "Traded Guard", "team_id": np.nan, "team_name": "total",
             "games_played": 16, "attempts": 20, "mades": 10, "three_mades": 4, "total_points": 24,
             "fg_percentage": 0.50, "efg_percentage": 0.60, "avg_attempts_distance": 18.0},
        ]
    )
    aliases = pd.DataFrame(
        [
            {"player_id": 100, "canonical_player_id": 100, "canonical_player_name": "Alex Canonical"},
            {"player_id": 101, "canonical_player_id": 100, "canonical_player_name": "Alex Canonical"},
        ]
    )
    clean = canonicalize(raw, aliases, kind="shots", by_team=True)
    clean, failed = rebuild_rates(clean, "shots", ["fg_percentage", "efg_percentage"])
    assert failed == []
    assert len(clean) == 3  # Player 100 merged to 1 row + Player 200 (Team A, Team B), "total" dropped
    assert int(clean["attempts"].sum()) == 50  # No double counting from "total" row
    p100 = clean[clean["player_id"] == 100].iloc[0]
    assert p100["player_name"] == "Alex Canonical"
    assert p100["attempts"] == 30 and p100["mades"] == 18
    assert p100["fg_percentage"] == pytest.approx(18 / 30)
    assert p100["efg_percentage"] == pytest.approx((18 + 0.5 * 6) / 30)
    assert p100["avg_attempts_distance"] == pytest.approx((20 * 15.0 + 10 * 12.0) / 30)


def test_continuous_shooter_gravity_no_50_jump() -> None:
    shots_ps = pd.DataFrame(
        [
            # Non-shooting rim-running center (0 3PA)
            {"player_id": 1, "player_name": "Rim Center", "team_name": "A", "games_played": 30,
             "three_attempts": 0, "three_mades": 0, "contested_three_attempts": 0,
             "contested_three_mades": 0, "cns_three_attempts": 0},
            # Small-sample 2-game shooter (same raw 6.0 3PA/g as elite, must be shrunk by GP+5)
            {"player_id": 2, "player_name": "Small Sample", "team_name": "A", "games_played": 2,
             "three_attempts": 12, "three_mades": 6, "contested_three_attempts": 4,
             "contested_three_mades": 2, "cns_three_attempts": 10},
            # Elite volume 3P sniper (30 GP, 6.0 3PA/g, 50% open, 80% C&S)
            {"player_id": 3, "player_name": "Elite Sniper", "team_name": "A", "games_played": 30,
             "three_attempts": 180, "three_mades": 80, "contested_three_attempts": 100,
             "contested_three_mades": 40, "cns_three_attempts": 144},
        ]
    )
    g = build_shooter_gravity(shots_ps, prior_attempts=25.0, games_prior=5.0).set_index("player_id")
    # Non-shooting center MUST score 0.0 (never jumped to 50.0)
    assert g.loc[1, "shooter_gravity_index"] == pytest.approx(0.0, abs=1e-6)
    # 2-game shooter must be strongly shrunk well below 30-game sniper
    assert 0.0 < g.loc[2, "shooter_gravity_index"] < 65.0
    assert g.loc[3, "shooter_gravity_index"] == pytest.approx(100.0, abs=1e-6)


def test_compute_pick_geometry_ex_ante_features() -> None:
    hoop = np.array([-HOOP_X, 0.0])
    # Handler at (-15, 0), screener at (-20, 0) directly between handler & hoop -> 180 deg
    off = {
        1: (-15.0, 0.0, 0.0, 1, 0.5),   # handler
        2: (-20.0, 0.0, 0.0, 1, 0.5),   # screener
        3: (-40.0, 20.0, 0.0, 1, 0.5),  # corner shooter (high gravity)
        4: (-40.0, -20.0, 0.0, 1, 0.5), # opposite corner
        5: (-15.0, -18.0, 0.0, 1, 0.5), # wing
    }
    dfn = {
        11: (-17.0, 0.0, 0.0, 1, 0.5),  # bhr_def ABOVE screener (fighting over -> negative margin = -3.0 ft)
        12: (-30.0, 0.0, 0.0, 1, 0.5),  # scr_def in DEEP DROP (10 ft closer to hoop -> drop_depth = -10.0 ft)
        13: (-35.0, 5.0, 0.0, 1, 0.5),  # help defender 5 ft off drive lane, guarding #3
        14: (-38.0, -18.0, 0.0, 1, 0.5),
        15: (-17.0, -16.0, 0.0, 1, 0.5),
    }
    grav = {3: 90.0, 4: 60.0, 5: 30.0}
    res = compute_pick_geometry(off, dfn, handler=1, screener=2, hoop=hoop, bhr_def_id=11, scr_def_id=12, gravity=grav)
    assert res["screen_angle_deg"] == pytest.approx(180.0, abs=1e-6)
    assert res["scr_def_drop_depth"] == pytest.approx(-10.0, abs=1e-6)
    assert res["bhr_def_screen_margin"] == pytest.approx(-3.0, abs=1e-6)
    assert res["min_help_dist"] == pytest.approx(5.0, abs=1e-6)
    assert res["help_defender_gravity"] == pytest.approx(90.0, abs=1e-6)
    assert res["effective_help_cost"] == pytest.approx(90.0 / 6.0, abs=1e-6)
    assert res["offball_guarding_dist"] > 0.0


def test_public_package_import() -> None:
    acb_spatial_pnr = pytest.importorskip("acb_spatial_pnr")

    assert acb_spatial_pnr.HOOP_X == pytest.approx(40.75, abs=1e-6)
    assert callable(acb_spatial_pnr.build_shooter_gravity)
    assert callable(acb_spatial_pnr.compute_pick_geometry)
    assert callable(acb_spatial_pnr.fit_xpnr_model)
    assert callable(acb_spatial_pnr.extract_pnr_frame_from_kloppy)
    assert callable(acb_spatial_pnr.estimate_empirical_bayes_k)


def test_build_labels_strict_5s_causal_points() -> None:
    pick = pd.Series({"chanceId": "c1", "offTeamId": 10, "frame": 1000})
    idx = {
        "shots": {
            "c1": pd.DataFrame(
                [
                    # Made 2PT inside [1000, 1125] -> counts (+2 pts)
                    {"offTeamId": 10, "startFrame": 1080, "three": False, "outcome": True, "contestLevel": "open"},
                    # Made 3PT AFTER 5.0 s window (frame 1200 > 1125) -> excluded
                    {"offTeamId": 10, "startFrame": 1200, "three": True, "outcome": True, "contestLevel": "open"},
                ]
            )
        },
        "free_throws": {
            "c1": pd.DataFrame(
                [
                    # FT shot later (frame 1500) from foul committed inside window (frame 1090) -> counts (+1 pt)
                    {"offTeamId": 10, "frame": 1500, "outcome": True, "foulId": "f_in"},
                    # FT shot from foul committed AFTER window (frame 1250) -> excluded
                    {"offTeamId": 10, "frame": 1700, "outcome": True, "foulId": "f_out"},
                ]
            )
        },
        "drives": {},
        "closeouts": {},
        "foul_frame": {"f_in": 1090, "f_out": 1250},
    }
    res = build_labels(pick, idx)
    assert res["pts_scored"] == 3
    assert res["led_to_shot"] is True
    assert res["led_to_open_shot"] is True
    assert res["is_advantage_created"] is True


def test_fit_xpnr_model_groupkfold() -> None:
    assert CAT_FEATURES == []  # strictly ex-ante: post-hoc coverage tags excluded from xPnR
    rng = np.random.default_rng(7)
    n = 120
    data = {col: rng.normal(0.0, 1.0, size=n) for col in NUM_FEATURES}
    data["offball_spacing_mean_dist"] = rng.normal(30.0, 6.0, size=n)
    logits = 0.45 * (data["offball_spacing_mean_dist"] - 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    data["is_advantage_created"] = (rng.uniform(size=n) < probs).astype(bool)
    data["gameId"] = np.repeat(["g1", "g2", "g3", "g4"], n // 4)
    df = pd.DataFrame(data)

    pred_df, shap_df, metrics = fit_xpnr_model(df, n_splits=4)
    assert len(pred_df) == n
    assert {"GlobalConstantBaseline", "OOFConstantBaseline", "LogisticRegression", "LGBMClassifier"} <= set(metrics)
    assert "ece" in metrics["LogisticRegression"] and "cal_slope" in metrics["LogisticRegression"]
    assert pred_df["xPnR_advantage_prob"].between(0.0, 1.0).all()
    expected_res = pred_df["is_advantage_created"].astype(float) - pred_df["xPnR_advantage_prob"]
    assert np.allclose(pred_df["residual"], expected_res)
    assert not shap_df.empty
    assert shap_df["mean_abs_shap"].is_monotonic_decreasing
    top_row = shap_df[shap_df["feature"] == "offball_spacing_mean_dist"].iloc[0]
    assert top_row["direction"] == "+"


def test_build_acoe_rankings(tmp_path: Path) -> None:
    alias_csv = tmp_path / "aliases.csv"
    pd.DataFrame(
        [{"player_id": 1001, "canonical_player_id": 100, "canonical_player_name": "Star Guard"}]
    ).to_csv(alias_csv, index=False)

    agg_pq = tmp_path / "agg.parquet"
    pd.DataFrame(
        [
            {"player_id": 100, "player_name": "Star Guard", "team_name": "Club A", "shooter_gravity_index": 82.5},
            {"player_id": 200, "player_name": "Roll Big", "team_name": "Club A", "shooter_gravity_index": 0.0},
        ]
    ).to_parquet(agg_pq, index=False)

    rows = []
    # 10 picks under canonical ID 100 + 6 under alias ID 1001 => 16 total (>= 15)
    for i in range(16):
        hid = 100 if i < 10 else 1001
        adv = i < 12
        prob = 0.40
        rows.append(
            {
                "pickId": f"p-{i}",
                "gameId": "g1",
                "handlerId": hid,
                "screenerId": 200,
                "is_advantage_created": adv,
                "xPnR_advantage_prob": prob,
                "residual": float(adv) - prob,
                "pts_scored": 2 if adv else 0,
            }
        )
    # 4 picks for low-volume handler 300 (must be filtered out at min_picks=15)
    for i in range(4):
        rows.append(
            {
                "pickId": f"low-{i}",
                "gameId": "g1",
                "handlerId": 300,
                "screenerId": 200,
                "is_advantage_created": True,
                "xPnR_advantage_prob": 0.50,
                "residual": 0.50,
                "pts_scored": 2,
            }
        )

    acoe = build_acoe_rankings(
        pd.DataFrame(rows), alias_path=alias_csv, agg_clean_path=agg_pq, min_picks=15, shrink_k=15.0
    )
    h = acoe[acoe["role"] == "handler"]
    s = acoe[acoe["role"] == "screener"]
    assert len(h) == 1 and h.iloc[0]["player_name"] == "Star Guard"
    assert h.iloc[0]["picks"] == 16
    assert h.iloc[0]["acoe_per_pick"] == pytest.approx(0.75 - 0.40, abs=1e-6)
    assert h.iloc[0]["acoe_shrunk_pp"] == pytest.approx((0.75 - 0.40) * (16 / 31.0), abs=1e-6)
    assert h.iloc[0]["acoe_total"] == pytest.approx(16 * 0.35, abs=1e-6)
    assert len(s) == 1 and s.iloc[0]["picks"] == 20 and s.iloc[0]["player_name"] == "Roll Big"
    assert s.iloc[0]["acoe_shrunk_pp"] == pytest.approx(s.iloc[0]["acoe_per_pick"] * (20 / 35.0), abs=1e-6)


def test_empirical_bayes_k_estimation() -> None:
    rng = np.random.default_rng(123)
    pids, res = [], []
    # 20 players with true effect SD=0.10 and within-pick noise SD=0.45 -> k* ~ 0.45^2 / 0.10^2 = 20.25
    for p in range(20):
        mu = rng.normal(0.0, 0.10)
        vals = rng.normal(mu, 0.45, size=40)
        pids.extend([p] * 40)
        res.extend(vals)
    eb = estimate_empirical_bayes_k(np.array(res), np.array(pids))
    assert eb["tau2"] > 0.0
    assert 5.0 < eb["k_star"] < 80.0


def test_kloppy_adapter_metric_and_imperial() -> None:
    @dataclass(frozen=True)
    class MockTeam:
        team_id: str

    @dataclass(frozen=True)
    class MockPlayer:
        player_id: str
        team: MockTeam

    @dataclass(frozen=True)
    class MockPoint:
        x: float
        y: float

    @dataclass(frozen=True)
    class MockPlayerData:
        coordinates: MockPoint

    @dataclass
    class MockFrame:
        players_data: dict

    off_t, def_t = MockTeam("HOME"), MockTeam("AWAY")
    pts_ft = {
        MockPlayer("1", off_t): MockPlayerData(MockPoint(-15.0, 0.0)),
        MockPlayer("2", off_t): MockPlayerData(MockPoint(-20.0, 0.0)),
        MockPlayer("3", off_t): MockPlayerData(MockPoint(-38.0, 20.0)),
        MockPlayer("4", off_t): MockPlayerData(MockPoint(-38.0, -20.0)),
        MockPlayer("5", off_t): MockPlayerData(MockPoint(-15.0, -18.0)),
        MockPlayer("11", def_t): MockPlayerData(MockPoint(-17.0, 0.0)),
        MockPlayer("12", def_t): MockPlayerData(MockPoint(-30.0, 0.0)),
        MockPlayer("13", def_t): MockPlayerData(MockPoint(-35.0, 5.0)),
        MockPlayer("14", def_t): MockPlayerData(MockPoint(-37.0, -18.0)),
        MockPlayer("15", def_t): MockPlayerData(MockPoint(-17.0, -16.0)),
    }
    pts_m = {
        p: MockPlayerData(MockPoint(d.coordinates.x / M_TO_FT, d.coordinates.y / M_TO_FT))
        for p, d in pts_ft.items()
    }
    off_ft, dfn_ft = extract_pnr_frame_from_kloppy(MockFrame(pts_ft), off_team_id="HOME", units="ft")
    off_m, dfn_m = extract_pnr_frame_from_kloppy(MockFrame(pts_m), off_team_id="HOME", units="m")
    assert set(off_ft) == {1, 2, 3, 4, 5} and set(dfn_ft) == {11, 12, 13, 14, 15}
    assert off_m[1][0] == pytest.approx(off_ft[1][0], abs=1e-4)

    g_ft = compute_kloppy_pick_geometry(MockFrame(pts_ft), "HOME", handler=1, screener=2, left_hoop=True, units="ft")
    g_m = compute_kloppy_pick_geometry(MockFrame(pts_m), "HOME", handler=1, screener=2, left_hoop=True, units="m")
    assert g_ft["scr_def_drop_depth"] == pytest.approx(-10.0, abs=1e-6)
    assert g_m["scr_def_drop_depth"] == pytest.approx(g_ft["scr_def_drop_depth"], abs=1e-4)
    assert g_m["min_help_dist"] == pytest.approx(5.0, abs=1e-4)


def test_subtract_tracking_games_removes_in_sample_shots(tmp_path: Path) -> None:
    gdir = tmp_path / "999"
    gdir.mkdir()
    ev = {
        "possessions": [{"offPlayerIds": [10], "defPlayerIds": [20]}],
        "shots": [
            {"shooterId": 10, "three": True, "outcome": True, "contested": False, "catchAndShoot": True},
            {"shooterId": 10, "three": True, "outcome": False, "contested": True, "catchAndShoot": False},
        ],
    }
    (gdir / "999_dynamic_events.json").write_text(json.dumps(ev), encoding="utf-8")
    shots_ps = pd.DataFrame(
        [
            {
                "player_id": 10, "player_name": "Guard", "team_name": "A", "games_played": 20,
                "three_attempts": 100, "three_mades": 40, "contested_three_attempts": 30,
                "contested_three_mades": 10, "cns_three_attempts": 60,
            }
        ]
    )
    out = subtract_tracking_games(shots_ps, matches_dir=tmp_path)
    assert out.iloc[0]["games_played"] == pytest.approx(19.0)
    assert out.iloc[0]["three_attempts"] == pytest.approx(98.0)
    assert out.iloc[0]["three_mades"] == pytest.approx(39.0)
    assert out.iloc[0]["contested_three_attempts"] == pytest.approx(29.0)
    assert out.iloc[0]["cns_three_attempts"] == pytest.approx(59.0)
