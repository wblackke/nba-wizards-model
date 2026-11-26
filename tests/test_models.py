"""Unit tests for the NBA 2026-27 season simulator & Washington Wizards floor-spacing model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.season_model import fit_ridge_team_ratings, simulate_rest_of_season
from src.spacing import (
    _classify_shot_zone,
    _lineup_features,
    fit_shot_quality_model,
)


def _synthetic_league() -> tuple[pd.DataFrame, pd.DataFrame]:
    abbrs = [f"E{i}" for i in range(1, 7)] + [f"W{i}" for i in range(1, 7)]
    teams = pd.DataFrame(
        {
            "team_id": [str(i) for i in range(1, 13)],
            "abbr": abbrs,
            "name": [f"Team {a}" for a in abbrs],
            "conference": ["East"] * 6 + ["West"] * 6,
        }
    )
    rng = np.random.default_rng(7)
    true_str = {a: s for a, s in zip(abbrs, np.linspace(8.0, -8.0, 12))}
    games = []
    gid = 1
    for i, h in enumerate(abbrs):
        for j, a in enumerate(abbrs):
            if i == j:
                continue
            completed = (gid % 3 != 0)
            if completed:
                margin = 2.5 + true_str[h] - true_str[a] + rng.normal(0.0, 8.0)
                h_sc = round(112.0 + 0.5 * margin)
                a_sc = round(112.0 - 0.5 * margin)
            else:
                h_sc, a_sc = np.nan, np.nan
            games.append(
                {
                    "game_id": str(gid),
                    "date": "2026-11-01",
                    "completed": completed,
                    "home_abbr": h,
                    "away_abbr": a,
                    "home_score": h_sc,
                    "away_score": a_sc,
                    "home_margin": h_sc - a_sc if completed else np.nan,
                    "home_win": float(h_sc > a_sc) if completed else np.nan,
                    "neutral_site": False,
                }
            )
            gid += 1
    return pd.DataFrame(games), teams


def test_ridge_team_ratings_recovers_strength_order() -> None:
    games, teams = _synthetic_league()
    res = fit_ridge_team_ratings(games, teams, alpha=5.0)
    assert len(res.ratings) == 12
    assert res.home_court_adv > 0.0
    # Top teams (E1/E2) should rank far above bottom teams (W5/W6)
    top_net = float(res.ratings.loc[res.ratings["abbr"] == "E1", "adj_net"].iloc[0])
    bot_net = float(res.ratings.loc[res.ratings["abbr"] == "W6", "adj_net"].iloc[0])
    assert top_net > bot_net + 5.0


def test_monte_carlo_simulator_respects_override_direction() -> None:
    games, teams = _synthetic_league()
    res = fit_ridge_team_ratings(games, teams, alpha=5.0)
    sim_base = simulate_rest_of_season(games, res, n_sims=1000, target_games=22, seed=42)
    w6_base = float(sim_base.loc[sim_base["abbr"] == "W6", "proj_wins"].iloc[0])

    sim_boost = simulate_rest_of_season(
        games, res, n_sims=1000, rating_overrides={"W6": 6.0}, target_games=22, seed=42
    )
    w6_boost = float(sim_boost.loc[sim_boost["abbr"] == "W6", "proj_wins"].iloc[0])
    assert w6_boost > w6_base + 2.0


def test_shot_zone_classification_geometry() -> None:
    z_rim, d_rim, _ = _classify_shot_zone(25.5, 1.0, 2)
    assert z_rim == "Restricted Area" and d_rim < 2.0

    z_c3, d_c3, _ = _classify_shot_zone(2.0, 2.0, 3)
    assert z_c3 == "Corner 3" and 22.0 <= d_c3 <= 24.0

    z_ab3, d_ab3, _ = _classify_shot_zone(15.0, 24.0, 3)
    assert z_ab3 == "Above-Break 3" and np.isclose(d_ab3, 26.0, atol=0.1)


def test_lineup_features_distinguishes_double_big_vs_solo_big() -> None:
    double_big = _lineup_features(
        ["Trae Young", "Kyshawn George", "AJ Dybantsa", "Anthony Davis", "Alex Sarr"]
    )
    solo_big = _lineup_features(
        ["Trae Young", "Kyshawn George", "Tre Johnson", "Khris Middleton", "Anthony Davis"]
    )
    assert double_big["frontcourt_bucket"] == "AD + Sarr (Double Big)"
    assert solo_big["frontcourt_bucket"] == "AD at Center (Solo Big)"
    assert solo_big["gravity_score"] > double_big["gravity_score"] + 1.0
    assert double_big["n_non_shooters"] == 2
    assert solo_big["n_non_shooters"] == 1


def test_shot_quality_model_orders_rim_above_three() -> None:
    rng = np.random.default_rng(11)
    rows = []
    for _ in range(200):
        rows.append(
            {
                "dist_ft": 1.5, "shot_value": 2, "zone": "Restricted Area",
                "shot_type": "Dunk", "made": int(rng.random() < 0.85),
                "efg_val": 0.0,
            }
        )
        rows.append(
            {
                "dist_ft": 25.5, "shot_value": 3, "zone": "Above-Break 3",
                "shot_type": "Off-Dribble Jumper", "made": int(rng.random() < 0.33),
                "efg_val": 0.0,
            }
        )
    df = pd.DataFrame(rows)
    df["efg_val"] = df["made"] * np.where(df["shot_value"] == 3, 1.5, 1.0)
    scored, metrics = fit_shot_quality_model(df)
    assert metrics["brier_score"] < 0.22
    rim_xfg = scored.loc[scored["zone"] == "Restricted Area", "xfg_prob"].mean()
    three_xfg = scored.loc[scored["zone"] == "Above-Break 3", "xfg_prob"].mean()
    assert rim_xfg > three_xfg + 0.35
