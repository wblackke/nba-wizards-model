"""NBA 2026-27 Team Strength (Ridge Ratings), Four Factors, and Monte Carlo Season Simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class SeasonRatingResult:
    """Container for opponent-adjusted Ridge team ratings and model diagnostics."""

    ratings: pd.DataFrame
    home_court_adv: float
    league_avg_ppg: float
    game_margin_std: float
    alpha: float
    cv_rmse: float


def select_ridge_alpha(
    games_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    alphas: Tuple[float, ...] = (2.0, 5.0, 8.0, 12.0, 18.0, 25.0, 40.0),
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[float, pd.DataFrame]:
    """Select Ridge regularization strength alpha via K-fold cross-validation on game margins."""
    comp = games_df[games_df["completed"]].dropna(subset=["home_margin"]).reset_index(drop=True)
    abbrs = sorted(teams_df["abbr"].unique())
    idx_map = {a: i for i, a in enumerate(abbrs)}
    n_teams = len(abbrs)
    n_games = len(comp)

    X = np.zeros((n_games, n_teams + 1), dtype=float)
    y = comp["home_margin"].to_numpy(dtype=float)
    for row_i, r in comp.iterrows():
        X[row_i, 0] = 0.0 if r.get("neutral_site", False) else 1.0
        X[row_i, 1 + idx_map[r["home_abbr"]]] = 1.0
        X[row_i, 1 + idx_map[r["away_abbr"]]] = -1.0

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_games)
    folds = np.array_split(perm, n_folds)

    records = []
    for alpha in alphas:
        pen = np.eye(n_teams + 1) * alpha
        pen[0, 0] = 0.0  # Do not shrink home-court advantage
        sq_errs = []
        for f_idx in range(n_folds):
            val_idx = folds[f_idx]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
            beta = np.linalg.solve(X[tr_idx].T @ X[tr_idx] + pen, X[tr_idx].T @ y[tr_idx])
            preds = X[val_idx] @ beta
            sq_errs.append(np.square(y[val_idx] - preds))
        rmse = float(np.sqrt(np.mean(np.concatenate(sq_errs))))
        records.append({"alpha": alpha, "cv_rmse": rmse})

    cv_df = pd.DataFrame(records)
    best_alpha = float(cv_df.loc[cv_df["cv_rmse"].idxmin(), "alpha"])
    return best_alpha, cv_df


def fit_ridge_team_ratings(
    games_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    alpha: Optional[float] = None,
) -> SeasonRatingResult:
    """Estimate opponent-adjusted Offensive, Defensive, and Net Ratings via Ridge regression.

    Simultaneously models each game's Home Points and Away Points as:
        HomePts = mu + 0.5*HCA + Off_home - Def_away + eps
        AwayPts = mu - 0.5*HCA + Off_away - Def_home + eps
    where higher Off = better offense (pts/game above avg) and higher Def = better defense
    (pts/game prevented below avg), so Net = Off + Def.
    """
    comp = games_df[games_df["completed"]].dropna(subset=["home_score", "away_score"]).reset_index(drop=True)
    if alpha is None:
        alpha, cv_df = select_ridge_alpha(comp, teams_df)
        cv_rmse = float(cv_df.loc[cv_df["alpha"] == alpha, "cv_rmse"].iloc[0])
    else:
        _, cv_df = select_ridge_alpha(comp, teams_df, alphas=(float(alpha),))
        cv_rmse = float(cv_df["cv_rmse"].iloc[0])

    abbrs = sorted(teams_df["abbr"].unique())
    idx_map = {a: i for i, a in enumerate(abbrs)}
    n_teams = len(abbrs)
    n_games = len(comp)

    # 2 rows per game: [intercept, half_hca, Off_0..Off_{N-1}, Def_0..Def_{N-1}]
    n_cols = 2 + 2 * n_teams
    X = np.zeros((2 * n_games, n_cols), dtype=float)
    y = np.zeros(2 * n_games, dtype=float)

    for g_i, r in comp.iterrows():
        hi = idx_map[r["home_abbr"]]
        ai = idx_map[r["away_abbr"]]
        h_flag = 0.0 if r.get("neutral_site", False) else 1.0

        # Row 2*g_i: Home offense vs Away defense
        X[2 * g_i, 0] = 1.0
        X[2 * g_i, 1] = 0.5 * h_flag
        X[2 * g_i, 2 + hi] = 1.0
        X[2 * g_i, 2 + n_teams + ai] = -1.0
        y[2 * g_i] = float(r["home_score"])

        # Row 2*g_i + 1: Away offense vs Home defense
        X[2 * g_i + 1, 0] = 1.0
        X[2 * g_i + 1, 1] = -0.5 * h_flag
        X[2 * g_i + 1, 2 + ai] = 1.0
        X[2 * g_i + 1, 2 + n_teams + hi] = -1.0
        y[2 * g_i + 1] = float(r["away_score"])

    pen = np.eye(n_cols) * float(alpha)
    pen[0, 0] = 0.0
    pen[1, 1] = 0.0
    beta = np.linalg.solve(X.T @ X + pen, X.T @ y)

    mu_ppg = float(beta[0])
    hca = float(beta[1])
    off_vec = beta[2 : 2 + n_teams] - beta[2 : 2 + n_teams].mean()
    def_vec = beta[2 + n_teams :] - beta[2 + n_teams :].mean()
    net_vec = off_vec + def_vec

    # Residual std on actual game margins
    pred_margins = np.array(
        [
            (0.0 if r.get("neutral_site", False) else hca)
            + net_vec[idx_map[r["home_abbr"]]]
            - net_vec[idx_map[r["away_abbr"]]]
            for _, r in comp.iterrows()
        ]
    )
    actual_margins = comp["home_margin"].to_numpy(dtype=float)
    margin_resid = actual_margins - pred_margins
    # Degrees-of-freedom adjusted std (effective dof ~ n_teams/2 with Ridge)
    game_sigma = float(np.sqrt(np.sum(margin_resid**2) / max(n_games - n_teams * 0.6, 1.0)))

    # Compile W-L, raw scoring, and SOS per team
    net_map = dict(zip(abbrs, net_vec))
    rows = []
    for i, abbr in enumerate(abbrs):
        t_home = comp[comp["home_abbr"] == abbr]
        t_away = comp[comp["away_abbr"] == abbr]
        wins = int(t_home["home_win"].sum() + (1.0 - t_away["home_win"]).sum())
        gp = len(t_home) + len(t_away)
        losses = gp - wins
        pts_for = float(t_home["home_score"].sum() + t_away["away_score"].sum())
        pts_ag = float(t_home["away_score"].sum() + t_away["home_score"].sum())
        raw_margin = (pts_for - pts_ag) / max(gp, 1)
        opp_abbrs = list(t_home["away_abbr"]) + list(t_away["home_abbr"])
        sos = float(np.mean([net_map[o] for o in opp_abbrs])) if opp_abbrs else 0.0

        meta = teams_df[teams_df["abbr"] == abbr].iloc[0]
        rows.append(
            {
                "abbr": abbr,
                "name": meta["name"],
                "conference": meta["conference"],
                "gp": gp,
                "wins": wins,
                "losses": losses,
                "win_pct": wins / max(gp, 1),
                "ppg": pts_for / max(gp, 1),
                "opp_ppg": pts_ag / max(gp, 1),
                "raw_margin": raw_margin,
                "sos": sos,
                "adj_off": float(off_vec[i]),
                "adj_def": float(def_vec[i]),
                "adj_net": float(net_vec[i]),
                "adj_ortg_like": mu_ppg + float(off_vec[i]),
                "adj_drtg_like": mu_ppg - float(def_vec[i]),
            }
        )

    ratings_df = (
        pd.DataFrame(rows)
        .sort_values("adj_net", ascending=False)
        .reset_index(drop=True)
    )
    ratings_df["rank"] = np.arange(1, len(ratings_df) + 1)

    return SeasonRatingResult(
        ratings=ratings_df,
        home_court_adv=hca,
        league_avg_ppg=mu_ppg,
        game_margin_std=game_sigma,
        alpha=float(alpha),
        cv_rmse=cv_rmse,
    )


def fit_four_factors_regression(
    team_stats_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a league-wide Dean Oliver Offensive Four Factors regression across all 30 NBA teams.

    Returns
    -------
    coef_df : DataFrame of standardized and raw regression impacts on Offensive Rating.
    merged_df : 30-team DataFrame with Four Factors, league ranks, and predicted ORtg.
    """
    merged = team_stats_df.merge(
        ratings_df[["abbr", "wins", "losses", "adj_off", "adj_def", "adj_net"]],
        on="abbr",
        how="inner",
    ).copy()

    features = ["efg_pct", "tov_pct", "orb", "ftr_pct", "three_rate", "three_pct"]
    ff_core = ["efg_pct", "tov_pct", "orb", "ftr_pct"]

    X_raw = merged[ff_core].to_numpy(dtype=float)
    y = merged["ortg_raw"].to_numpy(dtype=float)
    X_design = np.column_stack([np.ones(len(merged)), X_raw])
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    preds = X_design @ beta
    r2 = 1.0 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2)

    # Standardized beta (impact of +1 SD in each factor on ORtg)
    stds = X_raw.std(axis=0)
    coef_rows = []
    for j, col in enumerate(ff_core):
        coef_rows.append(
            {
                "factor": col,
                "coef_per_unit": float(beta[j + 1]),
                "pts_per_1sd": float(beta[j + 1] * stds[j]),
                "league_mean": float(merged[col].mean()),
                "league_std": float(stds[j]),
                "r2_model": float(r2),
            }
        )
    coef_df = pd.DataFrame(coef_rows)

    merged["pred_ortg_ff"] = preds
    for col, asc in [
        ("ortg_raw", False),
        ("efg_pct", False),
        ("three_pct", False),
        ("three_rate", False),
        ("tov_pct", True),
        ("orb", False),
        ("ftr_pct", False),
    ]:
        merged[f"{col}_rank"] = merged[col].rank(ascending=asc, method="min").astype(int)

    return coef_df, merged


def simulate_rest_of_season(
    games_df: pd.DataFrame,
    rating_result: SeasonRatingResult,
    n_sims: int = 10000,
    rating_overrides: Optional[Mapping[str, float]] = None,
    target_games: int = 82,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate the rest of the 2026-27 NBA regular season via Monte Carlo.

    Locks in all completed games to date, simulates every remaining scheduled game using
    opponent-adjusted Ridge ratings + home-court advantage, and pads any TBD NBA Cup
    regular-season games (to reach `target_games=82`) as balanced home/away matchups vs
    league-average opponents.
    """
    ratings = rating_result.ratings.copy()
    abbrs = list(ratings["abbr"])
    idx_map = {a: i for i, a in enumerate(abbrs)}
    n_teams = len(abbrs)

    net_vec = ratings["adj_net"].to_numpy(dtype=float).copy()
    if rating_overrides:
        for ab, val in rating_overrides.items():
            if ab in idx_map:
                net_vec[idx_map[ab]] = float(val)

    base_wins = ratings["wins"].to_numpy(dtype=int)
    sched_gp = np.zeros(n_teams, dtype=int)
    for _, r in games_df.iterrows():
        if r["home_abbr"] in idx_map:
            sched_gp[idx_map[r["home_abbr"]]] += 1
        if r["away_abbr"] in idx_map:
            sched_gp[idx_map[r["away_abbr"]]] += 1

    rem = games_df[~games_df["completed"]].reset_index(drop=True)
    h_idx = np.array([idx_map[a] for a in rem["home_abbr"]], dtype=int)
    a_idx = np.array([idx_map[a] for a in rem["away_abbr"]], dtype=int)
    hca_vec = np.where(rem["neutral_site"].to_numpy(dtype=bool), 0.0, rating_result.home_court_adv)
    mean_margins = hca_vec + net_vec[h_idx] - net_vec[a_idx]

    rng = np.random.default_rng(seed)
    # Include mild team-level true-strength uncertainty (~1.1 pts/game) across simulations
    # alongside game-to-game scoring noise so win distributions are realistically calibrated.
    team_noise = rng.normal(0.0, 1.1, size=(n_sims, n_teams))
    sim_wins = np.tile(base_wins, (n_sims, 1))

    # Vectorized simulation of all remaining scheduled games
    n_rem = len(rem)
    if n_rem > 0:
        eff_means = mean_margins[None, :] + team_noise[:, h_idx] - team_noise[:, a_idx]
        game_outcomes = (
            eff_means + rng.normal(0.0, rating_result.game_margin_std, size=(n_sims, n_rem))
        ) > 0.0
        for g in range(n_rem):
            hw = game_outcomes[:, g]
            sim_wins[:, h_idx[g]] += hw.astype(int)
            sim_wins[:, a_idx[g]] += (~hw).astype(int)

    # Pad any TBD games (e.g. 2 NBA Cup regular-season games) vs league-average opponent (net=0)
    for t_i in range(n_teams):
        missing = max(0, target_games - int(sched_gp[t_i]))
        for m in range(missing):
            hca_m = rating_result.home_court_adv if (m % 2 == 0) else -rating_result.home_court_adv
            m_mean = hca_m + net_vec[t_i] + team_noise[:, t_i]
            win_m = (m_mean + rng.normal(0.0, rating_result.game_margin_std, size=n_sims)) > 0.0
            sim_wins[:, t_i] += win_m.astype(int)

    # Conference ranks per simulation for playoff (top 6), play-in (7-10), and bottom-4 lottery odds
    confs = ratings["conference"].to_numpy()
    playoff_probs = np.zeros(n_teams)
    playin_probs = np.zeros(n_teams)
    bottom4_probs = np.zeros(n_teams)

    # Add tiny tiebreaker jitter
    tie_wins = sim_wins + rng.uniform(0.0, 1e-4, size=sim_wins.shape)
    league_order = np.argsort(tie_wins, axis=1)  # ascending (worst first)
    bottom4_mask = np.zeros_like(sim_wins, dtype=bool)
    rows_arange = np.arange(n_sims)[:, None]
    bottom4_mask[rows_arange, league_order[:, :4]] = True
    bottom4_probs = bottom4_mask.mean(axis=0) * 100.0

    for conf in ("East", "West"):
        c_idx = np.where(confs == conf)[0]
        c_wins = tie_wins[:, c_idx]
        order = np.argsort(-c_wins, axis=1)  # descending (best first)
        ranks = np.empty_like(order)
        ranks[rows_arange, order] = np.arange(1, len(c_idx) + 1)
        playoff_probs[c_idx] = (ranks <= 6).mean(axis=0) * 100.0
        playin_probs[c_idx] = ((ranks >= 7) & (ranks <= 10)).mean(axis=0) * 100.0

    out = ratings[
        ["rank", "abbr", "name", "conference", "wins", "losses", "adj_off", "adj_def", "adj_net"]
    ].copy()
    out["sim_net_used"] = net_vec
    out["proj_wins"] = sim_wins.mean(axis=0)
    out["proj_losses"] = target_games - out["proj_wins"]
    out["wins_p10"] = np.quantile(sim_wins, 0.10, axis=0)
    out["wins_p90"] = np.quantile(sim_wins, 0.90, axis=0)
    out["playoff_pct"] = playoff_probs
    out["playin_pct"] = playin_probs
    out["postseason_pct"] = playoff_probs + playin_probs
    out["bottom4_lottery_pct"] = bottom4_probs
    return out.sort_values("proj_wins", ascending=False).reset_index(drop=True)
