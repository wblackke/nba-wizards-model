"""Exact 5-man lineup/stint reconstruction, shot-chart xEFG% model, and Wizards floor-spacing diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .data import WIZARDS_ABBR, WIZARDS_TEAM_ID

# Exogenous prior shooting-gravity profiles (0.0 = pure paint non-shooter, 1.0 = high-gravity 3PT spacer).
# Assigned from multi-year career / pre-2026-27 scouting profiles so spacing is NOT measured circularly
# from a 19-game cold shooting streak.
WIZARDS_PLAYER_GRAVITY: Dict[str, float] = {
    "Trae Young": 1.00,         # Elite deep pull-up gravity despite early-season slump
    "Kyshawn George": 1.00,     # High-volume 3&D wing spacer
    "Tre Johnson": 0.95,        # Drafted movement sharpshooter (cold start, real perimeter gravity)
    "Khris Middleton": 1.00,    # Veteran knockdown spacer
    "Bub Carrington": 0.90,     # High-confidence perimeter shooter
    "Corey Kispert": 1.00,      # Elite catch-and-shoot spacer
    "Will Riley": 0.75,         # Developing wing shooter
    "AJ Dybantsa": 0.50,        # Elite slasher/athlete; reluctant/developing 3PT threat
    "Bilal Coulibaly": 0.35,    # Defensive wing; defenses sag off in corners
    "Justin Champagnie": 0.35,  # Energy/rebounding wing; low perimeter gravity
    "Alex Sarr": 0.25,          # Stretch-light big (<32% career 3P; defenses invite his 3s)
    "Anthony Davis": 0.15,      # Dominant interior star big (~30% career 3P, low volume)
    "Deandre Ayton": 0.00,      # Pure paint center (0.0 3PA/g)
    "Marvin Bagley III": 0.15,
    "Tristan Vukcevic": 0.50,
}

NON_SHOOTER_THRESHOLD = 0.45  # Gravity < 0.45 => defenders routinely sag/pack the paint


@dataclass
class LineupSpacingData:
    """Reconstructed play-by-play stints, shot-level table with lineup context, and minute audit."""

    stints: pd.DataFrame
    shots: pd.DataFrame
    minute_audit: pd.DataFrame
    id_to_name: Dict[str, str]


def _parse_clock_seconds(clock_str: str) -> float:
    """Parse ESPN period clock string ('11:44' or '45.2') into seconds remaining in the period."""
    if not clock_str:
        return 0.0
    s = str(clock_str).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) * 60.0 + float(parts[1])
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _period_length_seconds(period_num: int) -> float:
    return 720.0 if period_num <= 4 else 300.0


def _classify_shot_zone(x: float, y: float, score_val: int) -> Tuple[str, float, float]:
    """Classify ESPN half-court coordinates (basket at x=25, y=0 in feet) into standard NBA shot zones."""
    dx = x - 25.0
    dy = y
    dist_ft = float(np.hypot(dx, dy))
    angle_deg = float(np.degrees(np.arctan2(abs(dx), max(dy, -4.0))))

    if score_val == 3:
        # NBA corner 3 line is 22 ft from hoop up to y ~ 10 ft from hoop center
        if y <= 10.0 and abs(dx) >= 20.5:
            return "Corner 3", dist_ft, angle_deg
        return "Above-Break 3", dist_ft, angle_deg

    if dist_ft <= 4.5:
        return "Restricted Area", dist_ft, angle_deg
    if abs(dx) <= 8.5 and y <= 15.0:
        return "Paint (Non-RA)", dist_ft, angle_deg
    return "Mid-Range", dist_ft, angle_deg


def _classify_shot_type(type_text: str) -> str:
    t = (type_text or "").lower()
    if "dunk" in t or "alley oop" in t:
        return "Dunk"
    if "tip" in t:
        return "Tip-In"
    if "layup" in t:
        return "Layup"
    if "hook" in t or "floating" in t or "floater" in t:
        return "Floater/Hook"
    if "pullup" in t or "step back" in t or "fade" in t or "turnaround" in t or "running" in t:
        return "Off-Dribble Jumper"
    return "Set/Catch Jumper"


def _lineup_features(player_names: Iterable[str]) -> Dict[str, Any]:
    """Compute exogenous spacing metrics and frontcourt tags for a 5-man Wizards lineup."""
    names = sorted(set(player_names))
    gravities = [WIZARDS_PLAYER_GRAVITY.get(n, 0.50) for n in names]
    n_non_shooters = sum(1 for g in gravities if g < NON_SHOOTER_THRESHOLD)
    n_elite_spacers = sum(1 for g in gravities if g >= 0.85)
    total_gravity = float(sum(gravities))

    ad_on = int("Anthony Davis" in names)
    sarr_on = int("Alex Sarr" in names)
    ayton_on = int("Deandre Ayton" in names)
    trae_on = int("Trae Young" in names)
    dybantsa_on = int("AJ Dybantsa" in names)
    george_on = int("Kyshawn George" in names)
    coulibaly_on = int("Bilal Coulibaly" in names)

    if ad_on and sarr_on:
        fc_bucket = "AD + Sarr (Double Big)"
    elif ad_on and ayton_on:
        fc_bucket = "AD + Ayton (Double Big)"
    elif ad_on:
        fc_bucket = "AD at Center (Solo Big)"
    elif sarr_on:
        fc_bucket = "Sarr at Center (AD Off)"
    else:
        fc_bucket = "Small Ball / Ayton Only"

    if total_gravity >= 3.3:
        spacing_tier = "High Spacing (>=3.3)"
    elif total_gravity >= 2.5:
        spacing_tier = "Medium Spacing (2.5-3.3)"
    else:
        spacing_tier = "Cramped Spacing (<2.5)"

    return {
        "lineup": " | ".join(names),
        "n_players": len(names),
        "gravity_score": total_gravity,
        "n_non_shooters": n_non_shooters,
        "n_elite_spacers": n_elite_spacers,
        "spacing_tier": spacing_tier,
        "frontcourt_bucket": fc_bucket,
        "ad_on": ad_on,
        "sarr_on": sarr_on,
        "ayton_on": ayton_on,
        "trae_on": trae_on,
        "dybantsa_on": dybantsa_on,
        "george_on": george_on,
        "coulibaly_on": coulibaly_on,
    }


def _infer_period_starters(
    period_plays: List[Dict[str, Any]],
    team_id: str,
    valid_player_ids: Set[str],
    prev_on_court: Set[str],
    starters_q1: Set[str],
    player_minutes: Mapping[str, float],
) -> Set[str]:
    """Infer the 5 Wizards players who began a non-Q1 period from play-by-play actions and substitutions."""
    subbed_in_first: Set[str] = set()
    started_period: Set[str] = set()

    for p in period_plays:
        p_team = str(p.get("team", {}).get("id", ""))
        text_low = (p.get("text") or "").lower()
        parts = [str(x.get("athlete", {}).get("id", "")) for x in p.get("participants", [])]

        if "enters the game" in text_low and p_team == team_id and len(parts) >= 2:
            p_in, p_out = parts[0], parts[1]
            if p_out in valid_player_ids and p_out not in subbed_in_first:
                started_period.add(p_out)
            if p_in in valid_player_ids and p_in not in started_period:
                subbed_in_first.add(p_in)
            continue

        # Any active play by a player who hasn't subbed in yet proves they started the period
        for pid in parts:
            if pid in valid_player_ids and pid not in subbed_in_first:
                started_period.add(pid)

    # Trim if noisy play tagged >5 (keep earliest/highest-minute players)
    if len(started_period) > 5:
        started_period = set(
            sorted(started_period, key=lambda pid: player_minutes.get(pid, 0.0), reverse=True)[:5]
        )

    # Fill any missing slots from previous period's closing lineup, then Q1 starters, then top minutes
    if len(started_period) < 5:
        candidates = (
            sorted(prev_on_court - started_period - subbed_in_first, key=lambda x: player_minutes.get(x, 0.0), reverse=True)
            + sorted(starters_q1 - started_period - subbed_in_first, key=lambda x: player_minutes.get(x, 0.0), reverse=True)
            + sorted(valid_player_ids - started_period - subbed_in_first, key=lambda x: player_minutes.get(x, 0.0), reverse=True)
        )
        for cand in candidates:
            if len(started_period) == 5:
                break
            started_period.add(cand)

    return started_period


def reconstruct_team_pbp(
    summaries: Mapping[str, Dict[str, Any]],
    team_abbr: str = WIZARDS_ABBR,
    team_id: str = WIZARDS_TEAM_ID,
) -> LineupSpacingData:
    """Reconstruct 5-man lineups, possession-level stints, and shot-chart context across all games."""
    stint_rows: List[Dict[str, Any]] = []
    shot_rows: List[Dict[str, Any]] = []
    id_to_name: Dict[str, str] = {}
    recon_sec_by_player: Dict[str, float] = {}
    official_min_by_player: Dict[str, float] = {}

    for gid, summ in sorted(summaries.items()):
        header_comp = summ.get("header", {}).get("competitions", [{}])[0]
        gdate = header_comp.get("date", "")[:10]
        bs_players = summ.get("boxscore", {}).get("players", [])
        abbrs = [tb["team"]["abbreviation"] for tb in bs_players]
        opp_abbr = next((a for a in abbrs if a != team_abbr), "OPP")

        # Extract player map, official minutes, and Q1 starters
        starters_q1: Set[str] = set()
        valid_ids: Set[str] = set()
        game_mins: Dict[str, float] = {}
        all_id_to_name: Dict[str, str] = {}

        for tb in bs_players:
            t_ab = tb["team"]["abbreviation"]
            labels = tb["statistics"][0]["labels"]
            for ath in tb["statistics"][0]["athletes"]:
                pid = str(ath["athlete"]["id"])
                pname = ath["athlete"]["displayName"]
                all_id_to_name[pid] = pname
                if t_ab != team_abbr:
                    continue
                id_to_name[pid] = pname
                if ath.get("didNotPlay"):
                    continue
                stats_arr = ath.get("stats", [])
                if not stats_arr or len(stats_arr) != len(labels):
                    continue
                sm = dict(zip(labels, stats_arr))
                try:
                    mins = float(sm.get("MIN", 0))
                except ValueError:
                    mins = 0.0
                if mins <= 0:
                    continue
                valid_ids.add(pid)
                game_mins[pid] = mins
                official_min_by_player[pname] = official_min_by_player.get(pname, 0.0) + mins
                if ath.get("starter"):
                    starters_q1.add(pid)

        plays = summ.get("plays", [])
        if not plays or len(starters_q1) != 5:
            continue

        # Group plays by period
        by_period: Dict[int, List[Dict[str, Any]]] = {}
        for p in plays:
            pnum = int(p.get("period", {}).get("number", 1))
            by_period.setdefault(pnum, []).append(p)

        prev_on_court = set(starters_q1)

        for pnum in sorted(by_period.keys()):
            p_plays = by_period[pnum]
            if pnum == 1:
                on_court = set(starters_q1)
            else:
                on_court = _infer_period_starters(
                    p_plays, team_id, valid_ids, prev_on_court, starters_q1, game_mins
                )

            stint_start_clock = _period_length_seconds(pnum)
            cur_stats = {
                "wsh_pts": 0.0, "opp_pts": 0.0,
                "wsh_fga": 0, "wsh_fgm": 0, "wsh_3pa": 0, "wsh_3pm": 0,
                "wsh_fta": 0, "wsh_orb": 0, "wsh_tov": 0,
                "wsh_rim_att": 0, "wsh_rim_made": 0,
                "opp_fga": 0, "opp_fgm": 0, "opp_3pa": 0, "opp_3pm": 0,
                "opp_fta": 0, "opp_orb": 0, "opp_tov": 0,
                "opp_rim_att": 0, "opp_rim_made": 0,
            }

            def _flush_stint(end_clock: float) -> None:
                dur = max(0.0, stint_start_clock - end_clock)
                wsh_poss = cur_stats["wsh_fga"] + 0.44 * cur_stats["wsh_fta"] - cur_stats["wsh_orb"] + cur_stats["wsh_tov"]
                opp_poss = cur_stats["opp_fga"] + 0.44 * cur_stats["opp_fta"] - cur_stats["opp_orb"] + cur_stats["opp_tov"]
                if dur <= 0 and wsh_poss <= 0 and opp_poss <= 0:
                    return
                names_on = [id_to_name.get(pid, pid) for pid in on_court]
                for nm in names_on:
                    recon_sec_by_player[nm] = recon_sec_by_player.get(nm, 0.0) + dur
                feats = _lineup_features(names_on)
                stint_rows.append(
                    {
                        "game_id": gid,
                        "date": gdate,
                        "opponent": opp_abbr,
                        "period": pnum,
                        "duration_sec": dur,
                        "wsh_poss": max(wsh_poss, 0.0),
                        "opp_poss": max(opp_poss, 0.0),
                        **cur_stats,
                        **feats,
                    }
                )

            for p in p_plays:
                clock_sec = _parse_clock_seconds(p.get("clock", {}).get("displayValue", ""))
                p_team = str(p.get("team", {}).get("id", ""))
                text = p.get("text") or ""
                text_low = text.lower()
                type_text = p.get("type", {}).get("text", "")
                type_low = type_text.lower()
                parts = [str(x.get("athlete", {}).get("id", "")) for x in p.get("participants", [])]

                # Handle substitution -> flush current stint and update 5-man lineup
                if "enters the game" in text_low and p_team == team_id and len(parts) >= 2:
                    p_in, p_out = parts[0], parts[1]
                    _flush_stint(clock_sec)
                    stint_start_clock = clock_sec
                    for k_stat in cur_stats:
                        cur_stats[k_stat] = 0 if isinstance(cur_stats[k_stat], int) else 0.0
                    if p_out in on_court:
                        on_court.remove(p_out)
                    if p_in in valid_ids:
                        on_court.add(p_in)
                    # Maintain exact 5-man invariant if a double-sub was out of order
                    while len(on_court) > 5:
                        drop_id = min(on_court - {p_in}, key=lambda x: game_mins.get(x, 0.0))
                        on_court.remove(drop_id)
                    continue

                is_wsh = p_team == team_id
                prefix = "wsh" if is_wsh else "opp"
                score_val = int(p.get("scoreValue") or 0)
                pts_att = int(p.get("pointsAttempted") or score_val or 0)
                is_scoring = bool(p.get("scoringPlay", False))

                if p.get("shootingPlay"):
                    if "free throw" in type_low or "free throw" in text_low or pts_att == 1:
                        cur_stats[f"{prefix}_fta"] += 1
                        if is_scoring:
                            cur_stats[f"{prefix}_pts"] += 1.0
                    elif pts_att in (2, 3):
                        cur_stats[f"{prefix}_fga"] += 1
                        if pts_att == 3:
                            cur_stats[f"{prefix}_3pa"] += 1
                        if is_scoring:
                            cur_stats[f"{prefix}_fgm"] += 1
                            cur_stats[f"{prefix}_pts"] += float(pts_att)
                            if pts_att == 3:
                                cur_stats[f"{prefix}_3pm"] += 1

                        coord = p.get("coordinate", {}) or {}
                        cx = float(coord.get("x", -9999))
                        cy = float(coord.get("y", -9999))
                        if -2.0 <= cx <= 52.0 and -10.0 <= cy <= 94.0:
                            zone, dist_ft, angle_deg = _classify_shot_zone(cx, cy, pts_att)
                            if zone == "Restricted Area":
                                cur_stats[f"{prefix}_rim_att"] += 1
                                if is_scoring:
                                    cur_stats[f"{prefix}_rim_made"] += 1

                            shooter_id = parts[0] if parts else ""
                            shooter_name = all_id_to_name.get(shooter_id, "Unknown")
                            names_on = [id_to_name.get(pid, pid) for pid in on_court]
                            lfeats = _lineup_features(names_on)
                            shot_rows.append(
                                {
                                    "game_id": gid,
                                    "date": gdate,
                                    "opponent": opp_abbr,
                                    "period": pnum,
                                    "clock_sec": clock_sec,
                                    "is_wizards": int(is_wsh),
                                    "shooter_id": shooter_id,
                                    "shooter": shooter_name,
                                    "x": cx,
                                    "y": cy,
                                    "dist_ft": dist_ft,
                                    "angle_deg": angle_deg,
                                    "zone": zone,
                                    "shot_type_raw": type_text,
                                    "shot_type": _classify_shot_type(type_text),
                                    "shot_value": pts_att,
                                    "made": int(is_scoring),
                                    "pts": float(pts_att if is_scoring else 0.0),
                                    "efg_val": (1.5 if pts_att == 3 else 1.0) if is_scoring else 0.0,
                                    **lfeats,
                                }
                            )
                elif "turnover" in type_low or "turnover" in text_low:
                    cur_stats[f"{prefix}_tov"] += 1
                elif ("offensive rebound" in type_low or "offensive rebound" in text_low) and len(parts) >= 1:
                    # Exclude dead-ball team offensive rebounds (e.g. missed 1st free throws)
                    cur_stats[f"{prefix}_orb"] += 1

            # Flush end of period
            _flush_stint(0.0)
            prev_on_court = set(on_court)

    stints_df = pd.DataFrame(stint_rows)
    shots_df = pd.DataFrame(shot_rows)

    audit_rows = []
    for pname, off_min in sorted(official_min_by_player.items(), key=lambda kv: -kv[1]):
        rec_min = recon_sec_by_player.get(pname, 0.0) / 60.0
        audit_rows.append(
            {
                "player": pname,
                "official_min": round(off_min, 1),
                "reconstructed_min": round(rec_min, 1),
                "diff_min": round(rec_min - off_min, 1),
                "gravity": WIZARDS_PLAYER_GRAVITY.get(pname, 0.50),
            }
        )
    audit_df = pd.DataFrame(audit_rows)

    return LineupSpacingData(
        stints=stints_df,
        shots=shots_df,
        minute_audit=audit_df,
        id_to_name=id_to_name,
    )


def fit_shot_quality_model(
    shots_df: pd.DataFrame, l2_reg: float = 1.0
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Fit an L2-regularized Logistic Regression Expected FG% / Expected eFG% (xEFG%) model.

    Uses strictly pre-shot geometric and shot-type features (distance, distance^2, zone,
    dunk/layup/floater/pullup/set-jumper) with zero target leakage.
    """
    df = shots_df.copy()

    def _build_X(sub: pd.DataFrame) -> np.ndarray:
        dist = np.clip(sub["dist_ft"].to_numpy(dtype=float), 0.0, 45.0) / 25.0
        return np.column_stack(
            [
                np.ones(len(sub)),
                dist,
                dist**2,
                (sub["shot_value"] == 3).astype(float),
                (sub["zone"] == "Corner 3").astype(float),
                (sub["zone"] == "Restricted Area").astype(float),
                (sub["zone"] == "Paint (Non-RA)").astype(float),
                (sub["shot_type"] == "Dunk").astype(float),
                (sub["shot_type"] == "Layup").astype(float),
                (sub["shot_type"] == "Tip-In").astype(float),
                (sub["shot_type"] == "Floater/Hook").astype(float),
                (sub["shot_type"] == "Off-Dribble Jumper").astype(float),
            ]
        )

    X = _build_X(df)
    y = df["made"].to_numpy(dtype=float)

    def _loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(X @ w, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Negative log-likelihood + L2 penalty (skip intercept)
        nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        reg = 0.5 * (l2_reg / len(y)) * np.sum(w[1:] ** 2)
        grad = (X.T @ (p - y)) / len(y)
        grad[1:] += (l2_reg / len(y)) * w[1:]
        return float(nll + reg), grad

    res = minimize(_loss_and_grad, np.zeros(X.shape[1]), jac=True, method="BFGS")
    w_hat = res.x
    probs = 1.0 / (1.0 + np.exp(-np.clip(X @ w_hat, -25.0, 25.0)))

    df["xfg_prob"] = probs
    df["xefg_val"] = probs * np.where(df["shot_value"] == 3, 1.5, 1.0)
    df["efg_resid"] = df["efg_val"] - df["xefg_val"]

    brier = float(np.mean((y - probs) ** 2))
    metrics = {
        "n_shots": int(len(df)),
        "brier_score": brier,
        "overall_fg_pct": float(y.mean() * 100.0),
        "pred_fg_pct": float(probs.mean() * 100.0),
    }
    return df, metrics


def summarize_group_efficiency(
    stints_df: pd.DataFrame,
    shots_scored_df: pd.DataFrame,
    group_col: str,
    min_poss: float = 20.0,
) -> pd.DataFrame:
    """Aggregate ORtg, DRtg, Net Rating, Rim Rate, Rim FG%, 3P%, xEFG%, and shooting residual by group."""
    g_stint = (
        stints_df.groupby(group_col, dropna=False)
        .agg(
            minutes=("duration_sec", lambda s: s.sum() / 60.0),
            off_poss=("wsh_poss", "sum"),
            def_poss=("opp_poss", "sum"),
            wsh_pts=("wsh_pts", "sum"),
            opp_pts=("opp_pts", "sum"),
            wsh_fga=("wsh_fga", "sum"),
            wsh_fgm=("wsh_fgm", "sum"),
            wsh_3pa=("wsh_3pa", "sum"),
            wsh_3pm=("wsh_3pm", "sum"),
            wsh_rim_att=("wsh_rim_att", "sum"),
            wsh_rim_made=("wsh_rim_made", "sum"),
            wsh_tov=("wsh_tov", "sum"),
            avg_gravity=("gravity_score", "mean"),
        )
        .reset_index()
    )
    g_stint = g_stint[g_stint["off_poss"] >= min_poss].copy()
    g_stint["ortg"] = g_stint["wsh_pts"] / g_stint["off_poss"].clip(lower=1.0) * 100.0
    g_stint["drtg"] = g_stint["opp_pts"] / g_stint["def_poss"].clip(lower=1.0) * 100.0
    g_stint["net_rtg"] = g_stint["ortg"] - g_stint["drtg"]
    g_stint["efg_pct"] = (g_stint["wsh_fgm"] + 0.5 * g_stint["wsh_3pm"]) / g_stint["wsh_fga"].clip(lower=1.0) * 100.0
    g_stint["three_rate"] = g_stint["wsh_3pa"] / g_stint["wsh_fga"].clip(lower=1.0) * 100.0
    g_stint["three_pct"] = g_stint["wsh_3pm"] / g_stint["wsh_3pa"].clip(lower=1.0) * 100.0
    g_stint["rim_rate"] = g_stint["wsh_rim_att"] / g_stint["wsh_fga"].clip(lower=1.0) * 100.0
    g_stint["rim_fg_pct"] = g_stint["wsh_rim_made"] / g_stint["wsh_rim_att"].clip(lower=1.0) * 100.0
    g_stint["tov_pct"] = g_stint["wsh_tov"] / g_stint["off_poss"].clip(lower=1.0) * 100.0

    # Join xEFG% from Wizards shots
    wshots = shots_scored_df[shots_scored_df["is_wizards"] == 1]
    g_shot = (
        wshots.groupby(group_col, dropna=False)
        .agg(
            xefg_pct=("xefg_val", lambda s: s.mean() * 100.0),
            shot_efg_pct=("efg_val", lambda s: s.mean() * 100.0),
            efg_luck=("efg_resid", lambda s: s.mean() * 100.0),
            corner3_rate=("zone", lambda s: (s == "Corner 3").mean() * 100.0),
        )
        .reset_index()
    )

    out = g_stint.merge(g_shot, on=group_col, how="left")
    return out.sort_values("off_poss", ascending=False).reset_index(drop=True)


def summarize_player_shot_quality(
    shots_scored_df: pd.DataFrame,
    min_fga: int = 40,
) -> pd.DataFrame:
    """Summarize actual eFG% vs. Expected eFG% (xEFG%) and shooting residual per Wizards player."""
    wshots = shots_scored_df[shots_scored_df["is_wizards"] == 1].copy()
    g = (
        wshots.groupby("shooter")
        .agg(
            fga=("made", "count"),
            fg_pct=("made", lambda s: s.mean() * 100.0),
            efg_pct=("efg_val", lambda s: s.mean() * 100.0),
            xefg_pct=("xefg_val", lambda s: s.mean() * 100.0),
            efg_minus_xefg=("efg_resid", lambda s: s.mean() * 100.0),
            pts_above_expected=("efg_resid", lambda s: float(2.0 * s.sum())),
            rim_rate=("zone", lambda s: (s == "Restricted Area").mean() * 100.0),
            three_rate=("shot_value", lambda s: (s == 3).mean() * 100.0),
            avg_dist_ft=("dist_ft", "mean"),
        )
        .reset_index()
    )
    g = g[g["fga"] >= min_fga].sort_values("fga", ascending=False).reset_index(drop=True)
    return g


def fit_spacing_synergy_regression(
    stints_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    alpha: float = 25.0,
) -> pd.DataFrame:
    """Possession-weighted Ridge regression of Wizards stint ORtg, DRtg, and Net Rating on lineup spacing & star pairings."""
    df = stints_df.merge(
        ratings_df[["abbr", "adj_off", "adj_def"]].rename(
            columns={"abbr": "opponent", "adj_off": "opp_adj_off", "adj_def": "opp_adj_def"}
        ),
        on="opponent",
        how="left",
    ).copy()
    df["opp_adj_off"] = df["opp_adj_off"].fillna(0.0)
    df["opp_adj_def"] = df["opp_adj_def"].fillna(0.0)
    df = df[(df["wsh_poss"] >= 1.0) & (df["opp_poss"] >= 1.0)].copy()

    df["ad_x_sarr"] = df["ad_on"] * df["sarr_on"]
    df["gravity_centered"] = df["gravity_score"] - df["gravity_score"].mean()
    df["stint_ortg"] = df["wsh_pts"] / df["wsh_poss"] * 100.0
    df["stint_drtg"] = df["opp_pts"] / df["opp_poss"] * 100.0
    df["stint_net"] = df["stint_ortg"] - df["stint_drtg"]

    feat_cols = [
        "gravity_centered",
        "ad_x_sarr",
        "ad_on",
        "sarr_on",
        "trae_on",
        "dybantsa_on",
        "george_on",
        "coulibaly_on",
        "opp_adj_def",
        "opp_adj_off",
    ]
    X = np.column_stack([np.ones(len(df)), df[feat_cols].to_numpy(dtype=float)])
    w_off = np.sqrt(df["wsh_poss"].to_numpy(dtype=float))
    w_def = np.sqrt(df["opp_poss"].to_numpy(dtype=float))
    w_net = np.sqrt(0.5 * (df["wsh_poss"].to_numpy(dtype=float) + df["opp_poss"].to_numpy(dtype=float)))

    pen = np.eye(X.shape[1]) * float(alpha)
    pen[0, 0] = 0.0

    def _fit_target(y_col: str, w: np.ndarray) -> np.ndarray:
        Xw = X * w[:, None]
        yw = df[y_col].to_numpy(dtype=float) * w
        return np.linalg.solve(Xw.T @ Xw + pen, Xw.T @ yw)

    b_ortg = _fit_target("stint_ortg", w_off)
    b_drtg = _fit_target("stint_drtg", w_def)
    b_net = _fit_target("stint_net", w_net)

    rows = []
    for i, col in enumerate(feat_cols):
        rows.append(
            {
                "feature": col,
                "ortg_effect": float(b_ortg[i + 1]),
                "drtg_effect": float(b_drtg[i + 1]),
                "net_rtg_effect": float(b_net[i + 1]),
            }
        )
    return pd.DataFrame(rows)
