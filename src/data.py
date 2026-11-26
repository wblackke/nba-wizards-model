"""ESPN NBA API data ingestion, local JSON caching, and clean 2026-27 table builders."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_STANDINGS_URL = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
WIZARDS_TEAM_ID = "27"
WIZARDS_ABBR = "WSH"
SEASON_YEAR = 2027  # ESPN labels the 2026-27 season as season=2027

EAST_ABBRS = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND",
    "MIA", "MIL", "NY", "ORL", "PHI", "TOR", "WSH",
}
WEST_ABBRS = {
    "DAL", "DEN", "GS", "HOU", "LAC", "LAL", "MEM", "MIN",
    "NO", "OKC", "PHX", "POR", "SA", "SAC", "UTAH",
}


def _fetch_json(url: str, cache_file: Path, refresh: bool = False, timeout: int = 20) -> Dict[str, Any]:
    """Fetch JSON from ESPN with local disk caching."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))

    resp = requests.get(
        url,
        headers={"User-Agent": "nba-wizards-model/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    cache_file.write_text(json.dumps(data), encoding="utf-8")
    return data


def fetch_teams(data_dir: Path | str = "data", refresh: bool = False) -> pd.DataFrame:
    """Fetch all 30 NBA teams (ID, abbreviation, display name, conference)."""
    raw = _fetch_json(
        f"{ESPN_BASE}/teams?limit=50",
        Path(data_dir) / "raw" / "teams.json",
        refresh=refresh,
    )
    teams_list = raw["sports"][0]["leagues"][0]["teams"]
    rows = []
    for entry in teams_list:
        t = entry["team"]
        abbr = t["abbreviation"]
        conf = "East" if abbr in EAST_ABBRS else "West"
        rows.append(
            {
                "team_id": str(t["id"]),
                "abbr": abbr,
                "name": t["displayName"],
                "short_name": t["shortDisplayName"],
                "conference": conf,
            }
        )
    return pd.DataFrame(rows).sort_values("abbr").reset_index(drop=True)


def fetch_all_schedules(
    teams_df: pd.DataFrame,
    data_dir: Path | str = "data",
    season: int = SEASON_YEAR,
    refresh: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Fetch all 30 teams' regular-season schedules and return deduplicated NBA game table."""
    raw_dir = Path(data_dir) / "raw" / "schedules"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _get_one(tid: str) -> Dict[str, Any]:
        url = f"{ESPN_BASE}/teams/{tid}/schedule?season={season}&seasontype=2"
        return _fetch_json(url, raw_dir / f"team_{tid}.json", refresh=refresh)

    schedules: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_get_one, tid): tid for tid in teams_df["team_id"]}
        for fut in as_completed(futs):
            tid = futs[fut]
            schedules[tid] = fut.result()

    games_by_id: Dict[str, Dict[str, Any]] = {}
    for _, payload in schedules.items():
        for ev in payload.get("events", []):
            gid = str(ev["id"])
            if gid in games_by_id:
                continue
            comp = ev["competitions"][0]
            # Filter strictly to regular season (type 2)
            stype = ev.get("seasonType", {}).get("type", 2)
            if stype != 2:
                continue
            competitors = comp.get("competitors", [])
            if len(competitors) != 2:
                continue
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if home is None or away is None:
                continue

            completed = bool(comp["status"]["type"].get("completed", False))
            h_score = home.get("score")
            a_score = away.get("score")
            if isinstance(h_score, dict):
                h_score = h_score.get("value")
            if isinstance(a_score, dict):
                a_score = a_score.get("value")

            games_by_id[gid] = {
                "game_id": gid,
                "date": pd.Timestamp(ev["date"]).tz_convert("US/Eastern").strftime("%Y-%m-%d"),
                "datetime_utc": ev["date"],
                "completed": completed,
                "home_id": str(home["team"]["id"]),
                "home_abbr": home["team"]["abbreviation"],
                "away_id": str(away["team"]["id"]),
                "away_abbr": away["team"]["abbreviation"],
                "home_score": float(h_score) if (completed and h_score is not None) else np.nan,
                "away_score": float(a_score) if (completed and a_score is not None) else np.nan,
                "neutral_site": bool(comp.get("neutralSite", False)),
            }

    games_df = (
        pd.DataFrame(games_by_id.values())
        .sort_values(["date", "game_id"])
        .reset_index(drop=True)
    )
    games_df["home_margin"] = games_df["home_score"] - games_df["away_score"]
    games_df["home_win"] = np.where(
        games_df["completed"],
        (games_df["home_score"] > games_df["away_score"]).astype(float),
        np.nan,
    )
    return games_df


def fetch_all_team_statistics(
    teams_df: pd.DataFrame,
    data_dir: Path | str = "data",
    refresh: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Fetch 2026-27 aggregate shooting & box-score team statistics for all 30 NBA teams."""
    raw_dir = Path(data_dir) / "raw" / "team_stats"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _get_one(tid: str) -> Dict[str, Any]:
        url = f"{ESPN_BASE}/teams/{tid}/statistics"
        return _fetch_json(url, raw_dir / f"stats_{tid}.json", refresh=refresh)

    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_get_one, row["team_id"]): row for _, row in teams_df.iterrows()}
        for fut in as_completed(futs):
            meta = futs[fut]
            payload = fut.result()
            stat_map: Dict[str, float] = {}
            cats = payload.get("results", {}).get("stats", {}).get("categories", [])
            for cat in cats:
                for st in cat.get("stats", []):
                    name = st.get("name")
                    val = st.get("value")
                    if name and val is not None:
                        try:
                            stat_map[name] = float(val)
                        except (TypeError, ValueError):
                            pass

            gp = stat_map.get("gamesPlayed", np.nan)
            fgm = stat_map.get("avgFieldGoalsMade", np.nan)
            fga = stat_map.get("avgFieldGoalsAttempted", np.nan)
            tpm = stat_map.get("avgThreePointFieldGoalsMade", np.nan)
            tpa = stat_map.get("avgThreePointFieldGoalsAttempted", np.nan)
            ftm = stat_map.get("avgFreeThrowsMade", np.nan)
            fta = stat_map.get("avgFreeThrowsAttempted", np.nan)
            orb = stat_map.get("avgOffensiveRebounds", np.nan)
            drb = stat_map.get("avgDefensiveRebounds", np.nan)
            tov = stat_map.get("avgTurnovers", np.nan)
            pts = stat_map.get("avgPoints", np.nan)
            ast = stat_map.get("avgAssists", np.nan)

            # Standard NBA possessions estimate per game: FGA + 0.44*FTA - ORB + TOV
            poss = fga + 0.44 * fta - orb + tov
            efg = (fgm + 0.5 * tpm) / fga * 100.0 if fga and fga > 0 else np.nan
            tov_pct = tov / poss * 100.0 if poss and poss > 0 else np.nan
            ftr = ftm / fga * 100.0 if fga and fga > 0 else np.nan
            three_rate = tpa / fga * 100.0 if fga and fga > 0 else np.nan
            three_pct = tpm / tpa * 100.0 if tpa and tpa > 0 else np.nan
            ortg_est = pts / poss * 100.0 if poss and poss > 0 else np.nan

            rows.append(
                {
                    "team_id": meta["team_id"],
                    "abbr": meta["abbr"],
                    "name": meta["name"],
                    "conference": meta["conference"],
                    "gp": gp,
                    "ppg": pts,
                    "fgm": fgm,
                    "fga": fga,
                    "tpm": tpm,
                    "tpa": tpa,
                    "three_pct": three_pct,
                    "three_rate": three_rate,
                    "ftm": ftm,
                    "fta": fta,
                    "orb": orb,
                    "drb": drb,
                    "ast": ast,
                    "tov": tov,
                    "poss_pg": poss,
                    "efg_pct": efg,
                    "tov_pct": tov_pct,
                    "ftr_pct": ftr,
                    "ortg_raw": ortg_est,
                }
            )

    return pd.DataFrame(rows).sort_values("abbr").reset_index(drop=True)


def fetch_team_game_summaries(
    games_df: pd.DataFrame,
    team_abbr: str = WIZARDS_ABBR,
    data_dir: Path | str = "data",
    refresh: bool = False,
    max_workers: int = 6,
) -> Dict[str, Dict[str, Any]]:
    """Fetch & cache full ESPN game summaries (play-by-play + shot coords + boxscores) for a team."""
    team_games = games_df[
        games_df["completed"]
        & ((games_df["home_abbr"] == team_abbr) | (games_df["away_abbr"] == team_abbr))
    ]
    raw_dir = Path(data_dir) / "raw" / "game_summaries"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _get_one(gid: str) -> Dict[str, Any]:
        url = f"{ESPN_BASE}/summary?event={gid}"
        return _fetch_json(url, raw_dir / f"game_{gid}.json", refresh=refresh, timeout=25)

    summaries: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_get_one, gid): gid for gid in team_games["game_id"]}
        for fut in as_completed(futs):
            gid = futs[fut]
            summaries[gid] = fut.result()

    return summaries


def extract_team_player_boxscores(
    summaries: Dict[str, Dict[str, Any]],
    team_abbr: str = WIZARDS_ABBR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract game-by-game player box scores and team/opponent Four Factors from ESPN summaries."""
    player_rows: List[Dict[str, Any]] = []
    team_game_rows: List[Dict[str, Any]] = []

    def _split_made_att(val: str) -> Tuple[float, float]:
        if not val or "-" not in str(val):
            return 0.0, 0.0
        a, b = str(val).split("-", 1)
        return float(a), float(b)

    for gid, summ in sorted(summaries.items()):
        header_comp = summ.get("header", {}).get("competitions", [{}])[0]
        gdate = header_comp.get("date", "")[:10]
        bs_players = summ.get("boxscore", {}).get("players", [])
        bs_teams = summ.get("boxscore", {}).get("teams", [])

        # Identify opponent
        abbrs = [tb["team"]["abbreviation"] for tb in bs_players]
        opp_abbr = next((a for a in abbrs if a != team_abbr), "OPP")

        # Extract player lines for target team
        for tb in bs_players:
            if tb["team"]["abbreviation"] != team_abbr:
                continue
            stat_blk = tb["statistics"][0]
            labels = stat_blk["labels"]
            for ath in stat_blk["athletes"]:
                if ath.get("didNotPlay"):
                    continue
                stats_arr = ath.get("stats", [])
                if not stats_arr or len(stats_arr) != len(labels):
                    continue
                sm = dict(zip(labels, stats_arr))
                fgm, fga = _split_made_att(sm.get("FG", "0-0"))
                tpm, tpa = _split_made_att(sm.get("3PT", "0-0"))
                ftm, fta = _split_made_att(sm.get("FT", "0-0"))
                try:
                    mins = float(sm.get("MIN", 0))
                except ValueError:
                    mins = 0.0
                if mins <= 0:
                    continue
                pm_str = str(sm.get("+/-", "0")).replace("+", "")
                try:
                    pm = float(pm_str)
                except ValueError:
                    pm = 0.0
                player_rows.append(
                    {
                        "game_id": gid,
                        "date": gdate,
                        "opponent": opp_abbr,
                        "player_id": str(ath["athlete"]["id"]),
                        "player": ath["athlete"]["displayName"],
                        "starter": bool(ath.get("starter", False)),
                        "min": mins,
                        "pts": float(sm.get("PTS", 0)),
                        "fgm": fgm,
                        "fga": fga,
                        "tpm": tpm,
                        "tpa": tpa,
                        "ftm": ftm,
                        "fta": fta,
                        "reb": float(sm.get("REB", 0)),
                        "orb": float(sm.get("OREB", 0)),
                        "drb": float(sm.get("DREB", 0)),
                        "ast": float(sm.get("AST", 0)),
                        "tov": float(sm.get("TO", 0)),
                        "stl": float(sm.get("STL", 0)),
                        "blk": float(sm.get("BLK", 0)),
                        "pf": float(sm.get("PF", 0)),
                        "plus_minus": pm,
                    }
                )

        # Team & opponent Four Factors from boxscore.teams
        t_dict: Dict[str, Dict[str, float]] = {}
        for bt in bs_teams:
            ab = bt["team"]["abbreviation"]
            smap = {s["name"]: s.get("displayValue", "0") for s in bt.get("statistics", [])}
            fgm, fga = _split_made_att(smap.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
            tpm, tpa = _split_made_att(smap.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0"))
            ftm, fta = _split_made_att(smap.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
            orb = float(smap.get("offensiveRebounds", 0) or 0)
            drb = float(smap.get("defensiveRebounds", 0) or 0)
            tov = float(smap.get("totalTurnovers", smap.get("turnovers", 0)) or 0)
            pts = 2.0 * (fgm - tpm) + 3.0 * tpm + ftm
            t_dict[ab] = {
                "pts": pts, "fgm": fgm, "fga": fga, "tpm": tpm, "tpa": tpa,
                "ftm": ftm, "fta": fta, "orb": orb, "drb": drb, "tov": tov,
            }

        if team_abbr in t_dict and opp_abbr in t_dict:
            w = t_dict[team_abbr]
            o = t_dict[opp_abbr]
            w_poss = w["fga"] + 0.44 * w["fta"] - w["orb"] + w["tov"]
            o_poss = o["fga"] + 0.44 * o["fta"] - o["orb"] + o["tov"]
            poss = 0.5 * (w_poss + o_poss)
            team_game_rows.append(
                {
                    "game_id": gid,
                    "date": gdate,
                    "opponent": opp_abbr,
                    "pts": w["pts"],
                    "opp_pts": o["pts"],
                    "margin": w["pts"] - o["pts"],
                    "win": int(w["pts"] > o["pts"]),
                    "poss": poss,
                    "ortg": w["pts"] / poss * 100.0,
                    "drtg": o["pts"] / poss * 100.0,
                    "net_rtg": (w["pts"] - o["pts"]) / poss * 100.0,
                    "efg_pct": (w["fgm"] + 0.5 * w["tpm"]) / w["fga"] * 100.0,
                    "tov_pct": w["tov"] / w_poss * 100.0,
                    "orb_pct": w["orb"] / max(w["orb"] + o["drb"], 1.0) * 100.0,
                    "ftr_pct": w["ftm"] / w["fga"] * 100.0,
                    "three_rate": w["tpa"] / w["fga"] * 100.0,
                    "three_pct": w["tpm"] / max(w["tpa"], 1.0) * 100.0,
                    "opp_efg_pct": (o["fgm"] + 0.5 * o["tpm"]) / o["fga"] * 100.0,
                    "opp_tov_pct": o["tov"] / o_poss * 100.0,
                    "opp_orb_pct": o["orb"] / max(o["orb"] + w["drb"], 1.0) * 100.0,
                    "opp_ftr_pct": o["ftm"] / o["fga"] * 100.0,
                    "opp_three_pct": o["tpm"] / max(o["tpa"], 1.0) * 100.0,
                }
            )

    players_df = pd.DataFrame(player_rows)
    team_games_df = pd.DataFrame(team_game_rows).sort_values("date").reset_index(drop=True)
    return players_df, team_games_df


def load_all_nba_data(
    data_dir: Path | str = "data",
    refresh: bool = False,
) -> Dict[str, Any]:
    """Fetch (or load from local cache) all 2026-27 NBA & Washington Wizards datasets."""
    dpath = Path(data_dir)
    teams_df = fetch_teams(dpath, refresh=refresh)
    games_df = fetch_all_schedules(teams_df, dpath, refresh=refresh)
    team_stats_df = fetch_all_team_statistics(teams_df, dpath, refresh=refresh)
    wiz_summaries = fetch_team_game_summaries(
        games_df, team_abbr=WIZARDS_ABBR, data_dir=dpath, refresh=refresh
    )
    wiz_players_df, wiz_games_df = extract_team_player_boxscores(
        wiz_summaries, team_abbr=WIZARDS_ABBR
    )

    proc = dpath / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    games_df.to_csv(proc / "nba_games_2026_27.csv", index=False)
    team_stats_df.to_csv(proc / "nba_team_stats_2026_27.csv", index=False)
    wiz_games_df.to_csv(proc / "wizards_four_factors_2026_27.csv", index=False)
    wiz_players_df.to_csv(proc / "wizards_player_games_2026_27.csv", index=False)

    return {
        "teams": teams_df,
        "games": games_df,
        "team_stats": team_stats_df,
        "wizards_summaries": wiz_summaries,
        "wizards_players": wiz_players_df,
        "wizards_games": wiz_games_df,
    }
