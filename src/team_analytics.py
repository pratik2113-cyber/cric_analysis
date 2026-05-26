"""
team_analytics.py
=================
Team-level analytics:
  - Win percentages by season
  - Toss impact analysis
  - Chasing vs defending success rates
  - Head-to-head records
  - Team momentum trends
  - Home ground advantage
  - Best batting lineup
"""

import pandas as pd
import numpy as np
from .utils import safe_divide, normalize


def team_win_percentage(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Win percentage per team across all seasons.
    Returns: team, matches_played, wins, win_pct
    """
    # Count matches played (team1 + team2)
    played = pd.concat(
        [matches["team1"], matches["team2"]]
    ).value_counts().reset_index()
    played.columns = ["team", "played"]

    # Count wins (ignore no-results)
    wins = (
        matches[matches["winner"].notna() & (matches["winner"] != "")]
        .groupby("winner")
        .size()
        .reset_index(name="wins")
        .rename(columns={"winner": "team"})
    )

    df = played.merge(wins, on="team", how="left").fillna(0)
    df["wins"] = df["wins"].astype(int)
    df["win_pct"] = (df["wins"] / df["played"] * 100).round(2)
    return df.sort_values("win_pct", ascending=False).reset_index(drop=True)


def team_season_performance(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Win count per team per season — used for momentum trend charts.
    """
    records = []
    for _, row in matches.iterrows():
        for team in [row["team1"], row["team2"]]:
            won = 1 if row.get("winner") == team else 0
            records.append({"season": row["season"], "team": team, "won": won})

    df = pd.DataFrame(records)
    return (
        df.groupby(["season", "team"])
        .agg(played=("won", "count"), wins=("won", "sum"))
        .reset_index()
        .assign(win_pct=lambda x: (x["wins"] / x["played"] * 100).round(2))
    )


def toss_impact_analysis(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Analyzes how toss outcome affects match result.
    Returns: toss_decision, toss_winner_won%, matches
    """
    df = matches[matches["winner"].notna()].copy()
    df["toss_won_match"] = (df["toss_winner"] == df["winner"]).astype(int)

    summary = (
        df.groupby("toss_decision")
        .agg(
            matches=("toss_won_match", "count"),
            toss_winner_won=("toss_won_match", "sum"),
        )
        .reset_index()
    )
    summary["win_pct"] = (summary["toss_winner_won"] / summary["matches"] * 100).round(2)

    # Per-team breakdown
    team_toss = (
        df.groupby(["toss_winner", "toss_decision"])
        .agg(
            toss_matches=("toss_won_match", "count"),
            wins=("toss_won_match", "sum"),
        )
        .reset_index()
        .assign(toss_win_pct=lambda x: (x["wins"] / x["toss_matches"] * 100).round(2))
    )
    return summary, team_toss


def chasing_vs_defending(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Win rate when chasing vs defending per team.
    """
    df = matches[matches["winner"].notna()].copy()

    records = []
    for _, row in df.iterrows():
        if pd.isna(row.get("toss_decision")):
            continue
        # Team that batted first = defending
        if row["toss_decision"] == "bat":
            defender = row["toss_winner"]
            chaser = row["team2"] if row["toss_winner"] == row["team1"] else row["team1"]
        else:
            chaser = row["toss_winner"]
            defender = row["team2"] if row["toss_winner"] == row["team1"] else row["team1"]

        records.append({
            "team": defender,
            "role": "Defending",
            "won": int(row["winner"] == defender),
        })
        records.append({
            "team": chaser,
            "role": "Chasing",
            "won": int(row["winner"] == chaser),
        })

    df_roles = pd.DataFrame(records)
    return (
        df_roles.groupby(["team", "role"])
        .agg(matches=("won", "count"), wins=("won", "sum"))
        .reset_index()
        .assign(win_pct=lambda x: (x["wins"] / x["matches"] * 100).round(2))
    )


def head_to_head(matches: pd.DataFrame, team1: str, team2: str) -> dict:
    """
    Head-to-head record between two teams.
    """
    mask = (
        ((matches["team1"] == team1) & (matches["team2"] == team2)) |
        ((matches["team1"] == team2) & (matches["team2"] == team1))
    )
    h2h = matches[mask & matches["winner"].notna()]
    total = len(h2h)
    t1_wins = (h2h["winner"] == team1).sum()
    t2_wins = (h2h["winner"] == team2).sum()
    return {
        "total_matches": total,
        f"{team1}_wins": int(t1_wins),
        f"{team2}_wins": int(t2_wins),
        "no_result": total - t1_wins - t2_wins,
        "last_5": h2h.tail(5)[["season", "venue", "winner"]].to_dict("records"),
    }


def home_ground_advantage(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Estimated home-ground advantage per team.
    Approximates home city from venue name.
    """
    # Map teams to home cities (approximate)
    HOME_CITIES = {
        "Mumbai Indians": ["mumbai", "wankhede"],
        "Chennai Super Kings": ["chennai", "chepauk", "ma chidambaram"],
        "Royal Challengers Bangalore": ["bangalore", "bengaluru", "chinnaswamy"],
        "Royal Challengers Bengaluru": ["bangalore", "bengaluru", "chinnaswamy"],
        "Kolkata Knight Riders": ["kolkata", "eden gardens"],
        "Delhi Capitals": ["delhi", "feroz shah kotla", "arun jaitley"],
        "Sunrisers Hyderabad": ["hyderabad", "rajiv gandhi"],
        "Punjab Kings": ["mohali", "punjab", "pca"],
        "Kings XI Punjab": ["mohali", "punjab", "pca"],
        "Rajasthan Royals": ["jaipur", "rajasthan", "sawai"],
    }

    results = []
    for team, keywords in HOME_CITIES.items():
        pattern = "|".join(keywords)
        home_matches = matches[
            matches["venue"].str.lower().str.contains(pattern, na=False) &
            ((matches["team1"] == team) | (matches["team2"] == team))
        ]
        away_matches = matches[
            ~matches["venue"].str.lower().str.contains(pattern, na=False) &
            ((matches["team1"] == team) | (matches["team2"] == team))
        ]
        if len(home_matches) == 0 and len(away_matches) == 0:
            continue

        home_wins = (home_matches["winner"] == team).sum()
        away_wins = (away_matches["winner"] == team).sum()
        home_pct = safe_divide(home_wins, len(home_matches)) * 100
        away_pct = safe_divide(away_wins, len(away_matches)) * 100

        results.append({
            "team": team,
            "home_matches": len(home_matches),
            "home_wins": int(home_wins),
            "home_win_pct": round(home_pct, 2),
            "away_matches": len(away_matches),
            "away_wins": int(away_wins),
            "away_win_pct": round(away_pct, 2),
            "home_advantage": round(home_pct - away_pct, 2),
        })

    return pd.DataFrame(results).sort_values("home_advantage", ascending=False)


def team_batting_lineup(deliveries: pd.DataFrame, team: str) -> pd.DataFrame:
    """
    Analyze the batting lineup order for a team — who bats where.
    Returns average batting position per player with run contributions.
    """
    team_bat = deliveries[
        (deliveries["batting_team"] == team) & (deliveries["is_legal"] == 1)
    ].copy()

    # Determine batting position by first appearance over in each match
    first_ball = (
        team_bat.groupby(["match_id", "batsman"])["over"]
        .min()
        .reset_index()
        .rename(columns={"over": "first_over"})
    )
    first_ball["position"] = first_ball.groupby("match_id")["first_over"].rank(method="first")

    pos_avg = (
        first_ball.groupby("batsman")["position"]
        .mean()
        .reset_index()
        .rename(columns={"position": "avg_position"})
    )

    runs = (
        team_bat.groupby("batsman")
        .agg(runs=("batsman_runs", "sum"), balls=("batsman_runs", "count"))
        .reset_index()
    )
    runs["sr"] = (runs["runs"] / runs["balls"] * 100).round(2)

    return (
        pos_avg.merge(runs, on="batsman", how="left")
        .sort_values("avg_position")
        .reset_index(drop=True)
    )


def team_scoring_pattern(deliveries: pd.DataFrame, team: str) -> pd.DataFrame:
    """
    Average runs scored per over bucket for a team.
    Great for understanding team's power-hitting windows.
    """
    team_bat = deliveries[
        (deliveries["batting_team"] == team) & (deliveries["inning"] == 1)
    ]
    return (
        team_bat.groupby("over")
        .agg(
            avg_runs=("total_runs", "mean"),
            total_runs=("total_runs", "sum"),
            wickets=("is_wicket", "sum"),
            matches=("match_id", "nunique"),
        )
        .reset_index()
        .assign(
            avg_runs=lambda x: x["avg_runs"].round(2),
            avg_wickets=lambda x: (x["wickets"] / x["matches"]).round(3),
        )
    )


def team_vs_team_matrix(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Build a win-rate matrix for all team vs. team combinations.
    Used for heatmap visualization.
    """
    teams = sorted(
        pd.concat([matches["team1"], matches["team2"]]).dropna().unique()
    )
    matrix = pd.DataFrame(index=teams, columns=teams, dtype=float)

    for t1 in teams:
        for t2 in teams:
            if t1 == t2:
                matrix.loc[t1, t2] = np.nan
                continue
            mask = (
                ((matches["team1"] == t1) & (matches["team2"] == t2)) |
                ((matches["team1"] == t2) & (matches["team2"] == t1))
            )
            h2h = matches[mask & matches["winner"].notna()]
            if len(h2h) == 0:
                matrix.loc[t1, t2] = np.nan
            else:
                matrix.loc[t1, t2] = round((h2h["winner"] == t1).sum() / len(h2h) * 100, 1)

    return matrix.astype(float)
