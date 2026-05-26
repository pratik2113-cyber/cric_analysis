"""
venue_analytics.py
==================
Venue-level analysis:
  - Win % by venue (bat first vs. chase)
  - Average first-innings scores
  - Venue difficulty rating
  - Highest/lowest scoring grounds
  - Pitch nature inference (batting / bowling paradise)
"""

import pandas as pd
import numpy as np
from .utils import safe_divide, normalize


def venue_summary(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Comprehensive per-venue stats: matches played, avg first innings score,
    bat-first win%, chase win%, pitch type label.
    """
    # First innings scores per match
    first_innings = (
        deliveries[deliveries["inning"] == 1]
        .groupby("match_id")["total_runs"]
        .sum()
        .reset_index()
        .rename(columns={"total_runs": "first_innings_score"})
    )

    match_meta = matches[["id", "venue", "winner", "toss_decision", "toss_winner"]].copy()
    match_meta = match_meta.rename(columns={"id": "match_id"})
    merged = match_meta.merge(first_innings, on="match_id", how="left")

    # Derive bat-first team
    merged["bat_first"] = np.where(
        merged["toss_decision"] == "bat",
        merged["toss_winner"],
        np.where(
            merged["toss_winner"] == merged.get("team1", merged["toss_winner"]),
            merged.get("team2", ""),
            merged.get("team1", ""),
        ),
    )
    merged["bat_first_won"] = (merged["winner"] == merged["bat_first"]).astype(int)
    merged["chase_won"] = (merged["winner"] != merged["bat_first"]).astype(int)

    stats = (
        merged.groupby("venue")
        .agg(
            matches=("match_id", "count"),
            avg_first_innings=("first_innings_score", "mean"),
            bat_first_wins=("bat_first_won", "sum"),
            chase_wins=("chase_won", "sum"),
        )
        .reset_index()
    )
    stats = stats[stats["matches"] >= 5]  # Minimum 5 matches per venue
    stats["bat_first_win_pct"] = (
        stats["bat_first_wins"] / stats["matches"] * 100
    ).round(2)
    stats["avg_first_innings"] = stats["avg_first_innings"].round(2)

    # Pitch type: batting paradise if avg > 170, bowling haven if < 145
    stats["pitch_type"] = pd.cut(
        stats["avg_first_innings"],
        bins=[0, 145, 160, 175, 999],
        labels=["Bowler's Paradise", "Balanced", "Batting Friendly", "Batting Paradise"],
    )

    # Venue difficulty: higher score + closer win margins → harder pitch context
    stats["venue_difficulty"] = normalize(
        stats["avg_first_innings"] * (1 - abs(stats["bat_first_win_pct"] - 50) / 100)
    )
    return stats.sort_values("matches", ascending=False).reset_index(drop=True)


def venue_win_percentage_by_team(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Win % per team per venue — used for heatmap.
    """
    records = []
    for _, row in matches[matches["winner"].notna()].iterrows():
        for team in [row["team1"], row["team2"]]:
            records.append({
                "venue": row["venue"],
                "team": team,
                "won": int(row["winner"] == team),
            })

    df = pd.DataFrame(records)
    stats = (
        df.groupby(["venue", "team"])
        .agg(played=("won", "count"), wins=("won", "sum"))
        .reset_index()
    )
    stats["win_pct"] = (stats["wins"] / stats["played"] * 100).round(2)
    # Filter venues with meaningful sample
    venue_counts = stats.groupby("venue")["played"].sum()
    valid_venues = venue_counts[venue_counts >= 15].index
    return stats[stats["venue"].isin(valid_venues)]


def highest_scoring_venues(
    matches: pd.DataFrame, deliveries: pd.DataFrame, top_n: int = 10
) -> pd.DataFrame:
    """
    Top N venues by average total match score (both innings combined).
    """
    match_scores = (
        deliveries.groupby("match_id")["total_runs"]
        .sum()
        .reset_index()
        .rename(columns={"total_runs": "match_total"})
    )
    merged = matches[["id", "venue"]].rename(columns={"id": "match_id"})
    merged = merged.merge(match_scores, on="match_id", how="left")

    stats = (
        merged.groupby("venue")
        .agg(avg_match_score=("match_total", "mean"), matches=("match_id", "count"))
        .reset_index()
    )
    return (
        stats[stats["matches"] >= 5]
        .sort_values("avg_match_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
        .assign(avg_match_score=lambda x: x["avg_match_score"].round(2))
    )


def phase_runs_by_venue(deliveries: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """
    Average runs per phase per venue — shows if venue favors powerplay or death.
    """
    enriched = deliveries.merge(
        matches[["id", "venue"]].rename(columns={"id": "match_id"}),
        on="match_id", how="left"
    )
    return (
        enriched.groupby(["venue", "phase"])["total_runs"]
        .mean()
        .reset_index()
        .rename(columns={"total_runs": "avg_runs_per_ball"})
        .assign(avg_runs_per_ball=lambda x: x["avg_runs_per_ball"].round(3))
    )


def venue_season_trends(matches: pd.DataFrame, deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Average first innings score at each major venue across seasons.
    """
    first_inn = (
        deliveries[deliveries["inning"] == 1]
        .groupby("match_id")["total_runs"]
        .sum()
        .reset_index()
        .rename(columns={"total_runs": "score"})
    )
    meta = matches[["id", "venue", "season"]].rename(columns={"id": "match_id"})
    merged = meta.merge(first_inn, on="match_id", how="left")

    # Keep top 8 venues by match count
    top_venues = (
        merged.groupby("venue")["match_id"]
        .count()
        .nlargest(8)
        .index.tolist()
    )
    return (
        merged[merged["venue"].isin(top_venues)]
        .groupby(["venue", "season"])["score"]
        .mean()
        .reset_index()
        .assign(score=lambda x: x["score"].round(2))
    )
