"""
advanced_insights.py
====================
Bonus analytical features:
  - Match win prediction (stats-based, no ML library required)
  - Fantasy XI recommendation
  - Player similarity analysis
  - Venue difficulty rating integration
"""

import pandas as pd
import numpy as np
from .utils import normalize, safe_divide, strike_rate, economy_rate
from .metrics import (
    finisher_index, consistency_score, aggression_index,
    bowling_impact_score, powerplay_impact_score_bat,
)


# ─── Win Prediction ───────────────────────────────────────────────────────────

def predict_win_probability(
    deliveries: pd.DataFrame,
    match_id: int,
) -> pd.DataFrame:
    """
    Ball-by-ball win probability using run-rate differential.

    Strategy:
      - Required Run Rate (RRR) vs Current Run Rate (CRR)
      - Wickets in hand factor
      - Momentum: runs in last 3 overs

    Returns a DataFrame with ball index + win_prob for chasing team.
    """
    match_balls = deliveries[deliveries["match_id"] == match_id].copy()
    if match_balls.empty:
        return pd.DataFrame()

    # First innings total
    inn1 = match_balls[match_balls["inning"] == 1]["total_runs"].sum()
    target = inn1 + 1

    # Second innings balls
    inn2 = match_balls[match_balls["inning"] == 2].copy()
    if inn2.empty:
        return pd.DataFrame()

    inn2 = inn2.sort_values(["over", "ball"]).reset_index(drop=True)
    inn2["cumulative_runs"] = inn2["total_runs"].cumsum()
    inn2["wickets_fallen"] = inn2["is_wicket"].cumsum()
    inn2["ball_number"] = np.arange(1, len(inn2) + 1)
    inn2["balls_remaining"] = 120 - inn2["ball_number"]
    inn2["runs_needed"] = (target - inn2["cumulative_runs"]).clip(lower=0)
    inn2["wickets_in_hand"] = 10 - inn2["wickets_fallen"]

    # CRR and RRR
    inn2["crr"] = inn2["cumulative_runs"] / (inn2["ball_number"] / 6).replace(0, 0.01)
    inn2["rrr"] = (inn2["runs_needed"] / (inn2["balls_remaining"] / 6)).replace(
        [np.inf, -np.inf], 36
    )

    # Simple logistic-like probability
    inn2["rate_diff"] = inn2["crr"] - inn2["rrr"]
    inn2["wicket_factor"] = inn2["wickets_in_hand"] / 10

    inn2["win_prob"] = (
        0.5 +
        0.04 * inn2["rate_diff"] +
        0.1 * (inn2["wicket_factor"] - 0.5)
    ).clip(0.02, 0.98)

    return inn2[["ball_number", "over", "cumulative_runs", "wickets_fallen",
                 "runs_needed", "crr", "rrr", "win_prob"]]


def historical_chase_success_rate(
    matches: pd.DataFrame, deliveries: pd.DataFrame
) -> pd.DataFrame:
    """
    Historical success rate of chasing various target ranges.
    """
    # First innings totals
    inn1_scores = (
        deliveries[deliveries["inning"] == 1]
        .groupby("match_id")["total_runs"]
        .sum()
        .reset_index()
        .rename(columns={"total_runs": "target"})
    )

    merged = matches[["id", "winner", "toss_decision", "toss_winner"]].rename(
        columns={"id": "match_id"}
    ).merge(inn1_scores, on="match_id", how="left")

    merged["target_bucket"] = pd.cut(
        merged["target"],
        bins=[0, 130, 150, 165, 180, 200, 999],
        labels=["<130", "130-150", "150-165", "165-180", "180-200", "200+"],
    )
    merged["chase_succeeded"] = (merged["toss_decision"] == "field") & (
        merged["toss_winner"] == merged["winner"]
    )

    return (
        merged.groupby("target_bucket", observed=True)
        .agg(
            matches=("match_id", "count"),
            successful_chases=("chase_succeeded", "sum"),
        )
        .reset_index()
        .assign(
            chase_success_pct=lambda x: (
                x["successful_chases"] / x["matches"] * 100
            ).round(2)
        )
    )


# ─── Fantasy XI ───────────────────────────────────────────────────────────────

def recommend_fantasy_xi(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    season: int | None = None,
    top_n: int = 11,
) -> pd.DataFrame:
    """
    Fantasy XI recommendation based on recent form + role balance.

    Scoring:
      - Batsmen: 0.5×runs + 1.0×SR/10 + 2×fours + 4×sixes
      - Bowlers: 20×wickets + 4×maidens_proxy - economy
      - All-rounders: batting + bowling combined

    Returns top-11 across roles with fantasy points.
    """
    dlv = deliveries.copy()
    if season:
        dlv = dlv[dlv["season"] == season]

    legal = dlv[dlv["is_legal"] == 1]

    # Batting fantasy points
    bat = (
        legal.groupby("batsman")
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            innings=("match_id", "nunique"),
        )
        .reset_index()
    )
    bat["sr"] = bat["runs"] / bat["balls"] * 100
    bat["bat_points"] = (
        bat["runs"] * 0.5 +
        bat["sr"] / 10 +
        bat["fours"] * 2 +
        bat["sixes"] * 4
    )
    bat["bat_points_per_match"] = bat["bat_points"] / bat["innings"].replace(0, 1)

    # Bowling fantasy points
    bowl = (
        legal.groupby("bowler")
        .agg(
            wickets=("is_wicket", "sum"),
            runs_c=("total_runs", "sum"),
            balls=("is_legal", "count"),
            dots=("is_dot", "sum"),
            matches=("match_id", "nunique"),
        )
        .reset_index()
    )
    bowl["overs"] = bowl["balls"] / 6
    bowl["economy"] = bowl["runs_c"] / bowl["overs"].replace(0, 0.01)
    bowl["bowl_points"] = (
        bowl["wickets"] * 20 +
        bowl["dots"] * 0.5 -
        bowl["economy"] * 2
    )
    bowl["bowl_points_per_match"] = bowl["bowl_points"] / bowl["matches"].replace(0, 1)

    # Merge — players with both batting and bowling = all-rounders
    merged = bat.merge(
        bowl[["bowler", "bowl_points_per_match", "wickets", "economy"]],
        left_on="batsman", right_on="bowler", how="outer"
    )
    merged["player"] = merged["batsman"].fillna(merged["bowler"])
    merged["bat_pts"] = merged["bat_points_per_match"].fillna(0)
    merged["bowl_pts"] = merged["bowl_points_per_match"].fillna(0)
    merged["total_fantasy_pts"] = merged["bat_pts"] + merged["bowl_pts"]

    # Role assignment
    def assign_role(row):
        if row["bat_pts"] > 5 and row["bowl_pts"] > 5:
            return "All-rounder"
        elif row["bat_pts"] > row["bowl_pts"]:
            return "Batsman"
        else:
            return "Bowler"

    merged["role"] = merged.apply(assign_role, axis=1)

    # Filter qualified players
    bat_mask = merged["innings"].fillna(0) >= 3
    merged = merged[bat_mask | (merged["bowl_pts"] > 0)]

    return (
        merged[["player", "role", "bat_pts", "bowl_pts", "total_fantasy_pts"]]
        .sort_values("total_fantasy_pts", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
        .round(2)
    )


# ─── Player Similarity ────────────────────────────────────────────────────────

def player_similarity(
    deliveries: pd.DataFrame,
    target_player: str,
    role: str = "batsman",
    top_n: int = 5,
    min_balls: int = 100,
) -> pd.DataFrame:
    """
    Find statistically similar players using Euclidean distance on feature vectors.
    No ML library required — pure numpy math.

    Features for batsmen: avg, SR, boundary%, dot%, phase split
    Features for bowlers: economy, dot%, wicket_interval, death economy
    """
    legal = deliveries[deliveries["is_legal"] == 1]

    if role == "batsman":
        stats = (
            legal.groupby("batsman")
            .agg(
                runs=("batsman_runs", "sum"),
                balls=("batsman_runs", "count"),
                fours=("is_four", "sum"),
                sixes=("is_six", "sum"),
                dots=("is_dot", "sum"),
            )
            .reset_index()
        )
        stats = stats[stats["balls"] >= min_balls]
        stats["sr"] = stats["runs"] / stats["balls"] * 100
        stats["boundary_pct"] = (stats["fours"] + stats["sixes"]) / stats["balls"] * 100
        stats["dot_pct"] = stats["dots"] / stats["balls"] * 100
        features = ["sr", "boundary_pct", "dot_pct"]
        player_col = "batsman"

    else:  # bowler
        stats = (
            legal.groupby("bowler")
            .agg(
                runs=("total_runs", "sum"),
                balls=("is_legal", "count"),
                wickets=("is_wicket", "sum"),
                dots=("is_dot", "sum"),
            )
            .reset_index()
        )
        stats["overs"] = stats["balls"] / 6
        stats = stats[stats["overs"] >= min_balls / 6]
        stats["economy"] = stats["runs"] / stats["overs"]
        stats["dot_pct"] = stats["dots"] / stats["balls"] * 100
        stats["wicket_interval"] = stats["balls"] / stats["wickets"].replace(0, 1)
        features = ["economy", "dot_pct", "wicket_interval"]
        player_col = "bowler"

    if target_player not in stats[player_col].values:
        return pd.DataFrame({"error": [f"Player '{target_player}' not found in dataset"]})

    # Normalize features
    feat_matrix = stats[features].fillna(0)
    feat_normalized = (feat_matrix - feat_matrix.mean()) / feat_matrix.std().replace(0, 1)

    target_idx = stats[stats[player_col] == target_player].index[0]
    target_vec = feat_normalized.loc[target_idx].values

    distances = np.sqrt(((feat_normalized.values - target_vec) ** 2).sum(axis=1))
    stats["similarity_distance"] = distances
    stats["similarity_score"] = normalize(1 / (1 + pd.Series(distances))) * 100

    result = (
        stats[stats[player_col] != target_player]
        .sort_values("similarity_distance")
        .head(top_n)
        [[player_col] + features + ["similarity_score"]]
        .reset_index(drop=True)
    )
    result.columns = [player_col] + features + ["similarity_score"]
    return result.round(2)


# ─── Venue Difficulty ────────────────────────────────────────────────────────

def venue_difficulty_rating(
    matches: pd.DataFrame, deliveries: pd.DataFrame
) -> pd.DataFrame:
    """
    Venue Difficulty Rating (0-100):
    Based on average first innings score, batting SR, and match competitiveness.
    High rating → high-scoring venue (easier to bat).
    Low rating  → bowler-friendly, low scoring, harder for batsmen.
    """
    from .venue_analytics import venue_summary
    summary = venue_summary(matches, deliveries)

    # Invert so high score = easy batting = high rating for batsmen
    summary["batting_friendliness"] = normalize(summary["avg_first_innings"])
    summary["competitiveness"] = 100 - abs(summary["bat_first_win_pct"] - 50) * 2
    summary["venue_difficulty_rating"] = (
        summary["batting_friendliness"] * 0.6 +
        summary["competitiveness"] * 0.4
    ).round(2)

    return summary[["venue", "matches", "avg_first_innings",
                     "bat_first_win_pct", "venue_difficulty_rating", "pitch_type"]]
