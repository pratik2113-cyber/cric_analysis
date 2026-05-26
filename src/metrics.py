"""
metrics.py
==========
Custom cricket analytics metrics — the analytical core of the project.

Metrics defined:
  - Finisher Index          : Ability to score fast in death overs
  - Clutch Performance Score: How well a player performs in tight matches
  - Aggression Index        : Attack vs. defence balance
  - Bowling Impact Score    : Holistic bowler effectiveness
  - Match Pressure Rating   : Match-level pressure context
  - Consistency Score       : Variance in batting output
  - Powerplay Impact Score  : Batting/bowling impact in PP overs
"""

import numpy as np
import pandas as pd
from .utils import (
    normalize, percentile_rank, safe_divide, strike_rate,
    economy_rate, z_score,
)


# ─── Batsman Metrics ──────────────────────────────────────────────────────────

def finisher_index(deliveries: pd.DataFrame, min_innings: int = 15) -> pd.DataFrame:
    """
    Finisher Index = (Death SR / League Avg Death SR) × (Death Runs / Total Runs × 100)
    
    High score → consistently contributes big in the final overs.
    """
    death = deliveries[deliveries["phase"] == "Death (16-20)"].copy()
    legal = death[death["is_legal"] == 1]

    # Per-player in death overs
    stats = (
        legal.groupby("batsman")
        .agg(
            death_runs=("batsman_runs", "sum"),
            death_balls=("batsman_runs", "count"),
            death_fours=("is_four", "sum"),
            death_sixes=("is_six", "sum"),
        )
        .reset_index()
    )
    stats["death_sr"] = stats.apply(
        lambda r: strike_rate(r["death_runs"], r["death_balls"]), axis=1
    )
    stats = stats[stats["death_balls"] >= min_innings]

    league_avg_sr = stats["death_sr"].mean()

    stats["finisher_index"] = (
        (stats["death_sr"] / league_avg_sr) *
        (stats["death_runs"] / stats["death_runs"].sum() * 1000)
    )
    stats["finisher_index"] = normalize(stats["finisher_index"])
    return stats.sort_values("finisher_index", ascending=False).reset_index(drop=True)


def consistency_score(deliveries: pd.DataFrame, min_innings: int = 20) -> pd.DataFrame:
    """
    Consistency Score = 100 - Coefficient of Variation of runs per innings.
    
    High score → batsman scores similar amounts each game.
    Low score  → very streaky or boom-bust player.
    """
    per_innings = (
        deliveries[deliveries["is_legal"] == 1]
        .groupby(["batsman", "match_id"])["batsman_runs"]
        .sum()
        .reset_index()
    )
    innings_count = per_innings.groupby("batsman")["match_id"].count()
    qualified = innings_count[innings_count >= min_innings].index

    stats = (
        per_innings[per_innings["batsman"].isin(qualified)]
        .groupby("batsman")["batsman_runs"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    stats["cv"] = stats["std"] / stats["mean"].replace(0, np.nan)
    stats["consistency_score"] = 100 - normalize(stats["cv"].fillna(100))
    stats["avg"] = stats["mean"].round(2)
    return stats.sort_values("consistency_score", ascending=False).reset_index(drop=True)


def aggression_index(deliveries: pd.DataFrame, min_balls: int = 100) -> pd.DataFrame:
    """
    Aggression Index = (Boundaries% × 2 + SR/100) / 3
    
    Boundaries% = (4s + 6s) / total legal balls faced
    High AI → player prefers to attack rather than rotate strike.
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    stats = (
        legal.groupby("batsman")
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
        )
        .reset_index()
    )
    stats = stats[stats["balls"] >= min_balls]
    stats["sr"] = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1)
    stats["boundary_pct"] = (stats["fours"] + stats["sixes"]) / stats["balls"] * 100
    stats["aggression_index"] = normalize(
        (stats["boundary_pct"] * 2 + stats["sr"] / 100) / 3
    )
    return stats.sort_values("aggression_index", ascending=False).reset_index(drop=True)


def clutch_performance_score(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    min_innings: int = 10,
) -> pd.DataFrame:
    """
    Clutch Performance Score:
    Average runs scored in matches decided by ≤ 10 runs or ≤ 2 wickets.
    Normalized vs. overall average.
    
    Score > 100 → performs above average in pressure games.
    """
    close = matches[matches.get("is_close_match", pd.Series(0)) == 1]["id"].tolist()
    if not close:
        # Fallback: bottom quartile of win margins
        margins = matches["win_by_runs"][matches["win_by_runs"] > 0]
        threshold = margins.quantile(0.25)
        close = matches[matches["win_by_runs"] <= threshold]["id"].tolist()

    legal = deliveries[deliveries["is_legal"] == 1]

    def avg_runs(df):
        return (
            df.groupby(["batsman", "match_id"])["batsman_runs"]
            .sum()
            .reset_index()
            .groupby("batsman")
            .agg(avg=("batsman_runs", "mean"), n=("batsman_runs", "count"))
        )

    overall = avg_runs(legal)
    clutch = avg_runs(legal[legal["match_id"].isin(close)])

    merged = overall.join(clutch, rsuffix="_clutch", how="inner")
    merged = merged[merged["n"] >= min_innings]
    merged["clutch_score"] = (merged["avg_clutch"] / merged["avg"]) * 100
    merged = merged.rename(columns={"avg": "overall_avg", "avg_clutch": "clutch_avg"})
    merged["overall_avg"] = merged["overall_avg"].round(2)
    merged["clutch_avg"] = merged["clutch_avg"].round(2)
    return merged.sort_values("clutch_score", ascending=False).reset_index()


def powerplay_impact_score_bat(
    deliveries: pd.DataFrame, min_balls: int = 50
) -> pd.DataFrame:
    """
    Powerplay batting impact: SR in PP relative to average + boundary density.
    """
    pp = deliveries[
        (deliveries["phase"] == "Powerplay (1-6)") &
        (deliveries["is_legal"] == 1)
    ]
    stats = (
        pp.groupby("batsman")
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
        )
        .reset_index()
    )
    stats = stats[stats["balls"] >= min_balls]
    avg_sr = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1).mean()
    stats["pp_sr"] = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1)
    stats["boundary_pct"] = (stats["fours"] + stats["sixes"]) / stats["balls"] * 100
    stats["pp_impact"] = normalize(
        (stats["pp_sr"] / avg_sr) * (1 + stats["boundary_pct"] / 100)
    )
    return stats.sort_values("pp_impact", ascending=False).reset_index(drop=True)


# ─── Bowler Metrics ───────────────────────────────────────────────────────────

def bowling_impact_score(deliveries: pd.DataFrame, min_overs: int = 20) -> pd.DataFrame:
    """
    Bowling Impact Score = w × (1/economy) × (dot_pct) × (1/wicket_interval)
    
    Combines wicket taking, economy, and dot ball ability.
    Score normalized to 0–100.
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    stats = (
        legal.groupby("bowler")
        .agg(
            wickets=("is_wicket", "sum"),
            runs_conceded=("total_runs", "sum"),
            balls=("is_legal", "count"),
            dots=("is_dot", "sum"),
        )
        .reset_index()
    )
    stats["overs"] = stats["balls"] / 6
    stats = stats[stats["overs"] >= min_overs]

    stats["economy"] = stats.apply(
        lambda r: economy_rate(r["runs_conceded"], r["overs"]), axis=1
    )
    stats["dot_pct"] = stats["dots"] / stats["balls"] * 100
    stats["wicket_interval"] = stats.apply(
        lambda r: safe_divide(r["balls"], r["wickets"], default=999), axis=1
    )
    stats["bowling_impact"] = normalize(
        stats["wickets"] *
        (1 / stats["economy"].replace(0, 0.01)) *
        (stats["dot_pct"] / 100) *
        (1 / stats["wicket_interval"])
    )
    return stats.sort_values("bowling_impact", ascending=False).reset_index(drop=True)


def death_over_bowling_score(
    deliveries: pd.DataFrame, min_overs: int = 10
) -> pd.DataFrame:
    """
    Death over bowling: economy + wicket rate in overs 16-20.
    """
    death = deliveries[
        (deliveries["phase"] == "Death (16-20)") &
        (deliveries["is_legal"] == 1)
    ]
    stats = (
        death.groupby("bowler")
        .agg(
            wickets=("is_wicket", "sum"),
            runs=("total_runs", "sum"),
            balls=("is_legal", "count"),
            dots=("is_dot", "sum"),
        )
        .reset_index()
    )
    stats["overs"] = stats["balls"] / 6
    stats = stats[stats["overs"] >= min_overs]
    stats["economy"] = stats.apply(
        lambda r: economy_rate(r["runs"], r["overs"]), axis=1
    )
    stats["wicket_rate"] = stats["wickets"] / stats["overs"]
    stats["death_score"] = normalize(
        (stats["wicket_rate"] * 2) - stats["economy"] + (stats["dots"] / stats["balls"] * 10)
    )
    return stats.sort_values("death_score", ascending=False).reset_index(drop=True)


# ─── Match-Level Metrics ──────────────────────────────────────────────────────

def match_pressure_rating(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Match Pressure Rating: composite of close margins and playoff status.
    Scale 0–10.
    """
    df = matches.copy()
    df["margin_score"] = np.where(
        df["win_by_runs"] > 0,
        1 / (df["win_by_runs"] + 1) * 50,
        1 / (df["win_by_wickets"] + 1) * 50,
    )
    df["pressure_rating"] = df["margin_score"]
    if "is_playoff" in df.columns:
        df["pressure_rating"] += df["is_playoff"] * 30
    df["pressure_rating"] = normalize(df["pressure_rating"], 0, 10)
    return df[["id", "season", "team1", "team2", "winner", "pressure_rating"]]
