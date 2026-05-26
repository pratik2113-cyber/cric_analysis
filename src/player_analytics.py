"""
player_analytics.py
===================
Batsman and bowler analysis functions.
Each function returns a clean DataFrame suitable for visualization.
"""

import pandas as pd
import numpy as np
from .utils import strike_rate, economy_rate, safe_divide, normalize, percentile_rank


# ═══════════════════════════════════════════════════════════════════════════════
#  BATSMAN ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════

def batsman_career_stats(deliveries: pd.DataFrame, min_innings: int = 15) -> pd.DataFrame:
    """
    Full career batting stats per player:
    runs, innings, avg, SR, 50s, 100s, boundary%, dot%
    """
    legal = deliveries[deliveries["is_legal"] == 1]

    per_innings = (
        legal.groupby(["batsman", "match_id"])["batsman_runs"]
        .sum()
        .reset_index()
        .rename(columns={"batsman_runs": "innings_runs"})
    )

    # Innings where player was dismissed
    dismissed_innings = (
        deliveries[deliveries["is_wicket"] == 1]
        .groupby(["player_dismissed", "match_id"])
        .size()
        .reset_index(name="dismissed")
        .rename(columns={"player_dismissed": "batsman"})
    )
    per_innings = per_innings.merge(
        dismissed_innings, on=["batsman", "match_id"], how="left"
    )
    per_innings["dismissed"] = per_innings["dismissed"].fillna(0)

    innings_count = per_innings.groupby("batsman")["match_id"].count()
    qualified = innings_count[innings_count >= min_innings].index

    stats = (
        legal[legal["batsman"].isin(qualified)]
        .groupby("batsman")
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            dots=("is_dot", "sum"),
        )
        .reset_index()
    )

    # Innings summary
    innings_summary = (
        per_innings[per_innings["batsman"].isin(qualified)]
        .groupby("batsman")
        .agg(
            innings=("match_id", "count"),
            outs=("dismissed", "sum"),
            fifties=("innings_runs", lambda x: (x >= 50).sum()),
            hundreds=("innings_runs", lambda x: (x >= 100).sum()),
            highest=("innings_runs", "max"),
        )
        .reset_index()
    )

    stats = stats.merge(innings_summary, on="batsman", how="left")
    stats["sr"] = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1)
    stats["avg"] = stats.apply(
        lambda r: safe_divide(r["runs"], r["outs"], default=r["runs"]), axis=1
    )
    stats["boundary_pct"] = (stats["fours"] + stats["sixes"]) / stats["balls"] * 100
    stats["dot_pct"] = stats["dots"] / stats["balls"] * 100

    return stats.sort_values("runs", ascending=False).reset_index(drop=True)


def phase_batting_stats(
    deliveries: pd.DataFrame,
    batsman: str | None = None,
) -> pd.DataFrame:
    """
    Phase-wise batting breakdown per player.
    Returns a long-form DataFrame with columns: batsman, phase, runs, sr, boundary_pct
    """
    legal = deliveries[deliveries["is_legal"] == 1].copy()
    if batsman:
        legal = legal[legal["batsman"] == batsman]

    stats = (
        legal.groupby(["batsman", "phase"])
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
        )
        .reset_index()
    )
    stats["sr"] = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1)
    stats["boundary_pct"] = (stats["fours"] + stats["sixes"]) / stats["balls"] * 100
    return stats


def death_over_batsmen(deliveries: pd.DataFrame, min_balls: int = 50) -> pd.DataFrame:
    """
    Batsmen ranked by death-over strike rate (overs 16-20).
    """
    death = deliveries[
        (deliveries["phase"] == "Death (16-20)") & (deliveries["is_legal"] == 1)
    ]
    stats = (
        death.groupby("batsman")
        .agg(
            runs=("batsman_runs", "sum"),
            balls=("batsman_runs", "count"),
            sixes=("is_six", "sum"),
            fours=("is_four", "sum"),
        )
        .reset_index()
    )
    stats = stats[stats["balls"] >= min_balls]
    stats["death_sr"] = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1)
    return stats.sort_values("death_sr", ascending=False).reset_index(drop=True)


def powerplay_batsmen(deliveries: pd.DataFrame, min_balls: int = 50) -> pd.DataFrame:
    """
    Best batsmen in powerplay (overs 1-6).
    """
    pp = deliveries[
        (deliveries["phase"] == "Powerplay (1-6)") & (deliveries["is_legal"] == 1)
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
    stats["pp_sr"] = stats.apply(lambda r: strike_rate(r["runs"], r["balls"]), axis=1)
    stats["boundary_pct"] = (stats["fours"] + stats["sixes"]) / stats["balls"] * 100
    return stats.sort_values("pp_sr", ascending=False).reset_index(drop=True)


def run_scoring_zones(deliveries: pd.DataFrame, batsman: str) -> dict:
    """
    Return run breakdown by over bucket for a specific batsman.
    Used for wagon-wheel style analysis.
    """
    df = deliveries[
        (deliveries["batsman"] == batsman) & (deliveries["is_legal"] == 1)
    ].copy()
    df["over_bucket"] = pd.cut(
        df["over"],
        bins=[-1, 2, 5, 8, 11, 14, 17, 19],
        labels=["1-3", "4-6", "7-9", "10-12", "13-15", "16-18", "19-20"],
    )
    return (
        df.groupby("over_bucket", observed=True)
        .agg(runs=("batsman_runs", "sum"), balls=("batsman_runs", "count"))
        .assign(sr=lambda x: x["runs"] / x["balls"] * 100)
        .to_dict()
    )


def batting_partnerships(deliveries: pd.DataFrame, team: str | None = None) -> pd.DataFrame:
    """
    Top partnerships by runs scored together.
    """
    df = deliveries[deliveries["is_legal"] == 1].copy()
    if team:
        df = df[df["batting_team"] == team]

    df["partnership"] = df.apply(
        lambda r: " & ".join(sorted([str(r["batsman"]), str(r["non_striker"])])), axis=1
    )
    return (
        df.groupby(["partnership", "match_id"])["batsman_runs"]
        .sum()
        .reset_index()
        .groupby("partnership")["batsman_runs"]
        .sum()
        .reset_index()
        .rename(columns={"batsman_runs": "runs"})
        .sort_values("runs", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  BOWLER ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════

def bowler_career_stats(deliveries: pd.DataFrame, min_overs: int = 20) -> pd.DataFrame:
    """
    Full career bowling stats per player.
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    stats = (
        legal.groupby("bowler")
        .agg(
            wickets=("is_wicket", "sum"),
            runs=("total_runs", "sum"),
            balls=("is_legal", "count"),
            dots=("is_dot", "sum"),
            matches=("match_id", "nunique"),
        )
        .reset_index()
    )
    stats["overs"] = stats["balls"] / 6
    stats = stats[stats["overs"] >= min_overs]

    stats["economy"] = stats.apply(
        lambda r: economy_rate(r["runs"], r["overs"]), axis=1
    )
    stats["wicket_interval"] = stats.apply(
        lambda r: safe_divide(r["balls"], r["wickets"], 999), axis=1
    )
    stats["bowling_avg"] = stats.apply(
        lambda r: safe_divide(r["runs"], r["wickets"], 999), axis=1
    )
    stats["dot_pct"] = stats["dots"] / stats["balls"] * 100

    return stats.sort_values("wickets", ascending=False).reset_index(drop=True)


def phase_bowling_stats(deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Phase-wise bowling stats per bowler.
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    stats = (
        legal.groupby(["bowler", "phase"])
        .agg(
            wickets=("is_wicket", "sum"),
            runs=("total_runs", "sum"),
            balls=("is_legal", "count"),
            dots=("is_dot", "sum"),
        )
        .reset_index()
    )
    stats["overs"] = stats["balls"] / 6
    stats["economy"] = stats.apply(
        lambda r: economy_rate(r["runs"], r["overs"]), axis=1
    )
    stats["dot_pct"] = stats["dots"] / stats["balls"] * 100
    return stats


def powerplay_bowlers(deliveries: pd.DataFrame, min_overs: int = 15) -> pd.DataFrame:
    """
    Most economical bowlers in powerplay.
    """
    pp = deliveries[
        (deliveries["phase"] == "Powerplay (1-6)") & (deliveries["is_legal"] == 1)
    ]
    stats = (
        pp.groupby("bowler")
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
    stats["dot_pct"] = stats["dots"] / stats["balls"] * 100
    return stats.sort_values("economy").reset_index(drop=True)


def dot_ball_specialists(deliveries: pd.DataFrame, min_overs: int = 20) -> pd.DataFrame:
    """
    Bowlers ranked by dot ball percentage.
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    stats = (
        legal.groupby("bowler")
        .agg(
            balls=("is_legal", "count"),
            dots=("is_dot", "sum"),
            wickets=("is_wicket", "sum"),
            runs=("total_runs", "sum"),
        )
        .reset_index()
    )
    stats["overs"] = stats["balls"] / 6
    stats = stats[stats["overs"] >= min_overs]
    stats["dot_pct"] = stats["dots"] / stats["balls"] * 100
    stats["economy"] = stats.apply(
        lambda r: economy_rate(r["runs"], r["overs"]), axis=1
    )
    return stats.sort_values("dot_pct", ascending=False).reset_index(drop=True)


def wicket_type_breakdown(deliveries: pd.DataFrame) -> pd.DataFrame:
    """
    Breakdown of dismissal types across all matches.
    """
    dismissed = deliveries[deliveries["is_wicket"] == 1]
    return (
        dismissed.groupby("dismissal_kind")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )


def season_wicket_leaders(deliveries: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Top wicket takers per season (Purple Cap race).
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    return (
        legal.groupby(["season", "bowler"])["is_wicket"]
        .sum()
        .reset_index()
        .rename(columns={"is_wicket": "wickets"})
        .sort_values(["season", "wickets"], ascending=[True, False])
        .groupby("season")
        .head(top_n)
        .reset_index(drop=True)
    )


def season_run_leaders(deliveries: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Top run scorers per season (Orange Cap race).
    """
    legal = deliveries[deliveries["is_legal"] == 1]
    return (
        legal.groupby(["season", "batsman"])["batsman_runs"]
        .sum()
        .reset_index()
        .rename(columns={"batsman_runs": "runs"})
        .sort_values(["season", "runs"], ascending=[True, False])
        .groupby("season")
        .head(top_n)
        .reset_index(drop=True)
    )
