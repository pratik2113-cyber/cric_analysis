"""
data_cleaner.py
===============
Cleans and pre-processes IPL datasets.
Handles missing values, duplicates, outliers, and prepares
analysis-ready DataFrames.

Fix history
-----------
v1.1 – Fixed df.get("type", "") in clean_matches() — same AttributeError as
        data_loader.py (scalar 0 / empty string has no .astype()).  All column
        accesses now guarded with `if col in df.columns` checks.
      – Guarded 'result', 'win_by_runs', 'win_by_wickets' access in clean_matches.
      – Guarded 'batsman_runs' and 'player_dismissed' access in clean_deliveries.
"""

import warnings
import pandas as pd
import numpy as np


def clean_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the matches DataFrame:
    - Drop duplicates
    - Fill missing winner (tied/no-result matches)
    - Derive is_close_match, match_type columns

    All column accesses are guarded so the function works across
    different Kaggle IPL dataset versions.
    """
    df = df.copy()
    df = df.drop_duplicates(subset=["id"] if "id" in df.columns else None)

    # ── No-result flag ───────────────────────────────────────────────────────
    # Guard: some older dataset versions omit the 'result' column entirely.
    if "result" in df.columns:
        df["no_result"] = (
            df["result"].astype(str).str.lower().isin(["no result", "tie"])
        ).astype(int)
    else:
        df["no_result"] = 0

    # ── Win margin columns ───────────────────────────────────────────────────
    # Use safe accessor so we don't crash on datasets that lack these columns.
    for col in ["win_by_runs", "win_by_wickets"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    # ── Close match flag: won by ≤10 runs OR ≤2 wickets ─────────────────────
    df["is_close_match"] = (
        ((df["win_by_runs"] > 0) & (df["win_by_runs"] <= 10)) |
        ((df["win_by_wickets"] > 0) & (df["win_by_wickets"] <= 2))
    ).astype(int)

    # ── Playoff / knockout flag ──────────────────────────────────────────────
    # FIX: df.get("type", "") returns a scalar "" when the column is absent,
    # making .astype(str) produce the string '""', not a Series → AttributeError.
    # Correct approach: check column membership first.
    if "type" in df.columns:
        df["is_playoff"] = (
            df["type"]
            .astype(str)
            .str.contains("final|semi|qualifier|eliminator", case=False, na=False)
        ).astype(int)
    else:
        # 'type' column absent — default to 0 (no playoff distinction)
        df["is_playoff"] = 0

    return df


def clean_deliveries(df: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the deliveries DataFrame:
    - Merge season info from matches when absent
    - Clip batsman_runs to valid cricket range [0, 6]
    - Fill missing text columns with empty string

    All column accesses are guarded for cross-version compatibility.
    """
    df = df.copy()

    # ── Merge season from matches ─────────────────────────────────────────────
    if "season" not in df.columns and "id" in matches.columns:
        season_map = matches.set_index("id")["season"].to_dict()
        df["season"] = df["match_id"].map(season_map)

    # ── Clip batsman_runs to [0, 6] ───────────────────────────────────────────
    # Guard: column may be absent in malformed datasets.
    if "batsman_runs" in df.columns:
        df["batsman_runs"] = pd.to_numeric(
            df["batsman_runs"], errors="coerce"
        ).fillna(0).clip(0, 6)
    else:
        warnings.warn(
            "clean_deliveries: 'batsman_runs' column missing — "
            "batting analytics will be zeroed.",
            stacklevel=2,
        )
        df["batsman_runs"] = 0

    # ── Fill missing text columns ─────────────────────────────────────────────
    # Use empty string (not NaN) so string operations don't raise on None.
    for col in ["player_dismissed", "dismissal_kind", "fielder"]:
        if col in df.columns:
            df[col] = df[col].fillna("")

    return df


def get_legal_deliveries(df: pd.DataFrame) -> pd.DataFrame:
    """Return only legal deliveries (no wides, no no-balls)."""
    return df[(df["is_wide"] == 0) & (df["is_noball"] == 0)].copy()


def filter_by_season(df: pd.DataFrame, seasons: list[int]) -> pd.DataFrame:
    """Filter a DataFrame to specified seasons."""
    if not seasons:
        return df
    return df[df["season"].isin(seasons)].copy()


def filter_by_team(
    df: pd.DataFrame,
    teams: list[str],
    col: str = "batting_team",
) -> pd.DataFrame:
    """Filter deliveries by batting or bowling team."""
    if not teams:
        return df
    return df[df[col].isin(teams)].copy()


def aggregate_match_deliveries(
    deliveries: pd.DataFrame, matches: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge deliveries with matches metadata.
    Returns a single enriched deliveries DataFrame.
    """
    match_cols = [
        c for c in ["id", "season", "venue", "city", "winner",
                    "toss_winner", "toss_decision", "no_result", "is_close_match"]
        if c in matches.columns
    ]
    meta = matches[match_cols].rename(columns={"id": "match_id"})
    return deliveries.merge(meta, on="match_id", how="left")
