"""
data_loader.py
==============
Handles loading and initial validation of IPL datasets.
Supports local CSV files and provides schema validation.

Fix history
-----------
v1.1 – Replaced all unsafe `df.get(col, 0)` calls with `safe_binary_column()`.
        Guards every derived boolean column with `col in df.columns` to prevent
        AttributeError: 'bool' object has no attribute 'astype'.

v1.2 – Added centralized column-alias system (`DELIVERY_COLUMN_ALIASES`,
        `MATCH_COLUMN_ALIASES`, `standardize_columns()`) to handle breaking
        schema changes between Kaggle IPL dataset versions:

        Problem
        ~~~~~~~
        Newer IPL datasets (2022 onward, Kaggle "IPL Complete Dataset") renamed
        several columns:
            batter          → was: batsman
            batting_team    → was: team  (in some older exports)
            bowling_team    → was: bowling_side (in some older exports)

        The `KeyError: 'batsman'` crash occurs because the newer CSV ships
        the column as `batter` but every analytics function downstream uses
        the canonical name `batsman`.

        Fix
        ~~~
        `standardize_columns(df, mapping)` is called as the *first* step of
        both `_standardize_matches()` and `_standardize_deliveries()`, before
        any other processing.  It detects alternative names and renames them to
        the canonical names that the rest of the pipeline expects.  It logs
        every rename to stdout for transparent debugging.
"""

import os
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

# ─── Project root ────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# ─── Required columns (canonical names used throughout the pipeline) ──────────
REQUIRED_MATCH_COLUMNS = [
    "id", "season", "team1", "team2", "toss_winner",
    "toss_decision", "winner", "win_by_runs", "win_by_wickets", "venue",
]

REQUIRED_DELIVERY_COLUMNS = [
    "match_id", "inning", "batting_team", "bowling_team",
    "over", "ball", "batsman", "non_striker", "bowler",
    "batsman_runs", "total_runs",
]

OPTIONAL_DELIVERY_COLUMNS = [
    "wide_runs", "noball_runs", "bye_runs", "legbye_runs",
    "penalty_runs", "extra_runs", "is_super_over",
    "player_dismissed", "dismissal_kind", "fielder",
]

# ─── Column alias maps: alternative_name → canonical_name ────────────────────
#
# Key   = column name as it appears in an older/newer dataset version.
# Value = canonical name used by every downstream analytics function.
#
# HOW TO ADD A NEW MAPPING
# If you encounter a new dataset that uses a different column name, add it here.
# No other file needs to change — standardize_columns() handles the rename.
#
DELIVERY_COLUMN_ALIASES: dict[str, str] = {
    # ── Batsman (renamed in 2022+ Kaggle IPL dataset) ──────────────────────
    "batter":               "batsman",        # NEW name  → canonical
    "striker":              "batsman",        # alternate seen in some exports

    # ── Non-striker ────────────────────────────────────────────────────────
    "non-striker":          "non_striker",    # hyphenated variant

    # ── Teams ──────────────────────────────────────────────────────────────
    "team":                 "batting_team",   # very old exports
    "batting_side":         "batting_team",
    "bowling_side":         "bowling_team",

    # ── Run columns ────────────────────────────────────────────────────────
    "runs_total":           "total_runs",     # some Cricsheet-derived exports
    "runs_off_bat":         "batsman_runs",   # Cricsheet JSON-CSV converter
    "wides":                "wide_runs",
    "noballs":              "noball_runs",
    "byes":                 "bye_runs",
    "legbyes":              "legbye_runs",
    "penalties":            "penalty_runs",
    "extras":               "extra_runs",

    # ── Dismissal columns ──────────────────────────────────────────────────
    "player_dismissed_1":   "player_dismissed",
    "kind":                 "dismissal_kind",  # Cricsheet format

    # ── Match reference ────────────────────────────────────────────────────
    "id":                   "match_id",       # when deliveries.csv uses 'id'
}

MATCH_COLUMN_ALIASES: dict[str, str] = {
    # ── Match identifier variants ─────────────────────────────────────────
    "match_id":             "id",             # some exports flip the name
    "game_id":              "id",

    # ── Result / margin ───────────────────────────────────────────────────
    "runs_won_by":          "win_by_runs",
    "wickets_won_by":       "win_by_wickets",
    "margin":               "win_by_runs",    # ambiguous but common

    # ── Toss ──────────────────────────────────────────────────────────────
    "toss_won_by":          "toss_winner",
    "toss_result":          "toss_decision",

    # ── D/L method ────────────────────────────────────────────────────────
    "duckworth_lewis":      "dl_applied",
    "dl_method":            "dl_applied",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

def load_matches(filepath: str | None = None) -> pd.DataFrame:
    """
    Load the IPL matches dataset.
    Falls back to DATA_DIR/matches.csv if no path is given.
    """
    path = Path(filepath) if filepath else DATA_DIR / "matches.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"matches.csv not found at {path}. "
            "Please place it inside the data/ folder."
        )
    df = pd.read_csv(path)
    _print_column_info("matches", df)
    df = _standardize_matches(df)
    _validate_matches_columns(df)
    return df


def load_deliveries(filepath: str | None = None) -> pd.DataFrame:
    """
    Load the IPL deliveries dataset.
    Falls back to DATA_DIR/deliveries.csv if no path is given.
    """
    path = Path(filepath) if filepath else DATA_DIR / "deliveries.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"deliveries.csv not found at {path}. "
            "Please place it inside the data/ folder."
        )
    df = pd.read_csv(path)
    _print_column_info("deliveries", df)
    df = _standardize_deliveries(df)
    _validate_deliveries_columns(df)
    return df


def load_all(
    matches_path: str | None = None,
    deliveries_path: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both datasets and return as (matches, deliveries) tuple."""
    matches = load_matches(matches_path)
    deliveries = load_deliveries(deliveries_path)
    return matches, deliveries


# ═══════════════════════════════════════════════════════════════════════════════
#  CENTRALIZED COLUMN NORMALIZATION  (v1.2)
# ═══════════════════════════════════════════════════════════════════════════════

def standardize_columns(
    df: pd.DataFrame,
    aliases: dict[str, str],
    dataset_label: str = "",
) -> pd.DataFrame:
    """
    Rename alternative column names to their canonical equivalents.

    This function is the *single entry-point* for cross-version dataset
    compatibility.  Call it **before** any other preprocessing so that the
    rest of the pipeline can always rely on canonical column names.

    Algorithm
    ---------
    1. Lowercase + strip all incoming column names (done before this call
       by _standardize_matches / _standardize_deliveries).
    2. For every (alternative, canonical) pair in `aliases`:
       a. If `alternative` is present AND `canonical` is NOT already present
          → rename and log.
       b. If `alternative` is present AND `canonical` IS already present
          → drop the duplicate alternative column and log a warning.
       c. If `alternative` is absent → skip silently.

    Parameters
    ----------
    df            : Raw DataFrame straight from pd.read_csv().
    aliases       : Dict mapping alternative_name → canonical_name.
    dataset_label : Human-readable label for log messages (e.g. 'deliveries').

    Returns
    -------
    DataFrame with columns renamed to canonical names.
    """
    rename_map: dict[str, str] = {}
    dropped: list[str] = []

    for alt_col, canonical_col in aliases.items():
        if alt_col not in df.columns:
            continue  # This dataset version doesn't have the alternative name

        if canonical_col in df.columns:
            # Both the old AND new name exist → drop the redundant alternative
            df = df.drop(columns=[alt_col])
            dropped.append(f"'{alt_col}' (duplicate of '{canonical_col}' — dropped)")
        else:
            # Only the alternative exists — rename to canonical
            rename_map[alt_col] = canonical_col

    if rename_map:
        df = df.rename(columns=rename_map)
        label = f"[{dataset_label}] " if dataset_label else ""
        print(f"{label}Column aliases resolved:")
        for old, new in rename_map.items():
            print(f"  '{old}' -> '{new}'")

    if dropped:
        label = f"[{dataset_label}] " if dataset_label else ""
        warnings.warn(
            f"{label}Duplicate columns removed during alias resolution: "
            f"{dropped}",
            stacklevel=3,
        )

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  CORE FIX — safe binary column helper
# ═══════════════════════════════════════════════════════════════════════════════

def safe_binary_column(
    df: pd.DataFrame,
    source_col: str,
    target_col: str,
    threshold: float = 0,
) -> None:
    """
    Create a binary (0/1) indicator column in *df* in-place.

    If `source_col` exists  → target_col = (source_col > threshold).astype(int)
    If `source_col` missing → target_col = 0  (entire column filled with zeros)

    WHY THIS EXISTS
    ~~~~~~~~~~~~~~~
    The old pattern `df.get(col, 0)` is a *DataFrame* method that returns
    a **scalar** 0 (Python int) when the column is absent.  The subsequent
    comparison `(0 > 0)` evaluates to plain `False` — a Python bool — which
    has no `.astype()` method, causing:

        AttributeError: 'bool' object has no attribute 'astype'

    This helper avoids that by checking column membership first.

    Parameters
    ----------
    df         : DataFrame to modify in-place.
    source_col : Column to test (e.g. "wide_runs").
    target_col : New binary column to create (e.g. "is_wide").
    threshold  : Values *above* this are treated as True (default 0).
    """
    if source_col in df.columns:
        df[target_col] = (df[source_col] > threshold).astype(int)
    else:
        # Column absent in this dataset version — fill with zeros
        df[target_col] = 0


# ═══════════════════════════════════════════════════════════════════════════════
#  PRIVATE STANDARDIZATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _standardize_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, parse dates, fix dtypes."""
    # ── Step 1: Uniform lowercase column names ───────────────────────────────
    # Must happen FIRST so alias keys can match in lowercase.
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

    # ── Step 2: Resolve dataset-version aliases → canonical names ────────────
    df = standardize_columns(df, MATCH_COLUMN_ALIASES, dataset_label="matches")

    # Parse date — tolerate multiple formats
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

    # Numeric conversions — skip absent columns gracefully
    _coerce_numeric_columns(df, ["win_by_runs", "win_by_wickets", "dl_applied"])

    # Standardize franchise names across seasons
    df = _fix_team_names(df, team_cols=["team1", "team2", "toss_winner", "winner"])

    # Derive numeric season (some datasets use "2007/08" strings)
    if "season" in df.columns:
        df["season"] = (
            df["season"]
            .astype(str)
            .str.extract(r"(\d{4})")[0]
            .pipe(pd.to_numeric, errors="coerce")
            .fillna(0)
            .astype(int)
        )

    return df


def _standardize_deliveries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names and derive all analysis-ready binary columns.

    All derived columns use `safe_binary_column()` so the function works
    correctly even when optional columns (wide_runs, noball_runs, etc.)
    are absent from the loaded CSV.
    """
    # ── 1. Uniform lowercase column names ────────────────────────────────────
    # Must happen FIRST so alias keys can match in lowercase.
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]

    # ── 2. Resolve dataset-version aliases → canonical names ─────────────────
    # This is where 'batter' → 'batsman' (and all other renames) happen.
    # Every downstream function can then safely use the canonical column names.
    df = standardize_columns(df, DELIVERY_COLUMN_ALIASES, dataset_label="deliveries")

    # ── 3. Coerce numeric columns (skip those that don't exist) ──────────────
    _coerce_numeric_columns(df, [
        "inning", "over", "ball",
        "wide_runs", "bye_runs", "legbye_runs",
        "noball_runs", "penalty_runs",
        "batsman_runs", "extra_runs", "total_runs",
        "is_super_over",
    ])

    # ── 3. Normalize franchise names ─────────────────────────────────────────
    df = _fix_team_names(df, team_cols=["batting_team", "bowling_team"])

    # ── 4. Derived delivery-type flags (ALL via safe_binary_column) ──────────

    # Wide / no-ball — most common source of the old AttributeError
    safe_binary_column(df, "wide_runs",  "is_wide")
    safe_binary_column(df, "noball_runs","is_noball")

    # Legal delivery = not a wide AND not a no-ball
    df["is_legal"] = ((df["is_wide"] == 0) & (df["is_noball"] == 0)).astype(int)

    # Dot ball — only meaningful on legal deliveries where batsman scored 0
    if "batsman_runs" in df.columns:
        df["is_dot"] = (
            (df["batsman_runs"] == 0) & (df["is_legal"] == 1)
        ).astype(int)
        df["is_boundary"] = df["batsman_runs"].isin([4, 6]).astype(int)
        df["is_four"]     = (df["batsman_runs"] == 4).astype(int)
        df["is_six"]      = (df["batsman_runs"] == 6).astype(int)
    else:
        # Absolute fallback — batsman_runs is required but let analytics
        # degrade gracefully rather than crash on load.
        for col in ("is_dot", "is_boundary", "is_four", "is_six"):
            df[col] = 0
        warnings.warn(
            "deliveries.csv is missing 'batsman_runs'. "
            "Batting analytics will show zero values.",
            stacklevel=2,
        )

    # Wicket flag — derived from player_dismissed (not a binary run column)
    if "player_dismissed" in df.columns:
        df["is_wicket"] = df["player_dismissed"].notna().astype(int)
    else:
        df["is_wicket"] = 0
        warnings.warn(
            "deliveries.csv is missing 'player_dismissed'. "
            "Wicket counts will show zero.",
            stacklevel=2,
        )

    # ── 5. Phase labels ───────────────────────────────────────────────────────
    if "over" in df.columns:
        df["phase"] = pd.cut(
            df["over"],
            bins=[-1, 5, 14, 19],
            labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"],
        )
    else:
        df["phase"] = "Unknown"
        warnings.warn(
            "deliveries.csv is missing 'over'. Phase labels set to 'Unknown'.",
            stacklevel=2,
        )

    return df


# ─── Numeric coercion ─────────────────────────────────────────────────────────

def _coerce_numeric_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """
    Convert listed columns to numeric in-place, silently skipping absent ones.
    Missing values are filled with 0.
    """
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)


# ─── Team name normalization ─────────────────────────────────────────────────

_TEAM_NAME_MAP: dict[str, str] = {
    # Historical franchise renames → canonical current name
    "Delhi Daredevils":        "Delhi Capitals",
    "Deccan Chargers":         "Sunrisers Hyderabad",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Kings XI Punjab":         "Punjab Kings",
    "Pune Warriors":           "Pune Warriors India",
}


def _fix_team_names(df: pd.DataFrame, team_cols: list[str]) -> pd.DataFrame:
    """Replace deprecated franchise names with canonical names."""
    for col in team_cols:
        if col in df.columns:
            df[col] = df[col].replace(_TEAM_NAME_MAP)
    return df


# ─── Debug / validation helpers ──────────────────────────────────────────────

def _print_column_info(name: str, df: pd.DataFrame) -> None:
    """
    Print column inventory to stdout for debugging.
    Helps diagnose dataset version mismatches quickly.
    """
    print(f"\n{'─'*60}")
    print(f"[data_loader] Loaded '{name}' — {len(df):,} rows × {len(df.columns)} cols")
    print(f"  Columns: {sorted(df.columns.tolist())}")
    print(f"{'─'*60}")


def _validate_matches_columns(df: pd.DataFrame) -> None:
    """
    Warn (not crash) for each required matches column that is absent.
    """
    missing = [c for c in REQUIRED_MATCH_COLUMNS if c not in df.columns]
    if missing:
        warnings.warn(
            f"[matches.csv] Missing expected columns: {missing}. "
            "Some analytics may be incomplete.",
            stacklevel=3,
        )


def _validate_deliveries_columns(df: pd.DataFrame) -> None:
    """
    Warn (not crash) for each required deliveries column that is absent.
    Prints available columns to help diagnose dataset version differences.
    """
    missing_required = [c for c in REQUIRED_DELIVERY_COLUMNS if c not in df.columns]
    missing_optional = [c for c in OPTIONAL_DELIVERY_COLUMNS if c not in df.columns]

    if missing_required:
        warnings.warn(
            f"[deliveries.csv] Missing REQUIRED columns: {missing_required}. "
            "Core analytics will be affected. "
            f"Available columns: {sorted(df.columns.tolist())}",
            stacklevel=3,
        )

    if missing_optional:
        # Informational only — the pipeline handles these gracefully
        print(
            f"[data_loader] Optional columns absent (handled): {missing_optional}"
        )


# ─── Public utility accessors ─────────────────────────────────────────────────

def get_seasons(matches: pd.DataFrame) -> list[int]:
    """Return sorted list of available seasons."""
    return sorted(matches["season"].dropna().unique().tolist())


def get_teams(matches: pd.DataFrame) -> list[str]:
    """Return sorted list of all teams that appear in either team column."""
    teams = pd.concat([matches["team1"], matches["team2"]]).dropna().unique()
    return sorted(teams.tolist())


def get_venues(matches: pd.DataFrame) -> list[str]:
    """Return sorted list of all venues."""
    return sorted(matches["venue"].dropna().unique().tolist())
