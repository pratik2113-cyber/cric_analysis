"""
utils.py
========
Shared utility functions used across the analytics pipeline.
Includes formatting helpers, color palettes, and statistical utilities.
"""

import numpy as np
import pandas as pd


# ─── Cricket Color Palette ────────────────────────────────────────────────────
PALETTE = {
    "primary": "#00D4AA",      # Teal / grass green
    "secondary": "#FF6B35",    # Vibrant orange
    "accent": "#FFD700",       # Gold
    "bg_dark": "#0D1117",      # GitHub dark
    "bg_card": "#161B22",
    "text": "#E6EDF3",
    "muted": "#7D8590",
    "danger": "#F85149",
    "success": "#3FB950",
    "purple": "#8250DF",
    "blue": "#388BFD",
}

# Sequential colormaps for heatmaps
CMAP_GREEN = "YlGn"
CMAP_ORANGE = "YlOrRd"
CMAP_DIVERGE = "RdYlGn"

# IPL team brand colors (approximate)
TEAM_COLORS = {
    "Mumbai Indians": "#004BA0",
    "Chennai Super Kings": "#FDBF00",
    "Royal Challengers Bangalore": "#EC1C24",
    "Royal Challengers Bengaluru": "#EC1C24",
    "Kolkata Knight Riders": "#3A225D",
    "Delhi Capitals": "#0078BC",
    "Sunrisers Hyderabad": "#F7A721",
    "Punjab Kings": "#ED1B24",
    "Kings XI Punjab": "#ED1B24",
    "Rajasthan Royals": "#EA1A85",
    "Gujarat Titans": "#1C2951",
    "Lucknow Super Giants": "#A72B2A",
}


def format_number(n: float, decimals: int = 2) -> str:
    """Format a number to a readable string."""
    if pd.isna(n):
        return "N/A"
    if abs(n) >= 1_000:
        return f"{n:,.0f}"
    return f"{n:.{decimals}f}"


def strike_rate(runs: int | float, balls: int | float) -> float:
    """Batting strike rate (runs per 100 legal balls)."""
    return (runs / balls * 100) if balls > 0 else 0.0


def economy_rate(runs: int | float, overs: float) -> float:
    """Bowling economy rate (runs per over)."""
    return (runs / overs) if overs > 0 else 0.0


def balls_to_overs(balls: int) -> float:
    """Convert ball count to overs string (e.g. 23 -> 3.5)."""
    return balls // 6 + (balls % 6) / 10


def normalize(series: pd.Series, new_min: float = 0, new_max: float = 100) -> pd.Series:
    """Min-max normalize a series to [new_min, new_max]."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series([new_min] * len(series), index=series.index)
    return new_min + (series - mn) / (mx - mn) * (new_max - new_min)


def z_score(series: pd.Series) -> pd.Series:
    """Return z-score normalized series."""
    return (series - series.mean()) / series.std()


def percentile_rank(series: pd.Series) -> pd.Series:
    """Rank each element by percentile (0–100)."""
    return series.rank(pct=True) * 100


def weighted_average(values: pd.Series, weights: pd.Series) -> float:
    """Compute weighted average."""
    total_weight = weights.sum()
    if total_weight == 0:
        return 0.0
    return (values * weights).sum() / total_weight


def get_team_color(team: str) -> str:
    """Return team brand color or fallback to primary palette."""
    return TEAM_COLORS.get(team, PALETTE["primary"])


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns default on zero denominator."""
    return numerator / denominator if denominator != 0 else default


def phase_label(over: int) -> str:
    """Return phase label for a given over number (1-indexed)."""
    if over <= 6:
        return "Powerplay"
    elif over <= 15:
        return "Middle"
    else:
        return "Death"


def confidence_interval(series: pd.Series, confidence: float = 0.95):
    """Return (mean, lower_ci, upper_ci) using t-distribution."""
    from scipy import stats
    n = len(series)
    if n < 2:
        m = series.mean()
        return m, m, m
    m = series.mean()
    se = stats.sem(series)
    ci = se * stats.t.ppf((1 + confidence) / 2.0, n - 1)
    return m, m - ci, m + ci


def top_n(df: pd.DataFrame, col: str, n: int = 10, ascending: bool = False) -> pd.DataFrame:
    """Return top-n rows sorted by column."""
    return df.nlargest(n, col) if not ascending else df.nsmallest(n, col)


def min_innings_filter(df: pd.DataFrame, col: str, min_val: int) -> pd.DataFrame:
    """Filter DataFrame to rows where col >= min_val."""
    return df[df[col] >= min_val].copy()
