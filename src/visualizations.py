"""
visualizations.py
=================
Professional cricket visualization functions.
All charts use a consistent dark sports-analytics theme.
Returns matplotlib Figure objects so they can be embedded anywhere.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from .utils import PALETTE, TEAM_COLORS, get_team_color

# ─── Theme Setup ──────────────────────────────────────────────────────────────

def apply_dark_theme(fig: plt.Figure, ax=None) -> None:
    """Apply consistent dark cricket analytics theme to figure/axes."""
    fig.patch.set_facecolor(PALETTE["bg_dark"])
    axes = [ax] if ax else fig.get_axes()
    for a in axes:
        a.set_facecolor(PALETTE["bg_card"])
        a.tick_params(colors=PALETTE["muted"], labelsize=9)
        a.xaxis.label.set_color(PALETTE["text"])
        a.yaxis.label.set_color(PALETTE["text"])
        a.title.set_color(PALETTE["primary"])
        for spine in a.spines.values():
            spine.set_edgecolor("#30363D")


def styled_fig(nrows=1, ncols=1, figsize=(12, 6), title: str = "") -> tuple:
    """Create a pre-styled dark figure and axes."""
    fig, ax = plt.subplots(nrows, ncols, figsize=figsize)
    apply_dark_theme(fig, ax if nrows * ncols == 1 else None)
    if title:
        fig.suptitle(title, color=PALETTE["accent"], fontsize=14,
                     fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig, ax


# ─── Batsman Charts ───────────────────────────────────────────────────────────

def plot_batsman_radar(stats_row: dict, player_name: str) -> plt.Figure:
    """
    Radar (spider) chart for a batsman's multi-dimensional profile.
    Metrics: Avg, SR, Boundary%, Consistency, Clutch, PP Impact.
    """
    categories = ["Average", "Strike Rate\n(/100)", "Boundary %",
                  "Consistency", "Clutch Score", "PP Impact"]
    # Normalize each metric to 0-1 based on reasonable max values
    maxes = [60, 200, 35, 100, 150, 100]
    vals = [
        min(stats_row.get("avg", 0), maxes[0]) / maxes[0],
        min(stats_row.get("sr", 0), maxes[1]) / maxes[1],
        min(stats_row.get("boundary_pct", 0), maxes[2]) / maxes[2],
        min(stats_row.get("consistency_score", 50), maxes[3]) / maxes[3],
        min(stats_row.get("clutch_score", 100), maxes[4]) / maxes[4],
        min(stats_row.get("pp_impact", 50), maxes[5]) / maxes[5],
    ]
    vals += vals[:1]  # close the polygon

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(PALETTE["bg_dark"])
    ax.set_facecolor(PALETTE["bg_card"])

    ax.plot(angles, vals, color=PALETTE["primary"], linewidth=2.5)
    ax.fill(angles, vals, color=PALETTE["primary"], alpha=0.25)

    # Grid styling
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color=PALETTE["text"], fontsize=10)
    ax.set_yticklabels([])
    ax.spines["polar"].set_color("#30363D")
    ax.grid(color="#30363D", linestyle="--", linewidth=0.7)

    # Dot on each vertex
    ax.scatter(angles[:-1], vals[:-1], color=PALETTE["accent"], s=60, zorder=5)

    ax.set_title(f"📊 {player_name} — Player Profile",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    return fig


def plot_phase_scoring(phase_df: pd.DataFrame, player_name: str) -> plt.Figure:
    """
    Grouped bar chart: runs and SR per phase for a batsman.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    apply_dark_theme(fig)

    phases = phase_df["phase"].astype(str).tolist()
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]][:len(phases)]

    bars = ax1.bar(phases, phase_df["runs"], color=colors, edgecolor="#30363D",
                   linewidth=1.2, zorder=3)
    ax1.set_title(f"Runs by Phase", color=PALETTE["primary"], fontsize=11, fontweight="bold")
    ax1.set_ylabel("Runs", color=PALETTE["text"])
    ax1.grid(axis="y", color="#30363D", linestyle="--", alpha=0.5, zorder=0)
    for bar, val in zip(bars, phase_df["runs"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 str(int(val)), ha="center", color=PALETTE["text"], fontsize=9)

    bars2 = ax2.bar(phases, phase_df["sr"], color=colors, edgecolor="#30363D",
                    linewidth=1.2, zorder=3)
    ax2.axhline(100, color=PALETTE["danger"], linestyle="--", linewidth=1.2,
                label="SR = 100 baseline", alpha=0.7)
    ax2.set_title(f"Strike Rate by Phase", color=PALETTE["primary"],
                  fontsize=11, fontweight="bold")
    ax2.set_ylabel("Strike Rate", color=PALETTE["text"])
    ax2.grid(axis="y", color="#30363D", linestyle="--", alpha=0.5, zorder=0)
    ax2.legend(facecolor=PALETTE["bg_card"], edgecolor="#30363D",
               labelcolor=PALETTE["muted"], fontsize=8)
    for bar, val in zip(bars2, phase_df["sr"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{val:.1f}", ha="center", color=PALETTE["text"], fontsize=9)

    fig.suptitle(f"⚡ {player_name} — Phase-Wise Performance",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_wagon_wheel(deliveries: pd.DataFrame, batsman: str) -> plt.Figure:
    """
    Wagon-wheel style visualization: circular heatmap of runs by over bucket.
    """
    from .advanced_insights import player_similarity  # avoid circular import
    df = deliveries[
        (deliveries["batsman"] == batsman) & (deliveries["is_legal"] == 1)
    ].copy()
    df["over_bucket"] = pd.cut(
        df["over"], bins=[-1, 2, 5, 8, 11, 14, 17, 19],
        labels=["1-3", "4-6", "7-9", "10-12", "13-15", "16-18", "19-20"]
    )
    zone_stats = (
        df.groupby("over_bucket", observed=True)
        .agg(runs=("batsman_runs", "sum"), balls=("batsman_runs", "count"))
        .assign(sr=lambda x: x["runs"] / x["balls"] * 100)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(PALETTE["bg_dark"])
    ax.set_facecolor(PALETTE["bg_card"])

    N = len(zone_stats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
    width = 2 * np.pi / N

    # Color by SR
    norm_sr = (zone_stats["sr"] - zone_stats["sr"].min()) / (
        zone_stats["sr"].max() - zone_stats["sr"].min() + 1
    )
    cmap = plt.cm.RdYlGn
    bar_colors = [cmap(v) for v in norm_sr]

    bars = ax.bar(angles, zone_stats["runs"], width=width * 0.85,
                  color=bar_colors, edgecolor=PALETTE["bg_dark"], linewidth=1.5,
                  bottom=0, zorder=3)

    ax.set_xticks(angles)
    ax.set_xticklabels(
        [f"Ovs {ob}\n{int(r)} runs\nSR:{sr:.0f}"
         for ob, r, sr in zip(zone_stats["over_bucket"],
                               zone_stats["runs"], zone_stats["sr"])],
        color=PALETTE["text"], fontsize=8.5
    )
    ax.set_yticklabels([])
    ax.spines["polar"].set_color("#30363D")
    ax.grid(color="#30363D", linestyle="--", alpha=0.4)

    ax.set_title(f"🏏 {batsman} — Scoring Zone Map",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold", pad=25)
    plt.tight_layout()
    return fig


def plot_top_batsmen(batsman_df: pd.DataFrame, metric: str = "runs",
                     title: str = "Top Run Scorers") -> plt.Figure:
    """Horizontal bar chart for top batsmen by any metric."""
    top = batsman_df.head(15).copy()
    fig, ax = plt.subplots(figsize=(11, 7))
    apply_dark_theme(fig, ax)

    y_pos = range(len(top))
    colors = [PALETTE["primary"] if i % 2 == 0 else PALETTE["secondary"]
              for i in range(len(top))]

    bars = ax.barh(y_pos, top[metric], color=colors, edgecolor="#30363D",
                   height=0.7, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top["batsman"], color=PALETTE["text"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(metric.replace("_", " ").title(), color=PALETTE["text"])
    ax.grid(axis="x", color="#30363D", linestyle="--", alpha=0.5, zorder=0)

    for bar, val in zip(bars, top[metric]):
        ax.text(bar.get_width() + top[metric].max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", color=PALETTE["accent"], fontsize=8.5,
                fontweight="bold")

    ax.set_title(f"🏆 {title}", color=PALETTE["accent"],
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


# ─── Bowler Charts ────────────────────────────────────────────────────────────

def plot_bowling_economy_heatmap(phase_df: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    """
    Heatmap: bowler × phase economy rates.
    """
    # Top N bowlers by total wickets
    top_bowlers = (
        phase_df.groupby("bowler")["wickets"].sum()
        .nlargest(top_n).index.tolist()
    )
    sub = phase_df[phase_df["bowler"].isin(top_bowlers)]
    pivot = sub.pivot_table(index="bowler", columns="phase", values="economy", aggfunc="mean")
    pivot = pivot.reindex(top_bowlers)

    fig, ax = plt.subplots(figsize=(11, 7))
    apply_dark_theme(fig, ax)

    cmap = LinearSegmentedColormap.from_list(
        "eco", ["#3FB950", "#FFD700", "#F85149"]  # green → yellow → red
    )
    sns.heatmap(
        pivot, ax=ax, cmap=cmap, annot=True, fmt=".2f",
        linewidths=0.5, linecolor="#0D1117",
        cbar_kws={"shrink": 0.7},
        annot_kws={"size": 9, "color": "white", "weight": "bold"},
    )
    ax.set_title("🎯 Phase-Wise Economy Rate Heatmap",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Phase", color=PALETTE["text"])
    ax.set_ylabel("Bowler", color=PALETTE["text"])
    ax.tick_params(colors=PALETTE["text"])
    plt.tight_layout()
    return fig


def plot_wicket_types(wicket_df: pd.DataFrame) -> plt.Figure:
    """Donut chart for dismissal types."""
    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(PALETTE["bg_dark"])
    ax.set_facecolor(PALETTE["bg_dark"])

    colors = [
        PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"],
        PALETTE["purple"], PALETTE["blue"], PALETTE["danger"],
        PALETTE["success"], "#FFA07A", "#20B2AA", "#9370DB"
    ][:len(wicket_df)]

    wedges, texts, autotexts = ax.pie(
        wicket_df["count"],
        labels=wicket_df["dismissal_kind"],
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.8,
        wedgeprops=dict(width=0.55, edgecolor=PALETTE["bg_dark"], linewidth=2),
    )
    for text in texts:
        text.set_color(PALETTE["text"])
        text.set_fontsize(9)
    for at in autotexts:
        at.set_color(PALETTE["bg_dark"])
        at.set_fontsize(8)
        at.set_fontweight("bold")

    ax.set_title("⚡ Dismissal Types Distribution",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


# ─── Team Charts ──────────────────────────────────────────────────────────────

def plot_team_win_pct(win_df: pd.DataFrame) -> plt.Figure:
    """Lollipop chart for team win percentages."""
    top = win_df.head(12).copy()
    fig, ax = plt.subplots(figsize=(12, 6))
    apply_dark_theme(fig, ax)

    for i, (_, row) in enumerate(top.iterrows()):
        color = get_team_color(row["team"])
        ax.plot([0, row["win_pct"]], [i, i], color=color, linewidth=3, alpha=0.7)
        ax.scatter(row["win_pct"], i, color=color, s=120, zorder=5)
        ax.text(row["win_pct"] + 0.5, i, f"{row['win_pct']}%",
                va="center", color=PALETTE["text"], fontsize=9)

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["team"], color=PALETTE["text"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Win Percentage", color=PALETTE["text"])
    ax.set_xlim(0, 80)
    ax.grid(axis="x", color="#30363D", linestyle="--", alpha=0.5)
    ax.set_title("🏆 Team Win Percentages — All Time",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_team_season_trends(season_df: pd.DataFrame, teams: list[str]) -> plt.Figure:
    """Line chart of win% across seasons for selected teams."""
    fig, ax = plt.subplots(figsize=(13, 6))
    apply_dark_theme(fig, ax)

    for team in teams:
        team_data = season_df[season_df["team"] == team].sort_values("season")
        if team_data.empty:
            continue
        color = get_team_color(team)
        ax.plot(team_data["season"], team_data["win_pct"],
                marker="o", linewidth=2.5, color=color,
                label=team, markersize=6)
        # Annotate last point
        last = team_data.iloc[-1]
        ax.annotate(f"{team.split()[-1]}", (last["season"], last["win_pct"]),
                    xytext=(4, 0), textcoords="offset points",
                    color=color, fontsize=8)

    ax.set_xlabel("Season", color=PALETTE["text"])
    ax.set_ylabel("Win %", color=PALETTE["text"])
    ax.set_title("📈 Team Momentum Trends by Season",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    ax.grid(color="#30363D", linestyle="--", alpha=0.5)
    ax.legend(facecolor=PALETTE["bg_card"], edgecolor="#30363D",
              labelcolor=PALETTE["text"], fontsize=8, loc="upper left")
    plt.tight_layout()
    return fig


def plot_toss_impact(toss_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart for toss decision impact."""
    fig, ax = plt.subplots(figsize=(8, 5))
    apply_dark_theme(fig, ax)

    x = np.arange(len(toss_df))
    bars = ax.bar(x, toss_df["win_pct"],
                  color=[PALETTE["primary"], PALETTE["secondary"]],
                  width=0.5, edgecolor="#30363D", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(toss_df["toss_decision"].str.title(),
                       color=PALETTE["text"])
    ax.axhline(50, color=PALETTE["muted"], linestyle="--",
               linewidth=1.2, label="50% baseline")
    ax.set_ylabel("Win % after winning toss", color=PALETTE["text"])
    ax.set_title("🎲 Toss Impact Analysis",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    ax.grid(axis="y", color="#30363D", linestyle="--", alpha=0.5, zorder=0)
    ax.legend(facecolor=PALETTE["bg_card"], labelcolor=PALETTE["muted"])

    for bar, val in zip(bars, toss_df["win_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", color=PALETTE["accent"],
                fontsize=11, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_chasing_vs_defending(cv_df: pd.DataFrame, team: str) -> plt.Figure:
    """Bar comparison: chasing vs defending win% for a team."""
    team_data = cv_df[cv_df["team"] == team]
    if team_data.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "No data for selected team",
                ha="center", va="center", color=PALETTE["muted"])
        return fig

    fig, ax = plt.subplots(figsize=(7, 5))
    apply_dark_theme(fig, ax)

    roles = team_data["role"].tolist()
    win_pcts = team_data["win_pct"].tolist()
    colors = [PALETTE["primary"], PALETTE["secondary"]][:len(roles)]

    bars = ax.bar(roles, win_pcts, color=colors, width=0.45,
                  edgecolor="#30363D", zorder=3)
    ax.axhline(50, color=PALETTE["muted"], linestyle="--", linewidth=1.2)
    ax.set_ylabel("Win %", color=PALETTE["text"])
    ax.set_title(f"⚔️ {team} — Chase vs Defend",
                 color=PALETTE["accent"], fontsize=12, fontweight="bold")
    ax.grid(axis="y", color="#30363D", linestyle="--", alpha=0.5, zorder=0)

    for bar, val in zip(bars, win_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", color=PALETTE["text"],
                fontsize=11, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_team_vs_team_matrix(matrix_df: pd.DataFrame) -> plt.Figure:
    """Heatmap of head-to-head win rates between all teams."""
    # Keep only teams with at least some data
    teams = matrix_df.index[matrix_df.notna().any(axis=1)].tolist()
    sub = matrix_df.loc[teams, teams]

    fig, ax = plt.subplots(figsize=(13, 10))
    apply_dark_theme(fig, ax)

    cmap = LinearSegmentedColormap.from_list("h2h", ["#F85149", "#161B22", "#3FB950"])
    mask = sub.isna()
    sns.heatmap(
        sub, ax=ax, cmap=cmap, annot=True, fmt=".0f",
        mask=mask, linewidths=0.5, linecolor="#0D1117",
        vmin=0, vmax=100, center=50,
        cbar_kws={"shrink": 0.6, "label": "Win %"},
        annot_kws={"size": 8, "weight": "bold"},
    )
    ax.set_title("⚔️ Head-to-Head Win Rate Matrix (%)",
                 color=PALETTE["accent"], fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(axis="x", rotation=45, colors=PALETTE["text"])
    ax.tick_params(axis="y", rotation=0, colors=PALETTE["text"])
    plt.tight_layout()
    return fig


# ─── Venue Charts ─────────────────────────────────────────────────────────────

def plot_venue_difficulty(venue_df: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    """Scatter plot: avg first innings score vs bat-first win%."""
    top = venue_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(11, 7))
    apply_dark_theme(fig, ax)

    scatter = ax.scatter(
        top["avg_first_innings"], top["bat_first_win_pct"],
        c=top["venue_difficulty_rating"],
        cmap="RdYlGn", s=200, edgecolors="#30363D", linewidth=1.2,
        zorder=5
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Venue Difficulty Rating", color=PALETTE["text"])
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])

    for _, row in top.iterrows():
        ax.annotate(
            row["venue"].split()[-1][:10],
            (row["avg_first_innings"], row["bat_first_win_pct"]),
            xytext=(4, 4), textcoords="offset points",
            color=PALETTE["text"], fontsize=7.5,
        )

    ax.axhline(50, color=PALETTE["muted"], linestyle="--", linewidth=1)
    ax.axvline(top["avg_first_innings"].mean(), color=PALETTE["muted"],
               linestyle="--", linewidth=1)
    ax.set_xlabel("Avg First Innings Score", color=PALETTE["text"])
    ax.set_ylabel("Bat-First Win %", color=PALETTE["text"])
    ax.set_title("🏟️ Venue Analysis — Avg Score vs Bat-First Win %",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    ax.grid(color="#30363D", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


# ─── Run Progression ──────────────────────────────────────────────────────────

def plot_win_probability(wp_df: pd.DataFrame, match_title: str = "") -> plt.Figure:
    """Ball-by-ball win probability chart (area fill)."""
    fig, ax = plt.subplots(figsize=(13, 5))
    apply_dark_theme(fig, ax)

    x = wp_df["ball_number"]
    y = wp_df["win_prob"]

    ax.fill_between(x, y, 0.5, where=(y >= 0.5),
                    color=PALETTE["success"], alpha=0.3, label="Chaser Favoured")
    ax.fill_between(x, y, 0.5, where=(y < 0.5),
                    color=PALETTE["danger"], alpha=0.3, label="Defender Favoured")
    ax.plot(x, y, color=PALETTE["primary"], linewidth=2, zorder=5)
    ax.axhline(0.5, color=PALETTE["muted"], linestyle="--", linewidth=1.2)

    # Mark over boundaries
    for over in range(1, 21):
        ax.axvline(over * 6, color="#30363D", linewidth=0.7, alpha=0.7)

    ax.set_ylim(0, 1)
    ax.set_xlim(0, len(x))
    ax.set_xlabel("Ball Number", color=PALETTE["text"])
    ax.set_ylabel("Win Probability (Chasing Team)", color=PALETTE["text"])
    ax.set_title(f"📊 Win Probability — {match_title}",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    ax.legend(facecolor=PALETTE["bg_card"], labelcolor=PALETTE["text"],
              edgecolor="#30363D")
    ax.grid(color="#30363D", linestyle="--", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_scoring_progression(deliveries: pd.DataFrame,
                              match_id: int, match_title: str = "") -> plt.Figure:
    """Run progression chart for both innings in a match."""
    match = deliveries[deliveries["match_id"] == match_id].copy()
    fig, ax = plt.subplots(figsize=(13, 5))
    apply_dark_theme(fig, ax)

    for inning in [1, 2]:
        inn = match[match["inning"] == inning].copy()
        if inn.empty:
            continue
        inn = inn.sort_values(["over", "ball"])
        inn["cumulative"] = inn["total_runs"].cumsum()
        inn["ball_n"] = range(1, len(inn) + 1)

        team_name = inn["batting_team"].iloc[0] if "batting_team" in inn.columns else f"Innings {inning}"
        color = PALETTE["primary"] if inning == 1 else PALETTE["secondary"]
        ax.plot(inn["ball_n"], inn["cumulative"],
                color=color, linewidth=2.5, label=f"Inn {inning}: {team_name}")

        # Wicket markers
        wickets = inn[inn["is_wicket"] == 1]
        ax.scatter(wickets["ball_n"], wickets["cumulative"],
                   color=PALETTE["danger"], s=60, zorder=6, marker="v")

    ax.set_xlabel("Ball Number", color=PALETTE["text"])
    ax.set_ylabel("Cumulative Runs", color=PALETTE["text"])
    ax.set_title(f"📈 Run Progression — {match_title}",
                 color=PALETTE["accent"], fontsize=13, fontweight="bold")
    ax.legend(facecolor=PALETTE["bg_card"], labelcolor=PALETTE["text"],
              edgecolor="#30363D")
    ax.grid(color="#30363D", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


def plot_metrics_comparison(metrics_df: pd.DataFrame,
                             metric_col: str,
                             player_col: str,
                             title: str,
                             top_n: int = 15) -> plt.Figure:
    """Generic top-N players horizontal gradient bar chart."""
    top = metrics_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(11, 7))
    apply_dark_theme(fig, ax)

    norm_vals = (top[metric_col] - top[metric_col].min()) / (
        top[metric_col].max() - top[metric_col].min() + 1e-6
    )
    cmap = plt.cm.YlOrRd
    colors = [cmap(v) for v in norm_vals]

    y_pos = range(len(top))
    bars = ax.barh(y_pos, top[metric_col], color=colors,
                   edgecolor="#30363D", height=0.7, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top[player_col], color=PALETTE["text"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(metric_col.replace("_", " ").title(), color=PALETTE["text"])
    ax.grid(axis="x", color="#30363D", linestyle="--", alpha=0.5, zorder=0)

    for bar, val in zip(bars, top[metric_col]):
        ax.text(bar.get_width() + top[metric_col].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center",
                color=PALETTE["accent"], fontsize=8.5, fontweight="bold")

    ax.set_title(f"🎯 {title}", color=PALETTE["accent"],
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    return fig
