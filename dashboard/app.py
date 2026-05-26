"""
app.py — IPL Analytics Dashboard
==================================
Multi-page Streamlit dashboard for professional cricket analytics.
Run with: streamlit run dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Source modules ──────────────────────────────────────────────────────────
from src.data_loader import load_all, get_seasons, get_teams, get_venues, standardize_columns
from src.data_cleaner import clean_matches, clean_deliveries, aggregate_match_deliveries
from src.utils import PALETTE, TEAM_COLORS, get_team_color
from src import player_analytics as pa
from src import team_analytics as ta
from src import venue_analytics as va
from src import visualizations as viz
from src import metrics as m
from src import advanced_insights as ai

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE CONFIG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.set_page_config(
    page_title="IPL Analytics Hub",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CUSTOM CSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def inject_css():
    css_path = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    # Inline critical overrides
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp {
        background: #0D1117;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161B22 0%, #0D1117 100%);
        border-right: 1px solid #30363D;
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #00D4AA;
    }
    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #161B22 0%, #1C2333 100%);
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 20px 16px;
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0, 212, 170, 0.15);
    }
    .kpi-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #00D4AA, #FF6B35);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        color: #00D4AA;
        line-height: 1;
        margin-bottom: 4px;
    }
    .kpi-label {
        font-size: 0.75rem;
        color: #7D8590;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 500;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #3FB950;
        margin-top: 4px;
    }
    /* Section headers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #30363D;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #E6EDF3;
        margin: 0;
    }
    .section-badge {
        background: rgba(0,212,170,0.15);
        color: #00D4AA;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    /* Player card */
    .player-card {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .player-name {
        font-size: 1rem;
        font-weight: 700;
        color: #E6EDF3;
    }
    .player-stat {
        font-size: 0.85rem;
        color: #7D8590;
    }
    .player-stat span {
        color: #FFD700;
        font-weight: 600;
    }
    /* Banner */
    .dash-banner {
        background: linear-gradient(135deg, #0D1117 0%, #1C1F26 50%, #0D1117 100%);
        border: 1px solid #30363D;
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .dash-banner::after {
        content: '🏏';
        position: absolute;
        right: 40px;
        top: 50%;
        transform: translateY(-50%);
        font-size: 5rem;
        opacity: 0.12;
    }
    .dash-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00D4AA, #FFD700);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
    }
    .dash-subtitle {
        color: #7D8590;
        font-size: 1rem;
        margin-top: 6px;
    }
    /* Match card */
    .match-insight {
        background: #161B22;
        border-left: 3px solid #00D4AA;
        border-radius: 0 8px 8px 0;
        padding: 12px 16px;
        margin-bottom: 8px;
    }
    /* Upload area */
    .upload-prompt {
        background: linear-gradient(135deg, #161B22, #1C2333);
        border: 2px dashed #30363D;
        border-radius: 12px;
        padding: 40px;
        text-align: center;
        color: #7D8590;
    }
    /* Metric pill */
    .metric-pill {
        display: inline-block;
        background: rgba(0,212,170,0.1);
        color: #00D4AA;
        border: 1px solid rgba(0,212,170,0.2);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    /* Plotly dark override */
    .js-plotly-plot .plotly {
        background: transparent !important;
    }
    /* Table styling */
    .dataframe {
        background: #161B22 !important;
        color: #E6EDF3 !important;
        border: 1px solid #30363D !important;
        border-radius: 8px !important;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: #161B22;
        border-radius: 8px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #7D8590;
        border-radius: 6px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(0,212,170,0.15) !important;
        color: #00D4AA !important;
    }
    </style>
    """, unsafe_allow_html=True)


inject_css()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATA LOADING (cached)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_data(show_spinner=False)
def load_data(matches_path=None, deliveries_path=None):
    matches, deliveries = load_all(matches_path, deliveries_path)
    matches = clean_matches(matches)
    deliveries = clean_deliveries(deliveries, matches)
    enriched = aggregate_match_deliveries(deliveries, matches)
    return matches, deliveries, enriched


@st.cache_data(show_spinner=False)
def compute_team_data(_matches):
    win_pct = ta.team_win_percentage(_matches)
    season_perf = ta.team_season_performance(_matches)
    toss_summary, toss_team = ta.toss_impact_analysis(_matches)
    chase_df = ta.chasing_vs_defending(_matches)
    h2h_matrix = ta.team_vs_team_matrix(_matches)
    home_adv = ta.home_ground_advantage(_matches)
    return win_pct, season_perf, toss_summary, toss_team, chase_df, h2h_matrix, home_adv


@st.cache_data(show_spinner=False)
def compute_player_data(_deliveries):
    batsmen = pa.batsman_career_stats(_deliveries)
    bowlers = pa.bowler_career_stats(_deliveries)
    wicket_types = pa.wicket_type_breakdown(_deliveries)
    phase_bowl = pa.phase_bowling_stats(_deliveries)
    pp_bowlers = pa.powerplay_bowlers(_deliveries)
    dot_specialists = pa.dot_ball_specialists(_deliveries)
    return batsmen, bowlers, wicket_types, phase_bowl, pp_bowlers, dot_specialists


@st.cache_data(show_spinner=False)
def compute_metrics(_deliveries, _matches):
    finishers = m.finisher_index(_deliveries)
    consistency = m.consistency_score(_deliveries)
    aggression = m.aggression_index(_deliveries)
    bowl_impact = m.bowling_impact_score(_deliveries)
    death_bowl = m.death_over_bowling_score(_deliveries)
    pp_bat = m.powerplay_impact_score_bat(_deliveries)
    clutch = m.clutch_performance_score(_deliveries, _matches)
    return finishers, consistency, aggression, bowl_impact, death_bowl, pp_bat, clutch


@st.cache_data(show_spinner=False)
def compute_venue_data(_matches, _deliveries):
    summary = va.venue_summary(_matches, _deliveries)
    high_scoring = va.highest_scoring_venues(_matches, _deliveries)
    return summary, high_scoring


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
        <div style='font-size:2.5rem;'>🏏</div>
        <div style='font-size:1.1rem; font-weight:800; 
                    background: linear-gradient(90deg,#00D4AA,#FFD700);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    background-clip:text;'>
            IPL Analytics Hub
        </div>
        <div style='font-size:0.7rem; color:#7D8590; margin-top:4px;'>
            Professional Sports Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Data Source ──────────────────────────────────────────────────────────
    st.markdown("### 📁 Data Source")
    data_source = st.radio(
        "Load from:",
        ["📂 Local data/ folder", "⬆️ Upload CSVs"],
        label_visibility="collapsed",
    )

    matches, deliveries, enriched = None, None, None

    if data_source == "⬆️ Upload CSVs":
        m_file = st.file_uploader("matches.csv", type="csv", key="matches_up")
        d_file = st.file_uploader("deliveries.csv", type="csv", key="deliveries_up")

        if m_file and d_file:
            import tempfile, shutil
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tf:
                tf.write(m_file.read())
                m_path = tf.name
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tf:
                tf.write(d_file.read())
                d_path = tf.name

            with st.spinner("Processing data…"):
                matches, deliveries, enriched = load_data(m_path, d_path)
            st.success("✅ Data loaded!")
        else:
            st.markdown("""
            <div class='upload-prompt'>
                <div style='font-size:2rem;'>📤</div>
                <div>Upload both CSV files to begin analysis</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        try:
            with st.spinner("Loading IPL data…"):
                matches, deliveries, enriched = load_data()
            st.success("✅ Data ready!")
        except FileNotFoundError as e:
            st.error(str(e))
            st.info("💡 Place matches.csv and deliveries.csv in the data/ folder, "
                    "or switch to Upload mode.")

    if matches is None:
        st.stop()

    st.markdown("---")

    # ── Global Filters ───────────────────────────────────────────────────────
    st.markdown("### 🔍 Filters")

    seasons = get_seasons(matches)
    sel_seasons = st.multiselect(
        "Seasons", seasons, default=seasons[-3:],
        help="Select one or more IPL seasons"
    )
    if not sel_seasons:
        sel_seasons = seasons

    teams = get_teams(matches)
    sel_team = st.selectbox("Focus Team", ["All Teams"] + teams)

    st.markdown("---")

    # ── Navigation ───────────────────────────────────────────────────────────
    st.markdown("### 📊 Dashboard")
    page = st.radio(
        "Navigate to:",
        [
            "🏠 Overview",
            "🏏 Batsman Analytics",
            "🎯 Bowler Analytics",
            "🏆 Team Analytics",
            "🏟️ Venue Analytics",
            "⚡ Advanced Metrics",
            "🔮 Predictions & Insights",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.68rem; color:#7D8590; text-align:center; line-height:1.6;'>
        Built with Python · Pandas · Streamlit<br>
        Data: Kaggle IPL Dataset
    </div>
    """, unsafe_allow_html=True)


# ── Filter data by selected seasons ─────────────────────────────────────────
filt_matches = matches[matches["season"].isin(sel_seasons)]
filt_deliveries = deliveries[deliveries["season"].isin(sel_seasons)]
filt_enriched = enriched[enriched["season"].isin(sel_seasons)] if "season" in enriched.columns else enriched


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER: KPI CARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ── Dashboard column-safety helper ──────────────────────────────────────────
def _safe_col(df: pd.DataFrame, col: str) -> pd.Series:
    """
    Safe column accessor for the dashboard layer.

    Returns df[col] when the column exists.  If the column is absent (e.g.
    data was loaded from an unusual dataset version and standardize_columns
    in data_loader.py missed it), falls back to an empty Series with a
    visible Streamlit warning instead of crashing with a KeyError.

    This is a second line of defence; the primary fix is in data_loader.py.
    """
    if col in df.columns:
        return df[col]
    st.warning(
        f"⚠️ Column '{col}' not found in loaded dataset. "
        f"Available columns: {sorted(df.columns.tolist())}. "
        "Check that your CSV matches the expected schema or update "
        "DELIVERY_COLUMN_ALIASES in src/data_loader.py."
    )
    return pd.Series(dtype="object")


def kpi_card(label: str, value: str, delta: str = "", icon: str = ""):
    st.markdown(f"""
    <div class="kpi-card">
        <div style="font-size:1.4rem; margin-bottom:4px;">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
        {"<div class='kpi-delta'>"+delta+"</div>" if delta else ""}
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str, badge: str = "", icon: str = ""):
    st.markdown(f"""
    <div class="section-header">
        <span style="font-size:1.3rem;">{icon}</span>
        <span class="section-title">{title}</span>
        {"<span class='section-badge'>"+badge+"</span>" if badge else ""}
    </div>
    """, unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: OVERVIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if page == "🏠 Overview":
    st.markdown("""
    <div class='dash-banner'>
        <div class='dash-title'>IPL Analytics Hub</div>
        <div class='dash-subtitle'>
            Professional cricket intelligence · Powered by 16+ seasons of IPL data
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPIs ────────────────────────────────────────────────────────────────
    total_matches = len(filt_matches)
    total_runs = filt_deliveries["total_runs"].sum()
    total_wickets = filt_deliveries["is_wicket"].sum()
    unique_players = _safe_col(filt_deliveries, "batsman").nunique()
    avg_score = filt_deliveries[filt_deliveries["inning"] == 1].groupby("match_id")["total_runs"].sum().mean()
    sixes = filt_deliveries["is_six"].sum()

    cols = st.columns(6)
    with cols[0]: kpi_card("Total Matches", f"{total_matches:,}", icon="🏏")
    with cols[1]: kpi_card("Total Runs", f"{total_runs/1000:.1f}K", icon="🏃")
    with cols[2]: kpi_card("Wickets Taken", f"{int(total_wickets):,}", icon="🎯")
    with cols[3]: kpi_card("Players Featured", f"{unique_players:,}", icon="👤")
    with cols[4]: kpi_card("Avg First Inn. Score", f"{avg_score:.0f}", icon="📊")
    with cols[5]: kpi_card("Sixes Hit", f"{int(sixes):,}", icon="💥")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Season Runs Trend ────────────────────────────────────────────────────
    col1, col2 = st.columns([3, 2])

    with col1:
        section_header("Season-Wise Run Explosion", icon="📈")
        season_runs = (
            filt_deliveries.groupby("season")["total_runs"]
            .sum()
            .reset_index()
            .rename(columns={"total_runs": "runs"})
        )
        fig_runs = px.area(
            season_runs, x="season", y="runs",
            color_discrete_sequence=[PALETTE["primary"]],
            labels={"runs": "Total Runs", "season": "Season"},
        )
        fig_runs.update_layout(
            paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
            font_color="#E6EDF3",
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(gridcolor="#30363D"),
            yaxis=dict(gridcolor="#30363D"),
        )
        fig_runs.update_traces(
            fillcolor="rgba(0,212,170,0.15)",
            line_color=PALETTE["primary"],
            line_width=2.5,
        )
        st.plotly_chart(fig_runs, use_container_width=True)

    with col2:
        section_header("Sixes by Season", icon="💥")
        season_sixes = (
            filt_deliveries.groupby("season")["is_six"]
            .sum()
            .reset_index()
        )
        fig_six = px.bar(
            season_sixes, x="season", y="is_six",
            color="is_six",
            color_continuous_scale=["#FF6B35", "#FFD700"],
            labels={"is_six": "Sixes", "season": "Season"},
        )
        fig_six.update_layout(
            paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
            font_color="#E6EDF3",
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(gridcolor="#30363D"),
            yaxis=dict(gridcolor="#30363D"),
        )
        st.plotly_chart(fig_six, use_container_width=True)

    # ── Top Run Scorers & Wicket Takers (this period) ────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        section_header("Run Scoring Leaders", badge="Selected Seasons", icon="🏆")
        top_bat = (
            filt_deliveries[filt_deliveries["is_legal"] == 1]
            .groupby("batsman")["batsman_runs"]
            .sum()
            .reset_index()
            .rename(columns={"batsman_runs": "runs"})
            .sort_values("runs", ascending=False)
            .head(10)
        )
        fig_bat = px.bar(
            top_bat, x="runs", y="batsman", orientation="h",
            color="runs", color_continuous_scale=["#00D4AA", "#FFD700"],
            labels={"runs": "Runs", "batsman": ""},
        )
        fig_bat.update_layout(
            paper_bgcolor="#161B22", plot_bgcolor="#161B22",
            font_color="#E6EDF3", showlegend=False,
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed", gridcolor="#30363D"),
            xaxis=dict(gridcolor="#30363D"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_bat, use_container_width=True)

    with col4:
        section_header("Wicket Taking Leaders", badge="Selected Seasons", icon="🎯")
        top_bowl = (
            filt_deliveries[filt_deliveries["is_legal"] == 1]
            .groupby("bowler")["is_wicket"]
            .sum()
            .reset_index()
            .rename(columns={"is_wicket": "wickets"})
            .sort_values("wickets", ascending=False)
            .head(10)
        )
        fig_bowl = px.bar(
            top_bowl, x="wickets", y="bowler", orientation="h",
            color="wickets", color_continuous_scale=["#8250DF", "#FF6B35"],
            labels={"wickets": "Wickets", "bowler": ""},
        )
        fig_bowl.update_layout(
            paper_bgcolor="#161B22", plot_bgcolor="#161B22",
            font_color="#E6EDF3", showlegend=False,
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed", gridcolor="#30363D"),
            xaxis=dict(gridcolor="#30363D"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_bowl, use_container_width=True)

    # ── Phase run distribution ────────────────────────────────────────────────
    section_header("Average Runs Per Over Across All Seasons", icon="⚡")
    over_avg = (
        filt_deliveries.groupby("over")["total_runs"]
        .mean()
        .reset_index()
        .rename(columns={"total_runs": "avg_runs"})
    )
    over_avg["phase"] = pd.cut(
        over_avg["over"], bins=[-1, 5, 14, 19],
        labels=["Powerplay", "Middle", "Death"]
    )
    phase_colors = {"Powerplay": "#00D4AA", "Middle": "#FFD700", "Death": "#FF6B35"}
    fig_over = px.bar(
        over_avg, x="over", y="avg_runs",
        color="phase", color_discrete_map=phase_colors,
        labels={"avg_runs": "Avg Runs/Ball", "over": "Over"},
        barmode="overlay",
    )
    fig_over.update_layout(
        paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
        font_color="#E6EDF3",
        xaxis=dict(gridcolor="#30363D", tickmode="linear", dtick=1),
        yaxis=dict(gridcolor="#30363D"),
        legend=dict(bgcolor="#161B22", bordercolor="#30363D"),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig_over, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: BATSMAN ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🏏 Batsman Analytics":
    st.markdown("<h2 style='color:#00D4AA; margin-bottom:0;'>🏏 Batsman Analytics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#7D8590;'>Deep-dive into batting performance across all phases</p>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Career Stats", "⚡ Phase Analysis", "🎯 Death Overs", "💥 Powerplay"]
    )

    batsmen_df = pa.batsman_career_stats(filt_deliveries)

    with tab1:
        section_header("Career Batting Leaderboard", icon="🏆")

        metric_opt = st.selectbox(
            "Rank by:", ["runs", "avg", "sr", "boundary_pct", "sixes"],
            format_func=lambda x: x.replace("_", " ").title()
        )
        min_inn = st.slider("Min. innings:", 5, 50, 15)
        filtered_bat = batsmen_df[batsmen_df["innings"] >= min_inn]

        col1, col2 = st.columns([3, 2])
        with col1:
            top_bat = filtered_bat.sort_values(metric_opt, ascending=False).head(15)
            fig = px.bar(
                top_bat, x=metric_opt, y="batsman", orientation="h",
                hover_data=["runs", "innings", "avg", "sr", "boundary_pct"],
                color=metric_opt,
                color_continuous_scale=["#00D4AA", "#FFD700", "#FF6B35"],
                labels={metric_opt: metric_opt.replace("_", " ").title(), "batsman": ""},
            )
            fig.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3", showlegend=False, coloraxis_showscale=False,
                yaxis=dict(autorange="reversed", gridcolor="#30363D"),
                xaxis=dict(gridcolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=520,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            section_header("Runs vs Strike Rate", icon="⚡")
            scatter = filtered_bat[filtered_bat["balls"] >= 200].copy()
            fig_sc = px.scatter(
                scatter, x="avg", y="sr", size="runs",
                hover_name="batsman", color="boundary_pct",
                color_continuous_scale="YlOrRd",
                labels={"avg": "Batting Average", "sr": "Strike Rate",
                        "boundary_pct": "Boundary %"},
                size_max=30,
            )
            fig_sc.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3",
                xaxis=dict(gridcolor="#30363D"),
                yaxis=dict(gridcolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=520,
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        # Data table
        section_header("Full Data Table", icon="📋")
        display_cols = ["batsman", "innings", "runs", "avg", "sr",
                        "boundary_pct", "dot_pct", "fours", "sixes", "highest"]
        st.dataframe(
            filtered_bat[display_cols]
            .sort_values(metric_opt, ascending=False)
            .head(50)
            .reset_index(drop=True)
            .style.background_gradient(subset=["runs"], cmap="YlOrRd")
                   .format({c: "{:.2f}" for c in ["avg", "sr", "boundary_pct", "dot_pct"]}),
            use_container_width=True, height=400,
        )

    with tab2:
        section_header("Phase-Wise Batting Breakdown", icon="⚡")
        all_batsmen = sorted(_safe_col(filt_deliveries, "batsman").dropna().unique().tolist())
        sel_bat = st.selectbox("Select Batsman:", all_batsmen, key="phase_bat")

        phase_df = pa.phase_batting_stats(filt_deliveries, sel_bat)

        if not phase_df.empty:
            col1, col2, col3 = st.columns(3)
            for col, (_, row) in zip([col1, col2, col3], phase_df.iterrows()):
                with col:
                    st.markdown(f"""
                    <div class='kpi-card'>
                        <div style='font-size:0.8rem; color:#7D8590; 
                                    text-transform:uppercase; 
                                    letter-spacing:0.05em;'>{row['phase']}</div>
                        <div class='kpi-value' style='font-size:1.5rem;'>{int(row['runs'])}</div>
                        <div style='color:#FFD700; font-size:0.9rem; font-weight:600;'>
                            SR: {row['sr']:.1f}
                        </div>
                        <div style='color:#7D8590; font-size:0.8rem;'>
                            {int(row['balls'])} balls | {row['boundary_pct']:.1f}% boundaries
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            fig_phase = plt.figure(figsize=(13, 5))
            fig_from_viz = viz.plot_phase_scoring(phase_df, sel_bat)
            st.pyplot(fig_from_viz, use_container_width=True)
            plt.close("all")

            # Wagon Wheel
            section_header(f"{sel_bat} — Scoring Zone Map", icon="🎡")
            fig_ww = viz.plot_wagon_wheel(filt_deliveries, sel_bat)
            st.pyplot(fig_ww, use_container_width=True)
            plt.close("all")
        else:
            st.info("No data available for this batsman in selected seasons.")

    with tab3:
        section_header("Death Over Specialists", badge="Overs 16-20", icon="🔥")
        death_bat = pa.death_over_batsmen(filt_deliveries, min_balls=30)
        fig_d = px.scatter(
            death_bat.head(20), x="balls", y="death_sr",
            size="runs", hover_name="batsman",
            color="sixes",
            color_continuous_scale=["#FF6B35", "#FFD700"],
            labels={"death_sr": "Death SR", "balls": "Balls Faced",
                    "sixes": "Sixes"},
        )
        fig_d.update_layout(
            paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
            font_color="#E6EDF3",
            xaxis=dict(gridcolor="#30363D"),
            yaxis=dict(gridcolor="#30363D"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_d, use_container_width=True)

        section_header("Top Death Batsmen Ranked", icon="📊")
        st.dataframe(
            death_bat.head(20)[["batsman", "runs", "balls", "death_sr", "sixes", "fours"]]
            .style.background_gradient(subset=["death_sr"], cmap="YlOrRd"),
            use_container_width=True, height=350,
        )

    with tab4:
        section_header("Powerplay Batting Stars", badge="Overs 1-6", icon="⚡")
        pp_bat = pa.powerplay_batsmen(filt_deliveries, min_balls=30)

        fig_pp = px.treemap(
            pp_bat.head(20), path=["batsman"], values="runs",
            color="pp_sr",
            color_continuous_scale=["#8250DF", "#00D4AA", "#FFD700"],
            hover_data=["balls", "pp_sr", "boundary_pct"],
            labels={"pp_sr": "PP Strike Rate"},
        )
        fig_pp.update_layout(
            paper_bgcolor="#0D1117",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_pp, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: BOWLER ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🎯 Bowler Analytics":
    st.markdown("<h2 style='color:#00D4AA;'>🎯 Bowler Analytics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#7D8590;'>Phase-wise, economy, and impact analysis for all bowlers</p>", unsafe_allow_html=True)

    bowlers_df = pa.bowler_career_stats(filt_deliveries)
    phase_bowl = pa.phase_bowling_stats(filt_deliveries)
    pp_bowl = pa.powerplay_bowlers(filt_deliveries)
    dots_df = pa.dot_ball_specialists(filt_deliveries)
    wicket_types = pa.wicket_type_breakdown(filt_deliveries)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Career Stats", "🗺️ Phase Heatmap", "💤 Dot Specialists", "🎯 Wicket Types"]
    )

    with tab1:
        col1, col2 = st.columns([3, 2])
        with col1:
            section_header("Bowling Leaderboard", icon="🏆")
            bowl_metric = st.selectbox(
                "Rank by:", ["wickets", "economy", "dot_pct", "bowling_avg"],
                format_func=lambda x: x.replace("_", " ").title(), key="bowl_metric"
            )
            min_ov = st.slider("Min. overs:", 10, 100, 30)
            top_bowl = bowlers_df[bowlers_df["overs"] >= min_ov]
            asc = bowl_metric in ["economy", "bowling_avg", "wicket_interval"]
            top_bowl = top_bowl.sort_values(bowl_metric, ascending=asc).head(15)

            fig_b = px.bar(
                top_bowl, x=bowl_metric, y="bowler", orientation="h",
                hover_data=["wickets", "economy", "dot_pct"],
                color=bowl_metric,
                color_continuous_scale="plasma" if asc else "viridis",
                labels={bowl_metric: bowl_metric.replace("_", " ").title(), "bowler": ""},
            )
            fig_b.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3", showlegend=False, coloraxis_showscale=False,
                yaxis=dict(autorange="reversed", gridcolor="#30363D"),
                xaxis=dict(gridcolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=520,
            )
            st.plotly_chart(fig_b, use_container_width=True)

        with col2:
            section_header("Economy vs Wickets", icon="⚡")
            fig_sc = px.scatter(
                bowlers_df[bowlers_df["overs"] >= 20],
                x="economy", y="wickets",
                size="overs", hover_name="bowler",
                color="dot_pct",
                color_continuous_scale="RdYlGn_r",
                labels={"economy": "Economy Rate", "wickets": "Wickets",
                        "dot_pct": "Dot %"},
                size_max=25,
            )
            fig_sc.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3",
                xaxis=dict(gridcolor="#30363D"),
                yaxis=dict(gridcolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
                height=520,
            )
            st.plotly_chart(fig_sc, use_container_width=True)

    with tab2:
        section_header("Phase-Wise Economy Heatmap", icon="🗺️")
        fig_hm = viz.plot_bowling_economy_heatmap(phase_bowl, top_n=14)
        st.pyplot(fig_hm, use_container_width=True)
        plt.close("all")

        section_header("Powerplay Specialist Bowlers", badge="Overs 1-6", icon="⚡")
        fig_pp = px.scatter(
            pp_bowl.head(20), x="economy", y="wickets",
            size="overs", hover_name="bowler", color="dot_pct",
            color_continuous_scale="RdYlGn_r",
            labels={"economy": "PP Economy", "wickets": "PP Wickets",
                    "dot_pct": "Dot %"},
        )
        fig_pp.update_layout(
            paper_bgcolor="#161B22", plot_bgcolor="#161B22",
            font_color="#E6EDF3",
            xaxis=dict(gridcolor="#30363D"),
            yaxis=dict(gridcolor="#30363D"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_pp, use_container_width=True)

    with tab3:
        section_header("Dot Ball Specialists", icon="💤")
        col1, col2 = st.columns(2)
        with col1:
            fig_dots = px.bar(
                dots_df.head(15), x="dot_pct", y="bowler", orientation="h",
                color="economy",
                color_continuous_scale="RdYlGn_r",
                labels={"dot_pct": "Dot Ball %", "bowler": "", "economy": "Economy"},
            )
            fig_dots.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3",
                yaxis=dict(autorange="reversed", gridcolor="#30363D"),
                xaxis=dict(gridcolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_dots, use_container_width=True)
        with col2:
            st.dataframe(
                dots_df[["bowler", "overs", "wickets", "economy", "dot_pct"]]
                .head(20)
                .style.background_gradient(subset=["dot_pct"], cmap="YlGn")
                       .format({"dot_pct": "{:.1f}%", "economy": "{:.2f}"}),
                use_container_width=True, height=450,
            )

    with tab4:
        section_header("How Wickets Fall", icon="🎯")
        col1, col2 = st.columns([2, 1])
        with col1:
            fig_wt = viz.plot_wicket_types(wicket_types)
            st.pyplot(fig_wt, use_container_width=True)
            plt.close("all")
        with col2:
            st.dataframe(
                wicket_types.style.background_gradient(
                    subset=["count"], cmap="Purples"
                ),
                use_container_width=True, height=380,
            )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: TEAM ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🏆 Team Analytics":
    st.markdown("<h2 style='color:#00D4AA;'>🏆 Team Analytics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#7D8590;'>Win rates, momentum, toss analysis and head-to-head records</p>", unsafe_allow_html=True)

    win_pct, season_perf, toss_summary, toss_team, chase_df, h2h_matrix, home_adv = compute_team_data(filt_matches)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🏆 Win %", "📈 Momentum", "🎲 Toss", "⚔️ H2H Matrix", "🏠 Home Advantage"]
    )

    with tab1:
        col1, col2 = st.columns([3, 2])
        with col1:
            section_header("All-Time Win Percentages", icon="🏆")
            fig_ww = viz.plot_team_win_pct(win_pct)
            st.pyplot(fig_ww, use_container_width=True)
            plt.close("all")
        with col2:
            section_header("Chase vs Defend", icon="⚔️")
            focus = sel_team if sel_team != "All Teams" else teams[0]
            fig_cv = viz.plot_chasing_vs_defending(chase_df, focus)
            st.pyplot(fig_cv, use_container_width=True)
            plt.close("all")

            section_header("Win Stats Table", icon="📋")
            st.dataframe(
                win_pct[["team", "played", "wins", "win_pct"]]
                .style.background_gradient(subset=["win_pct"], cmap="YlGn")
                       .format({"win_pct": "{:.1f}%"}),
                use_container_width=True, height=250,
            )

    with tab2:
        section_header("Season-by-Season Momentum", icon="📈")
        season_teams = st.multiselect(
            "Select Teams to Compare:",
            teams, default=teams[:5], key="momentum_teams"
        )
        if season_teams:
            fig_trend = viz.plot_team_season_trends(season_perf, season_teams)
            st.pyplot(fig_trend, use_container_width=True)
            plt.close("all")

        # Wins heatmap
        section_header("Win Count Heatmap by Season", icon="🗺️")
        pivot_wins = season_perf.pivot_table(
            index="team", columns="season", values="wins", aggfunc="sum"
        ).fillna(0)
        fig_hm = px.imshow(
            pivot_wins,
            color_continuous_scale=["#0D1117", "#00D4AA", "#FFD700"],
            labels=dict(color="Wins"),
            aspect="auto",
        )
        fig_hm.update_layout(
            paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
            font_color="#E6EDF3",
            margin=dict(l=10, r=10, t=10, b=10),
            height=420,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with tab3:
        section_header("Toss Decision Impact", icon="🎲")
        col1, col2 = st.columns(2)
        with col1:
            fig_toss = viz.plot_toss_impact(toss_summary)
            st.pyplot(fig_toss, use_container_width=True)
            plt.close("all")
        with col2:
            section_header("Per-Team Toss Win Rate", icon="📊")
            fig_tt = px.bar(
                toss_team.sort_values("toss_win_pct", ascending=False).head(16),
                x="toss_win_pct", y="toss_winner",
                color="toss_decision",
                orientation="h",
                color_discrete_map={"bat": PALETTE["primary"], "field": PALETTE["secondary"]},
                labels={"toss_win_pct": "Win % after winning toss", "toss_winner": ""},
                barmode="group",
            )
            fig_tt.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3",
                yaxis=dict(gridcolor="#30363D"),
                xaxis=dict(gridcolor="#30363D"),
                legend=dict(bgcolor="#161B22", bordercolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_tt, use_container_width=True)

    with tab4:
        section_header("Head-to-Head Win Rate Matrix", icon="⚔️")
        st.caption("Cell value = row team's win % against column team")
        fig_h2h = viz.plot_team_vs_team_matrix(h2h_matrix)
        st.pyplot(fig_h2h, use_container_width=True)
        plt.close("all")

    with tab5:
        section_header("Home Ground Advantage", icon="🏠")
        col1, col2 = st.columns([3, 2])
        with col1:
            if not home_adv.empty:
                fig_home = px.bar(
                    home_adv.sort_values("home_advantage", ascending=False),
                    x="team", y="home_advantage",
                    color="home_advantage",
                    color_continuous_scale=["#F85149", "#FFD700", "#3FB950"],
                    labels={"home_advantage": "Home Advantage (%)", "team": ""},
                )
                fig_home.update_layout(
                    paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                    font_color="#E6EDF3", showlegend=False, coloraxis_showscale=False,
                    xaxis=dict(tickangle=-30, gridcolor="#30363D"),
                    yaxis=dict(gridcolor="#30363D"),
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_home, use_container_width=True)
        with col2:
            if not home_adv.empty:
                st.dataframe(
                    home_adv[["team", "home_win_pct", "away_win_pct", "home_advantage"]]
                    .style.background_gradient(subset=["home_advantage"], cmap="RdYlGn")
                           .format({c: "{:.1f}%" for c in ["home_win_pct", "away_win_pct", "home_advantage"]}),
                    use_container_width=True, height=380,
                )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: VENUE ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🏟️ Venue Analytics":
    st.markdown("<h2 style='color:#00D4AA;'>🏟️ Venue Analytics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#7D8590;'>Pitch profiles, scoring patterns and venue difficulty ratings</p>", unsafe_allow_html=True)

    venue_summary_df, high_scoring = compute_venue_data(filt_matches, filt_deliveries)

    tab1, tab2, tab3 = st.tabs(["🏟️ Venue Profiles", "📈 Scoring Trends", "🗺️ Phase Analysis"])

    with tab1:
        section_header("Venue Analysis — Score vs Bat-First Win %", icon="🏟️")
        fig_vs = viz.plot_venue_difficulty(venue_summary_df, top_n=15)
        st.pyplot(fig_vs, use_container_width=True)
        plt.close("all")

        col1, col2 = st.columns(2)
        with col1:
            section_header("Highest Scoring Grounds", icon="💥")
            fig_hs = px.bar(
                high_scoring, x="avg_match_score", y="venue", orientation="h",
                color="avg_match_score",
                color_continuous_scale=["#00D4AA", "#FFD700"],
                labels={"avg_match_score": "Avg Match Score", "venue": ""},
            )
            fig_hs.update_layout(
                paper_bgcolor="#161B22", plot_bgcolor="#161B22",
                font_color="#E6EDF3", showlegend=False, coloraxis_showscale=False,
                yaxis=dict(autorange="reversed", gridcolor="#30363D"),
                xaxis=dict(gridcolor="#30363D"),
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_hs, use_container_width=True)

        with col2:
            section_header("Pitch Classification", icon="🌱")
            if "pitch_type" in venue_summary_df.columns:
                pitch_counts = venue_summary_df["pitch_type"].value_counts().reset_index()
                pitch_counts.columns = ["pitch_type", "count"]
                fig_pt = px.pie(
                    pitch_counts, names="pitch_type", values="count",
                    color_discrete_sequence=[PALETTE["success"], PALETTE["primary"],
                                              PALETTE["secondary"], PALETTE["danger"]],
                    hole=0.5,
                )
                fig_pt.update_layout(
                    paper_bgcolor="#161B22",
                    font_color="#E6EDF3",
                    margin=dict(l=10, r=10, t=10, b=10),
                    legend=dict(bgcolor="#161B22"),
                )
                st.plotly_chart(fig_pt, use_container_width=True)

    with tab2:
        section_header("Venue Difficulty Ratings", icon="📊")
        from src.advanced_insights import venue_difficulty_rating
        diff_df = venue_difficulty_rating(filt_matches, filt_deliveries)
        fig_diff = px.bar(
            diff_df.sort_values("venue_difficulty_rating", ascending=False).head(12),
            x="venue_difficulty_rating", y="venue", orientation="h",
            color="avg_first_innings",
            color_continuous_scale=["#8250DF", "#FFD700"],
            hover_data=["avg_first_innings", "bat_first_win_pct", "pitch_type"],
            labels={"venue_difficulty_rating": "Batting Friendliness Score", "venue": ""},
        )
        fig_diff.update_layout(
            paper_bgcolor="#161B22", plot_bgcolor="#161B22",
            font_color="#E6EDF3", showlegend=False,
            yaxis=dict(autorange="reversed", gridcolor="#30363D"),
            xaxis=dict(gridcolor="#30363D"),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_diff, use_container_width=True)

        section_header("Venue Stats Table", icon="📋")
        display_cols = [c for c in ["venue", "matches", "avg_first_innings",
                                     "bat_first_win_pct", "pitch_type", "venue_difficulty"]
                        if c in venue_summary_df.columns]
        st.dataframe(
            venue_summary_df[display_cols]
            .style.background_gradient(subset=["avg_first_innings"], cmap="YlOrRd")
                   .format({"avg_first_innings": "{:.1f}", "bat_first_win_pct": "{:.1f}%"}),
            use_container_width=True, height=400,
        )

    with tab3:
        section_header("Phase-Wise Scoring at Major Venues", icon="🗺️")
        phase_venue = va.phase_runs_by_venue(filt_deliveries, filt_matches)
        top_venues_list = (
            filt_matches["venue"].value_counts().head(8).index.tolist()
        )
        phase_venue_top = phase_venue[phase_venue["venue"].isin(top_venues_list)]

        if not phase_venue_top.empty:
            pivot_pv = phase_venue_top.pivot_table(
                index="venue", columns="phase",
                values="avg_runs_per_ball", aggfunc="mean"
            )
            fig_pv = px.imshow(
                pivot_pv,
                color_continuous_scale=["#0D1117", "#FF6B35", "#FFD700"],
                labels=dict(color="Avg Runs/Ball"),
                aspect="auto",
                text_auto=".3f",
            )
            fig_pv.update_layout(
                paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
                font_color="#E6EDF3",
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig_pv, use_container_width=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: ADVANCED METRICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "⚡ Advanced Metrics":
    st.markdown("<h2 style='color:#00D4AA;'>⚡ Advanced Cricket Metrics</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#7D8590;'>Custom-built metrics for professional-grade player evaluation</p>", unsafe_allow_html=True)

    finishers, consistency, aggression, bowl_impact, death_bowl, pp_bat, clutch = compute_metrics(
        filt_deliveries, filt_matches
    )

    tab1, tab2, tab3 = st.tabs(["🏏 Batting Metrics", "🎯 Bowling Metrics", "🔍 Player Similarity"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            section_header("Finisher Index", badge="Custom Metric", icon="🔥")
            st.caption("Measures ability to score fast & frequently in death overs")
            if not finishers.empty:
                fig_fi = viz.plot_metrics_comparison(
                    finishers, "finisher_index", "batsman",
                    "Finisher Index — Top Death-Over Batsmen"
                )
                st.pyplot(fig_fi, use_container_width=True)
                plt.close("all")

        with col2:
            section_header("Aggression Index", badge="Custom Metric", icon="💥")
            st.caption("Boundary density + strike rate composite")
            if not aggression.empty:
                fig_ai = viz.plot_metrics_comparison(
                    aggression, "aggression_index", "batsman",
                    "Aggression Index — Most Explosive Batsmen"
                )
                st.pyplot(fig_ai, use_container_width=True)
                plt.close("all")

        col3, col4 = st.columns(2)
        with col3:
            section_header("Consistency Score", badge="Custom Metric", icon="📊")
            st.caption("How evenly spread a batsman's runs are across innings")
            if not consistency.empty:
                fig_cs = viz.plot_metrics_comparison(
                    consistency, "consistency_score", "batsman",
                    "Consistency Score — Most Reliable Batsmen"
                )
                st.pyplot(fig_cs, use_container_width=True)
                plt.close("all")

        with col4:
            section_header("Clutch Performance Score", badge="Custom Metric", icon="🧊")
            st.caption("Performance ratio in close matches vs overall")
            if not clutch.empty and "batsman" in clutch.columns:
                fig_cp = viz.plot_metrics_comparison(
                    clutch, "clutch_score", "batsman",
                    "Clutch Score — Performs Under Pressure"
                )
                st.pyplot(fig_cp, use_container_width=True)
                plt.close("all")

        # Powerplay impact
        section_header("Powerplay Impact Score", badge="Custom Metric", icon="⚡")
        st.caption("SR + boundary density in overs 1-6")
        if not pp_bat.empty:
            fig_pp = viz.plot_metrics_comparison(
                pp_bat, "pp_impact", "batsman",
                "Powerplay Impact — Best PP Batsmen"
            )
            st.pyplot(fig_pp, use_container_width=True)
            plt.close("all")

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            section_header("Bowling Impact Score", badge="Custom Metric", icon="🎯")
            st.caption("Wickets × (1/economy) × dot% × (1/wicket_interval)")
            if not bowl_impact.empty:
                fig_bi = viz.plot_metrics_comparison(
                    bowl_impact, "bowling_impact", "bowler",
                    "Bowling Impact Score"
                )
                st.pyplot(fig_bi, use_container_width=True)
                plt.close("all")

        with col2:
            section_header("Death Over Bowling Score", badge="Custom Metric", icon="🔥")
            st.caption("Economy + wicket rate in overs 16-20")
            if not death_bowl.empty:
                fig_db = viz.plot_metrics_comparison(
                    death_bowl, "death_score", "bowler",
                    "Death Bowling Score"
                )
                st.pyplot(fig_db, use_container_width=True)
                plt.close("all")

    with tab3:
        section_header("Player Similarity Engine", icon="🔍")
        st.caption("Find statistically similar players using feature-vector distance")

        col1, col2, col3 = st.columns(3)
        with col1:
            sim_role = st.radio("Role:", ["batsman", "bowler"], horizontal=True)
        with col2:
            all_players = (
                _safe_col(filt_deliveries, "batsman").dropna().unique().tolist()
                if sim_role == "batsman"
                else _safe_col(filt_deliveries, "bowler").dropna().unique().tolist()
            )
            sim_player = st.selectbox("Find similar to:", sorted(all_players))
        with col3:
            sim_n = st.slider("Top N similar:", 3, 10, 5)

        if st.button("🔍 Find Similar Players", type="primary"):
            sim_df = ai.player_similarity(filt_deliveries, sim_player, sim_role, sim_n)
            if "error" not in sim_df.columns:
                section_header(f"Players Similar to {sim_player}", icon="👥")
                player_col = "batsman" if sim_role == "batsman" else "bowler"

                for _, row in sim_df.iterrows():
                    sim_score = row.get("similarity_score", 0)
                    st.markdown(f"""
                    <div class='match-insight'>
                        <div style='display:flex; justify-content:space-between;'>
                            <div class='player-name'>🏏 {row[player_col]}</div>
                            <div style='color:#00D4AA; font-weight:700;'>
                                {sim_score:.1f}% similar
                            </div>
                        </div>
                        <div class='player-stat' style='margin-top:4px;'>
                            {" · ".join([f"<span>{k.replace('_',' ').title()}:</span> {v:.1f}"
                                         for k, v in row.items()
                                         if k not in [player_col, "similarity_score", "similarity_distance"]])}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.error(sim_df["error"].iloc[0])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PAGE: PREDICTIONS & INSIGHTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "🔮 Predictions & Insights":
    st.markdown("<h2 style='color:#00D4AA;'>🔮 Predictions & Smart Insights</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#7D8590;'>Win probability, Fantasy XI recommendation and chase success rates</p>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        ["📊 Win Probability", "🌟 Fantasy XI", "🎯 Chase Analysis"]
    )

    with tab1:
        section_header("Ball-by-Ball Win Probability", icon="📊")
        st.caption("Statistical model based on CRR vs RRR differential and wickets in hand")

        all_matches = filt_matches[filt_matches["winner"].notna()].sort_values("date", ascending=False)
        match_options = {
            f"{row['team1']} vs {row['team2']} ({row['season']}) — #{row['id']}": row["id"]
            for _, row in all_matches.head(100).iterrows()
        }
        sel_match_label = st.selectbox("Select Match:", list(match_options.keys()))
        sel_match_id = match_options[sel_match_label]

        wp_df = ai.predict_win_probability(filt_deliveries, sel_match_id)
        if not wp_df.empty:
            match_info = filt_matches[filt_matches["id"] == sel_match_id].iloc[0]
            chasing_team = filt_deliveries[
                (filt_deliveries["match_id"] == sel_match_id) &
                (filt_deliveries["inning"] == 2)
            ]["batting_team"].iloc[0] if len(filt_deliveries[filt_deliveries["match_id"] == sel_match_id]) > 0 else "Team 2"

            col1, col2, col3 = st.columns(3)
            with col1:
                kpi_card("Chasing Team", chasing_team, icon="🏃")
            with col2:
                kpi_card("Winner", str(match_info.get("winner", "N/A")), icon="🏆")
            with col3:
                final_prob = wp_df["win_prob"].iloc[-1]
                kpi_card("Final Win Prob", f"{final_prob:.1%}", icon="📊")

            st.markdown("<br>", unsafe_allow_html=True)
            fig_wp = viz.plot_win_probability(wp_df, sel_match_label.split("—")[0])
            st.pyplot(fig_wp, use_container_width=True)
            plt.close("all")

            # Run Progression
            section_header("Run Progression", icon="📈")
            fig_rp = viz.plot_scoring_progression(
                filt_deliveries, sel_match_id, sel_match_label.split("—")[0]
            )
            st.pyplot(fig_rp, use_container_width=True)
            plt.close("all")
        else:
            st.warning("No second-innings data found for this match.")

    with tab2:
        section_header("Fantasy XI Recommendation", icon="🌟")
        st.caption("Role-balanced team built on per-match fantasy points across batting & bowling")

        f11_season = st.selectbox(
            "Pick season:", ["All Seasons"] + [str(s) for s in get_seasons(filt_matches)],
            key="f11_season"
        )
        season_arg = int(f11_season) if f11_season != "All Seasons" else None

        fantasy_df = ai.recommend_fantasy_xi(filt_deliveries, filt_matches, season=season_arg)

        if not fantasy_df.empty:
            role_colors = {
                "Batsman": PALETTE["primary"],
                "Bowler": PALETTE["secondary"],
                "All-rounder": PALETTE["accent"],
            }
            for i, (_, player) in enumerate(fantasy_df.iterrows()):
                role_col = role_colors.get(player["role"], PALETTE["muted"])
                st.markdown(f"""
                <div class='player-card'>
                    <div style='display:flex; align-items:center; gap:12px;'>
                        <div style='background:{role_col}22; color:{role_col};
                                    border:1px solid {role_col}44;
                                    border-radius:6px; padding:4px 10px;
                                    font-size:0.75rem; font-weight:700;
                                    min-width:90px; text-align:center;'>
                            {player['role']}
                        </div>
                        <div>
                            <div class='player-name'>
                                #{i+1} — {player['player']}
                            </div>
                            <div class='player-stat'>
                                <span>Fantasy Pts/Match:</span> {player['total_fantasy_pts']:.1f}
                                &nbsp;·&nbsp; 
                                <span>Bat:</span> {player['bat_pts']:.1f}
                                &nbsp;·&nbsp; 
                                <span>Bowl:</span> {player['bowl_pts']:.1f}
                            </div>
                        </div>
                        <div style='margin-left:auto; font-size:1.8rem;
                                    color:{role_col}; font-weight:800;'>
                            {player['total_fantasy_pts']:.0f}
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Role distribution
            role_counts = fantasy_df["role"].value_counts().reset_index()
            role_counts.columns = ["role", "count"]
            fig_rc = px.pie(
                role_counts, names="role", values="count",
                color="role",
                color_discrete_map=role_colors,
                hole=0.6,
            )
            fig_rc.update_layout(
                paper_bgcolor="#161B22", font_color="#E6EDF3",
                margin=dict(l=10, r=10, t=10, b=10),
                legend=dict(bgcolor="#161B22"),
                height=280,
            )
            st.plotly_chart(fig_rc, use_container_width=True)

    with tab3:
        section_header("Chase Success Rate by Target Range", icon="🎯")
        chase_success = ai.historical_chase_success_rate(filt_matches, filt_deliveries)

        fig_chase = px.bar(
            chase_success, x="target_bucket", y="chase_success_pct",
            text="chase_success_pct",
            color="chase_success_pct",
            color_continuous_scale=["#F85149", "#FFD700", "#3FB950"],
            labels={"chase_success_pct": "Chase Success %", "target_bucket": "Target Range"},
        )
        fig_chase.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_chase.update_layout(
            paper_bgcolor="#0D1117", plot_bgcolor="#161B22",
            font_color="#E6EDF3", showlegend=False, coloraxis_showscale=False,
            xaxis=dict(gridcolor="#30363D"),
            yaxis=dict(gridcolor="#30363D", range=[0, 100]),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig_chase, use_container_width=True)

        st.dataframe(
            chase_success.style.background_gradient(
                subset=["chase_success_pct"], cmap="RdYlGn"
            ).format({"chase_success_pct": "{:.1f}%"}),
            use_container_width=True,
        )
