# 🏏 IPL Analytics Hub

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.17+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A professional-grade IPL cricket intelligence platform built with Python**

[Features](#-features) · [Quick Start](#-quick-start) · [Dashboard](#-dashboard-pages) · [Metrics](#-custom-metrics) · [Structure](#-project-structure)

</div>

---

## 📌 Overview

IPL Analytics Hub is a **full-stack sports analytics platform** designed to deliver professional-quality insights from IPL match and delivery data. It goes beyond simple leaderboards to offer custom cricket metrics, phase-wise analysis, tactical insights, predictive tools, and a dark-themed interactive dashboard.

> Built to look and feel like a **real sports analytics product**, not a college project.

---

## ✨ Features

### 🏏 Batsman Analytics
| Feature | Description |
|---------|-------------|
| Career Stats | Runs, avg, SR, boundary%, dot%, 50s, 100s |
| Phase Breakdown | Powerplay / Middle / Death over performance |
| Wagon Wheel | Scoring zone heatmap across over buckets |
| Death Specialists | Ranked by death-over strike rate |
| PP Stars | Powerplay strike rate + boundary density treemap |
| Avg vs SR Scatter | Interactive bubble chart with boundary color encoding |

### 🎯 Bowler Analytics
| Feature | Description |
|---------|-------------|
| Career Stats | Wickets, economy, avg, dot%, wicket interval |
| Phase Heatmap | Economy rate heatmap by bowler × phase |
| PP Specialists | Most economical in overs 1-6 |
| Dot Ball Kings | Ranked by dot ball percentage |
| Wicket Types | Dismissal type donut chart |

### 🏆 Team Analytics
| Feature | Description |
|---------|-------------|
| Win % Lollipop | All-time win rates per franchise |
| Season Momentum | Multi-team win% trend lines across seasons |
| Toss Impact | Bat/field decision win rate analysis |
| H2H Matrix | Color-coded head-to-head win rate grid |
| Chase vs Defend | Per-team split of chasing vs defending success |
| Home Advantage | Quantified home ground benefit |
| Win Count Heatmap | Season × Team wins density map |

### 🏟️ Venue Analytics
| Feature | Description |
|---------|-------------|
| Score vs Win% | Scatter of avg first innings vs bat-first win% |
| Pitch Classification | Batting Paradise / Bowler's Heaven auto-labelling |
| Difficulty Rating | Composite score of run-scoring ease |
| Phase Heatmap | Avg runs/ball by venue × phase |
| Highest Scoring | Top N grounds by total match score |

### ⚡ Advanced Custom Metrics
| Metric | Formula |
|--------|---------|
| **Finisher Index** | `(Death SR / League Avg Death SR) × (Death Runs / Total Runs × 1000)` |
| **Consistency Score** | `100 - CoefficiationOfVariation(innings_runs)` |
| **Aggression Index** | `(Boundary% × 2 + SR/100) / 3` |
| **Clutch Score** | `avg_in_close_matches / overall_avg × 100` |
| **Powerplay Impact** | `(PP SR / Avg SR) × (1 + boundary%)` |
| **Bowling Impact** | `wickets × (1/economy) × dot% × (1/wicket_interval)` |
| **Death Bowl Score** | `wicket_rate × 2 - economy + dot%×10` |
| **Venue Difficulty** | `batting_friendliness × 0.6 + competitiveness × 0.4` |

### 🔮 Predictions & Insights
- **Ball-by-ball Win Probability** — CRR vs RRR differential model with wicket factor
- **Fantasy XI Builder** — Role-balanced team recommendation using per-match fantasy points
- **Player Similarity Engine** — Euclidean distance on stat feature vectors
- **Chase Success Analysis** — Historical chase rates by target range

---

## 🚀 Quick Start

### 1. Clone / Setup
```bash
git clone <your-repo-url>
cd cric_analysis
pip install -r requirements.txt
```

### 2. Add Data
Download IPL datasets from Kaggle:
- [IPL Complete Dataset (2008-2022)](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)

Place the files:
```
cric_analysis/
└── data/
    ├── matches.csv
    └── deliveries.csv
```

### 3. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

---

## 📊 Dashboard Pages

```
🏠 Overview          → KPI cards, season trends, run explosion, phase scoring
🏏 Batsman Analytics → Career stats, phase breakdown, wagon wheel, death/PP specialists  
🎯 Bowler Analytics  → Career stats, phase heatmap, dot specialists, wicket types
🏆 Team Analytics    → Win%, momentum, toss analysis, H2H matrix, home advantage
🏟️ Venue Analytics   → Pitch profiles, difficulty rating, scoring heatmaps
⚡ Advanced Metrics  → All 8 custom cricket metrics + player similarity engine
🔮 Predictions       → Win probability, Fantasy XI, chase success analysis
```

---

## 🗂️ Project Structure

```
cric_analysis/
│
├── data/                    # Raw datasets (add your CSVs here)
│   └── processed/           # Cached/processed outputs
│
├── src/                     # Core analytics library
│   ├── __init__.py
│   ├── data_loader.py       # CSV loading, schema validation, team name normalization
│   ├── data_cleaner.py      # Cleaning pipeline, feature derivation
│   ├── utils.py             # Shared helpers, team colors, cricket formulas
│   ├── metrics.py           # 8 custom cricket metrics
│   ├── player_analytics.py  # Batsman + bowler analysis functions
│   ├── team_analytics.py    # Team-level insights
│   ├── venue_analytics.py   # Venue stats and pitch classification
│   ├── advanced_insights.py # Win prediction, Fantasy XI, similarity
│   └── visualizations.py   # All chart generators (matplotlib + seaborn)
│
├── dashboard/
│   └── app.py               # Streamlit multi-page dashboard
│
├── assets/
│   └── style.css            # Custom dark sports UI CSS
│
├── notebooks/               # Jupyter EDA notebooks
│
├── requirements.txt
└── README.md
```

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Statistics | SciPy |
| Styling | Custom CSS (dark cricket theme) |

---

## 📈 Data Pipeline

```
matches.csv + deliveries.csv
        │
        ▼
data_loader.py        ← Schema validation, team name normalization
        │
        ▼
data_cleaner.py       ← Feature engineering (phases, boundaries, is_legal)
        │
        ┌──────────────────────────────────────┐
        ▼                                      ▼
player_analytics.py               team_analytics.py
venue_analytics.py                metrics.py
        │                                      │
        └──────────────┬───────────────────────┘
                       ▼
              visualizations.py
                       │
                       ▼
              dashboard/app.py    ← Streamlit UI
```

---

## 🔮 Future Improvements

- [ ] **Machine Learning predictions** — XGBoost/LightGBM win prediction model
- [ ] **Player form index** — Rolling 5-match performance window
- [ ] **Auction value estimator** — Fantasy auction price model
- [ ] **Network graph** — Player partnership connectivity visualization
- [ ] **Real-time data** — Live match scraping integration
- [ ] **Export reports** — PDF report generation per team/player
- [ ] **Player career arcs** — Peak year detection with aging curves
- [ ] **Umpire bias analysis** — Decision patterns per umpire

---

## 📋 Dataset Notes

The project supports the standard Kaggle IPL dataset structure:

**matches.csv** columns: `id, season, city, date, team1, team2, toss_winner, toss_decision, result, winner, win_by_runs, win_by_wickets, player_of_match, venue`

**deliveries.csv** columns: `match_id, inning, batting_team, bowling_team, over, ball, batsman, non_striker, bowler, batsman_runs, extra_runs, total_runs, player_dismissed, dismissal_kind`

The loader handles:
- Multiple dataset versions (2008–2022+)
- Franchise renaming (Delhi Daredevils → Delhi Capitals, etc.)
- Missing values and data type normalization

---

## 🤝 Contributing

Pull requests welcome! For major changes, open an issue first.

---

## 📄 License

MIT License — free for personal and commercial use.

---

<div align="center">

**Made with 🏏 and Python**

*IPL Analytics Hub — Because cricket deserves professional data science*

</div>
