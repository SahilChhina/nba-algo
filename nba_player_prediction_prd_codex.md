# NBA Player Performance Prediction Algorithm PRD

## Project Name

**CourtEdge: NBA Player Performance Forecasting Engine**

## Purpose of This Document

This document is a handoff-ready Product Requirements Document and technical build plan for Codex or another coding agent. The goal is to build an NBA player performance prediction system that forecasts player stat outcomes using historical performance, recent form, matchup context, opponent defensive tendencies, team style, rest, minutes, and advanced machine learning models.

The system should compare model projections against reference sportsbook lines for model evaluation and calibration only. It should not provide gambling recommendations, automated betting, or sportsbook account integration.

---

# 1. Product Overview

CourtEdge is a machine learning-powered NBA player projection engine. It predicts individual player stat outcomes for upcoming games using a combination of:

- Recent player form
- Season-long averages
- Rolling averages
- Matchup history
- Opponent defensive rating
- Opponent pace
- Team defensive style
- Player minutes trends
- Player usage trends
- Home/away context
- Rest and back-to-back context
- Position and role-based defensive matchups
- Historical player performance against the same opponent

The first version should produce projections for:

- Points
- Rebounds
- Assists
- Three-pointers made
- Points + Rebounds + Assists

The long-term version can expand to:

- Steals
- Blocks
- Turnovers
- Fantasy points
- Points + Assists
- Points + Rebounds
- Rebounds + Assists
- Steals + Blocks

---

# 2. Problem Statement

Basic player projections often rely too heavily on simple averages such as last 5 games, last 10 games, or season average. These methods ignore important basketball context.

A player’s performance can change significantly based on:

- Whether they are playing more or fewer minutes recently
- Whether their shot attempts have increased
- Whether key teammates are injured
- Whether they are facing a strong defensive team
- Whether the opponent allows high three-point volume
- Whether the opponent forces star players to pass
- Whether the opponent has a defender who historically performs well against the player
- Whether the player is on a back-to-back
- Whether the game pace is high or low
- Whether the player historically performs well against the opponent

The purpose of this project is to create a more advanced prediction engine that uses statistical forecasting and machine learning to produce context-aware NBA player stat projections.

---

# 3. Product Goals

## Primary Goal

Build a machine learning model that predicts NBA player stat outcomes more accurately than simple baselines.

The model should be evaluated against:

- Season average
- Last 5 game average
- Last 10 game average
- Last 20 game average
- Weighted average model
- ARIMA time-series baseline
- XGBoost contextual model
- Ensemble model

## Secondary Goals

The system should:

- Generate pre-game player projections
- Compare model projections to reference market lines for evaluation
- Store historical predictions and actual outcomes
- Backtest predictions over previous NBA games
- Display model error metrics
- Explain why the model predicted a certain number
- Show top positive and negative prediction factors
- Be clean enough for a GitHub portfolio project
- Be modular enough for future dashboard or API development

---

# 4. Scope

## MVP Scope

The MVP should include:

1. Historical NBA player game logs
2. Historical NBA team game logs
3. Player rolling averages
4. Team and opponent defensive features
5. Matchup history features
6. Home/away features
7. Rest-day and back-to-back features
8. Baseline models
9. ARIMA baseline model
10. XGBoost regression models
11. Rolling backtesting
12. Model evaluation reports
13. Prediction output table
14. Streamlit dashboard

## Out of Scope for MVP

Do not include the following in the first version:

- Automated betting
- Sportsbook account integration
- Real-time wager placement
- Live odds scraping
- User authentication
- Mobile app
- Complex frontend
- Paid data APIs
- Real-time injury feeds
- Real-time starting lineup confirmation
- Computer vision or tracking data
- Play-by-play defender matchup model

---

# 5. Responsible Use Boundary

This project should be framed as a sports analytics and machine learning project.

The system must not:

- Tell the user to place a bet
- Use language like “guaranteed,” “lock,” or “free money”
- Automate betting
- Connect to sportsbook accounts
- Encourage wagering
- Present outputs as financial advice

Acceptable phrasing:

> The model projection is 24.8 points. The reference line is 22.5. The projection gap is +2.3. This is for model evaluation only.

Unacceptable phrasing:

> Bet the over. This is a lock.

---

# 6. Target Users

## Primary User

A data science or software engineering student building a portfolio-level sports analytics project.

## Secondary Users

- Basketball analytics learners
- Fantasy basketball users
- Recruiters reviewing machine learning projects
- Developers interested in time-series and tabular ML
- Sports analytics hobbyists

---

# 7. Core User Stories

## User Story 1: Generate a Player Projection

As a user, I want to select a player, opponent, game date, and stat category so that I can generate a projected stat line.

### Acceptance Criteria

- User can select a player
- User can select a game or opponent
- User can select a stat category
- System returns a projected value
- System returns a confidence range
- System returns top prediction drivers

---

## User Story 2: Compare Projection to Reference Line

As a user, I want to enter or load a reference line so that I can compare the model projection to an external benchmark.

### Acceptance Criteria

- User can input a reference line manually
- System calculates the gap between model projection and line
- System stores projection, line, and actual result after the game
- System does not recommend a bet

---

## User Story 3: Evaluate Model Accuracy

As a user, I want to backtest the model on previous NBA games so that I can measure whether it performs better than simple averages.

### Acceptance Criteria

- System calculates MAE
- System calculates RMSE
- System calculates prediction bias
- System compares XGBoost to baselines
- System uses time-aware validation
- System avoids data leakage

---

## User Story 4: Explain Prediction

As a user, I want to understand why a model predicted a certain stat value.

### Acceptance Criteria

- System shows top positive factors
- System shows top negative factors
- System uses SHAP or feature importance
- System explains outputs in plain English

---

# 8. Data Requirements

## 8.1 Player Game Log Data

Each player-game row should include:

- Player ID
- Player name
- Team
- Opponent
- Game date
- Home/away
- Minutes
- Points
- Rebounds
- Assists
- Three-pointers made
- Three-point attempts
- Field goals made
- Field goal attempts
- Free throws made
- Free throw attempts
- Steals
- Blocks
- Turnovers
- Plus/minus
- Personal fouls

## 8.2 Team Game Data

Each team-game row should include:

- Team
- Opponent
- Game date
- Points scored
- Points allowed
- Pace
- Offensive rating
- Defensive rating
- Field goal percentage allowed
- Three-point attempts allowed
- Three-pointers made allowed
- Rebounds allowed
- Assists allowed
- Turnovers forced
- Defensive rebounds
- Offensive rebounds

## 8.3 Schedule Data

Schedule data should include:

- Game date
- Home team
- Away team
- Season
- Game ID
- Days of rest for each team
- Back-to-back flag

## 8.4 Optional Reference Line Data

Reference line data should include:

- Game date
- Player
- Team
- Opponent
- Stat type
- Reference line
- Actual result
- Source label, if manually stored
- Closing/opening line indicator, if available

This should be used only for model benchmarking.

---

# 9. Feature Engineering

## 9.1 Rolling Player Features

For each player and stat, calculate:

- Last 3 game average
- Last 5 game average
- Last 10 game average
- Last 20 game average
- Season average
- Rolling standard deviation
- Rolling median
- Rolling max
- Rolling min

Important: rolling features must only use games before the target game.

Example:

```python
player_points_l5 = average(points from previous 5 games only)
```

Do not include the current game in the rolling window.

---

## 9.2 Weighted Average Baseline

Create a weighted average baseline using:

- Last 5 games
- Last 20 games
- Season average
- Matchup history

Initial formula:

```python
weighted_projection = (
    0.40 * last_5_average +
    0.30 * last_20_average +
    0.20 * season_average +
    0.10 * matchup_average
)
```

This model should be treated as a baseline and as a feature for XGBoost.

The weights can later be optimized using validation data.

---

## 9.3 Recent Form Features

Create features that capture whether a player is trending up or down.

Examples:

```python
points_l5_minus_season = points_l5 - points_season
minutes_l5_minus_season = minutes_l5 - minutes_season
fga_l5_minus_season = fga_l5 - fga_season
usage_l5_minus_season = usage_l5 - usage_season
three_pa_l5_minus_season = three_pa_l5 - three_pa_season
```

These features help detect role changes.

---

## 9.4 Minutes and Role Features

Minutes are one of the most important drivers of player stats.

Required features:

- Minutes last 3 games
- Minutes last 5 games
- Minutes last 10 games
- Minutes last 20 games
- Season average minutes
- Minutes standard deviation
- Previous game minutes
- Minutes trend
- Starter flag, if available
- Recent games started count, if available

Example:

```python
minutes_trend = minutes_l5 - minutes_season
```

---

## 9.5 Usage Proxy Features

If true usage rate is unavailable, create a usage proxy.

Recommended formula:

```python
usage_proxy = FGA + 0.44 * FTA + TOV + AST
```

Features:

- Usage proxy last 5
- Usage proxy last 10
- Usage proxy last 20
- Usage proxy season
- Usage proxy trend
- Usage proxy volatility

---

## 9.6 Shot Profile Features

For points and threes, create shot profile features.

Features:

- Field goal attempts last 5
- Field goal attempts season
- Three-point attempts last 5
- Three-point attempts season
- Free throw attempts last 5
- Free throw attempts season
- Three-point attempt rate
- Free throw attempt rate
- Points per field goal attempt
- Three-point percentage last 20
- Field goal percentage last 20

---

## 9.7 Opponent Defensive Features

Opponent defensive context should include:

- Opponent defensive rating
- Opponent pace
- Opponent points allowed
- Opponent rebounds allowed
- Opponent assists allowed
- Opponent three-pointers allowed
- Opponent field goal percentage allowed
- Opponent three-point percentage allowed
- Opponent free throw attempts allowed
- Opponent turnovers forced
- Opponent defensive rebound percentage, if available

---

## 9.8 Matchup History Features

For each player versus opponent:

- Current season average versus opponent
- Last 3 games versus opponent
- Last 5 games versus opponent
- Career average versus opponent
- Matchup stat difference from season average
- Number of previous matchups available

Example:

```python
matchup_points_diff = matchup_points_avg - player_points_season
```

If there are fewer than 3 previous matchups, reduce reliance on this feature.

Add a feature:

```python
matchup_sample_size
```

This tells the model how reliable the matchup average is.

---

## 9.9 Game Environment Features

Create features for game context.

Features:

- Home game flag
- Away game flag
- Player team rest days
- Opponent rest days
- Is back-to-back
- Opponent is on back-to-back
- Combined pace estimate
- Team pace
- Opponent pace
- Month of season
- Early/mid/late season flag

Example:

```python
combined_pace = (team_pace + opponent_pace) / 2
```

---

## 9.10 Defensive Style Proxy Features

Some defensive styles can be approximated using team stats.

Examples:

### Three-Point Allowing Defense

```python
opponent_allows_high_3pa = opponent_3pa_allowed > league_average_3pa_allowed
```

### Pass-Forcing Defense

A team may force stars to pass if:

- Opponent allows fewer points to primary scorers
- Opponent allows higher assists
- Opponent collapses on drives
- Opponent gives up above-average assists

MVP proxy:

```python
opponent_pass_funnel = (
    opponent_assists_allowed > league_average_assists_allowed
    and opponent_points_allowed < league_average_points_allowed
)
```

### Rebound Weakness

```python
opponent_rebound_weakness = opponent_rebounds_allowed - league_average_rebounds_allowed
```

### Slow-Pace Defense

```python
opponent_slow_pace = opponent_pace < league_average_pace
```

---

# 10. Modeling Plan

## 10.1 Baseline Models

Build these first before ML.

### Baseline 1: Season Average

Prediction equals player season average.

### Baseline 2: Last 5 Average

Prediction equals player last 5 average.

### Baseline 3: Last 10 Average

Prediction equals player last 10 average.

### Baseline 4: Last 20 Average

Prediction equals player last 20 average.

### Baseline 5: Weighted Average

Prediction uses custom weighted formula.

### Baseline 6: ARIMA

Use ARIMA as a player-specific time-series baseline.

ARIMA should be used as a benchmark, not the main model, because it does not naturally understand matchup context.

---

## 10.2 Main Model: XGBoost Regression

Use XGBoost regression as the main model because this is a tabular prediction problem with nonlinear interactions.

Train separate models for each stat:

```text
xgb_points_model
xgb_rebounds_model
xgb_assists_model
xgb_threes_model
xgb_pra_model
```

Why separate models?

- Points are driven by shot volume, usage, and opponent scoring defense
- Rebounds are driven by minutes, position, pace, and opponent rebounding weakness
- Assists are driven by role, usage, pace, and defensive style
- Threes are driven by three-point attempts and opponent perimeter defense

---

## 10.3 Ensemble Model

After the XGBoost model works, build an ensemble.

Initial ensemble formula:

```python
ensemble_prediction = (
    0.60 * xgboost_prediction +
    0.20 * weighted_average_prediction +
    0.10 * arima_prediction +
    0.10 * matchup_adjusted_prediction
)
```

Later, optimize weights using validation data.

---

## 10.4 Future Model Options

After MVP, consider:

- LightGBM
- CatBoost
- Quantile regression
- Bayesian regression
- Neural network
- LSTM
- Transformer time-series model
- Player archetype clustering
- Hierarchical model by player/team/stat type

---

# 11. Training Dataset Design

Each training row should represent:

```text
one player + one game + one prediction target
```

Example row:

```text
Player: Jayson Tatum
Opponent: Miami Heat
Game Date: 2025-01-15
Target: Points
Features: all data available before game
Label: actual points scored in game
```

Important:

The model must only use pre-game information.

Do not use:

- Current game minutes
- Current game field goal attempts
- Current game usage
- Final score
- Post-game injury reports
- Any feature only known after the game starts

---

# 12. Data Leakage Rules

Data leakage prevention is critical.

## Rules

1. Sort all games chronologically.
2. Use `.shift(1)` before calculating rolling features.
3. Never include the current game in rolling averages.
4. Use only previous games for matchup history.
5. Use only pre-game schedule data.
6. Do not use target game box score data.
7. Use time-based validation, not random split.
8. Validate that no future dates appear in training features.

Example rolling calculation:

```python
df["points_l5"] = (
    df.groupby("player_id")["points"]
      .shift(1)
      .rolling(5)
      .mean()
)
```

This may need adjustment because rolling after groupby must preserve correct indexing.

---

# 13. Evaluation Plan

## 13.1 Regression Metrics

Use:

- MAE
- RMSE
- Bias
- Median absolute error
- R-squared as secondary metric
- Error by stat type
- Error by player
- Error by team
- Error by month
- Error by home/away
- Error by rest days

Primary metric:

```text
MAE
```

MAE is easy to interpret. If the points model MAE is 4.1, it means the model is off by 4.1 points on average.

---

## 13.2 Baseline Comparison

Compare XGBoost and ensemble models against:

- Season average
- Last 5 average
- Last 10 average
- Last 20 average
- Weighted average
- ARIMA

The model is successful only if it consistently beats these baselines in rolling backtests.

---

## 13.3 Rolling Backtest

Use time-based validation.

Example:

```text
Train: October - December
Validate: January

Train: October - January
Validate: February

Train: October - February
Validate: March
```

Do not use random train/test split for final evaluation.

---

## 13.4 Reference Line Evaluation

If reference line data is available, evaluate:

- Model projection vs reference line
- Actual result vs reference line
- Model error vs line error
- How often model is closer than line
- Accuracy by stat category
- Accuracy by gap size
- Accuracy by player tier

This is for benchmarking only.

---

# 14. Prediction Output Format

Each prediction should return:

```json
{
  "player_name": "Anthony Edwards",
  "team": "MIN",
  "opponent": "DEN",
  "game_date": "2026-01-15",
  "stat": "points",
  "projection": 27.4,
  "confidence_low": 23.1,
  "confidence_high": 31.7,
  "reference_line": 25.5,
  "projection_gap": 1.9,
  "model_version": "xgb_points_v1",
  "top_positive_factors": [
    "Last 5 points average is above season average",
    "Minutes are trending upward",
    "Opponent allows above-average three-point attempts"
  ],
  "top_negative_factors": [
    "Opponent defensive rating is strong",
    "Opponent plays at a slow pace"
  ]
}
```

Do not include fields such as:

```json
{
  "recommended_bet": "over",
  "stake_size": 50,
  "confidence_lock": true
}
```

---

# 15. Confidence Range Design

The model should not output only a single point estimate.

MVP confidence range:

```python
confidence_low = prediction - model_mae
confidence_high = prediction + model_mae
```

Better future version:

```python
range_width = model_error + player_volatility + matchup_uncertainty
confidence_low = prediction - range_width
confidence_high = prediction + range_width
```

Factors that should widen confidence range:

- Player has volatile performances
- Player has limited recent games
- Player has no matchup history
- Player recently changed teams
- Player minutes are inconsistent
- Opponent lineup is uncertain

---

# 16. Explainability

Use SHAP values or XGBoost feature importance.

Each prediction should show:

- Top 5 positive drivers
- Top 5 negative drivers
- Plain-English explanation

Example explanation:

```text
The model projected 28.3 points because the player’s recent shot volume is above his season average, his minutes have increased over the last 5 games, and the opponent allows above-average three-point attempts. The projection is pulled down slightly because the opponent plays at a slower pace and has a top-10 defensive rating.
```

---

# 17. Feature Store Schema

The processed feature table should include:

```text
game_id
game_date
season
player_id
player_name
team
opponent
home_game
away_game
rest_days
is_back_to_back
opponent_rest_days
opponent_is_back_to_back

minutes_l3
minutes_l5
minutes_l10
minutes_l20
minutes_season
minutes_trend_l5

points_l3
points_l5
points_l10
points_l20
points_season
points_l5_minus_season

rebounds_l3
rebounds_l5
rebounds_l10
rebounds_l20
rebounds_season

assists_l3
assists_l5
assists_l10
assists_l20
assists_season

threes_made_l3
threes_made_l5
threes_made_l10
threes_made_l20
threes_made_season

fga_l5
fga_l10
fga_l20
fga_season
fta_l5
fta_l10
fta_l20
fta_season
three_pa_l5
three_pa_l10
three_pa_l20
three_pa_season

usage_proxy_l5
usage_proxy_l10
usage_proxy_l20
usage_proxy_season
usage_proxy_trend_l5

team_pace
opponent_pace
combined_pace
opponent_def_rating
opponent_points_allowed
opponent_rebounds_allowed
opponent_assists_allowed
opponent_threes_allowed
opponent_fg_pct_allowed
opponent_three_pct_allowed

matchup_points_avg
matchup_rebounds_avg
matchup_assists_avg
matchup_threes_avg
matchup_sample_size

target_points
target_rebounds
target_assists
target_threes
target_pra
```

---

# 18. Project Architecture

Recommended structure:

```text
nba-player-prediction/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── predictions/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_xgboost_training.ipynb
│   ├── 05_backtesting.ipynb
│   └── 06_error_analysis.ipynb
│
├── src/
│   ├── data/
│   │   ├── fetch_nba_data.py
│   │   ├── clean_player_logs.py
│   │   ├── clean_team_logs.py
│   │   └── build_schedule_features.py
│   │
│   ├── features/
│   │   ├── rolling_features.py
│   │   ├── usage_features.py
│   │   ├── matchup_features.py
│   │   ├── opponent_features.py
│   │   ├── rest_features.py
│   │   └── build_feature_table.py
│   │
│   ├── models/
│   │   ├── baseline_models.py
│   │   ├── arima_model.py
│   │   ├── xgboost_model.py
│   │   ├── ensemble_model.py
│   │   └── predict.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── backtest.py
│   │   ├── compare_to_lines.py
│   │   └── error_analysis.py
│   │
│   ├── explainability/
│   │   ├── shap_explainer.py
│   │   └── explanation_generator.py
│   │
│   └── app/
│       └── streamlit_app.py
│
├── models/
│   ├── points_model.pkl
│   ├── rebounds_model.pkl
│   ├── assists_model.pkl
│   ├── threes_model.pkl
│   └── pra_model.pkl
│
├── reports/
│   ├── model_performance.md
│   ├── baseline_comparison.md
│   └── feature_importance.md
│
├── tests/
│   ├── test_rolling_features.py
│   ├── test_no_data_leakage.py
│   ├── test_feature_table.py
│   └── test_predictions.py
│
├── requirements.txt
├── README.md
└── PRD.md
```

---

# 19. Recommended Tech Stack

## Language

- Python

## Data Processing

- pandas
- numpy

## NBA Data

- nba_api

## Machine Learning

- scikit-learn
- xgboost
- statsmodels

## Explainability

- shap

## Storage

MVP:

- CSV
- Parquet

Later:

- SQLite
- DuckDB
- PostgreSQL

## Dashboard

MVP:

- Streamlit

Later:

- FastAPI
- React
- PostgreSQL

---

# 20. Development Phases

## Phase 1: Data Collection

Build scripts to collect:

- Player game logs
- Team game logs
- Schedule data
- Box score data, if available

Deliverables:

- `fetch_nba_data.py`
- Raw data files in `/data/raw/`
- Data dictionary

Success Criteria:

- At least one full NBA season of player-game data is stored
- Data includes player, team, opponent, date, minutes, and core stats

---

## Phase 2: Data Cleaning

Build scripts to:

- Standardize dates
- Standardize team abbreviations
- Normalize player names
- Handle missing values
- Sort games chronologically
- Remove duplicate rows

Deliverables:

- `clean_player_logs.py`
- `clean_team_logs.py`
- Clean data in `/data/processed/`

Success Criteria:

- One clean player-game dataset
- One clean team-game dataset
- No duplicate player-game rows

---

## Phase 3: Feature Engineering

Build feature scripts for:

- Rolling averages
- Recent form
- Usage proxy
- Minutes trends
- Opponent defensive stats
- Rest features
- Matchup history

Deliverables:

- `rolling_features.py`
- `usage_features.py`
- `matchup_features.py`
- `opponent_features.py`
- `rest_features.py`
- `build_feature_table.py`

Success Criteria:

- Feature table is generated
- No future data leakage
- Target columns are correctly separated

---

## Phase 4: Baseline Models

Build baseline models:

- Season average
- Last 5 average
- Last 10 average
- Last 20 average
- Weighted average
- ARIMA

Deliverables:

- `baseline_models.py`
- `arima_model.py`
- Baseline performance report

Success Criteria:

- Each baseline produces predictions
- MAE and RMSE are calculated
- Baselines are stored for comparison

---

## Phase 5: XGBoost Models

Train separate XGBoost models for:

- Points
- Rebounds
- Assists
- Threes
- PRA

Deliverables:

- `xgboost_model.py`
- Saved model files
- Feature importance report

Success Criteria:

- XGBoost beats simple averages in rolling validation
- Model outputs are reproducible
- Feature importance is generated

---

## Phase 6: Backtesting

Build rolling backtest system.

Deliverables:

- `backtest.py`
- Backtest output table
- Model performance report

Success Criteria:

- Train/test split is time-based
- No random split for final evaluation
- Backtest compares all models fairly

---

## Phase 7: Explainability

Add prediction explanations.

Deliverables:

- `shap_explainer.py`
- `explanation_generator.py`

Success Criteria:

- Prediction includes top positive and negative factors
- Explanations are readable
- Explanations are generated automatically

---

## Phase 8: Dashboard

Build Streamlit app.

Dashboard should include:

- Player selector
- Opponent selector
- Stat selector
- Projection output
- Confidence range
- Reference line input
- Projection gap
- Top prediction drivers
- Historical accuracy view

Deliverable:

- `streamlit_app.py`

Success Criteria:

- User can generate prediction from dashboard
- Dashboard does not recommend bets
- Dashboard shows model evaluation clearly

---

# 21. Testing Requirements

Create tests for:

## Data Leakage

- Rolling averages do not include target game
- Matchup features do not include target game
- Training data does not include future games

## Feature Engineering

- Rolling averages are calculated correctly
- Missing values are handled correctly
- Team abbreviations are standardized

## Modeling

- Model can train without errors
- Model can generate predictions
- Model outputs numeric values
- Saved models can be loaded

## Evaluation

- MAE calculation is correct
- RMSE calculation is correct
- Backtest uses correct date splits

---

# 22. Example Codex Task Breakdown

Use this section to guide implementation.

## Task 1

Create project folder structure exactly as specified in section 18.

## Task 2

Create `requirements.txt` with:

```text
pandas
numpy
scikit-learn
xgboost
statsmodels
shap
streamlit
matplotlib
plotly
pyarrow
nba_api
joblib
```

## Task 3

Implement data ingestion script:

```text
src/data/fetch_nba_data.py
```

The script should:

- Fetch player game logs
- Fetch team game logs
- Save raw CSV or Parquet files
- Include error handling
- Include logging

## Task 4

Implement data cleaning scripts:

```text
src/data/clean_player_logs.py
src/data/clean_team_logs.py
```

Scripts should:

- Clean dates
- Standardize columns
- Remove duplicates
- Sort by player and date
- Save processed files

## Task 5

Implement rolling feature generator:

```text
src/features/rolling_features.py
```

Must include:

- Last 3
- Last 5
- Last 10
- Last 20
- Season average
- Rolling standard deviation
- `.shift(1)` to prevent leakage

## Task 6

Implement usage proxy features:

```text
src/features/usage_features.py
```

Use:

```python
usage_proxy = FGA + 0.44 * FTA + TOV + AST
```

## Task 7

Implement matchup features:

```text
src/features/matchup_features.py
```

Features:

- Player average vs opponent
- Last 3 vs opponent
- Last 5 vs opponent
- Matchup sample size
- Matchup difference from season average

## Task 8

Implement opponent defensive features:

```text
src/features/opponent_features.py
```

Features:

- Opponent defensive rating
- Opponent pace
- Opponent points allowed
- Opponent rebounds allowed
- Opponent assists allowed
- Opponent threes allowed
- Defensive style proxies

## Task 9

Implement baseline models:

```text
src/models/baseline_models.py
```

Models:

- Season average
- Last 5
- Last 10
- Last 20
- Weighted average

## Task 10

Implement ARIMA baseline:

```text
src/models/arima_model.py
```

Requirements:

- Train player/stat-specific ARIMA where enough data exists
- Fall back to weighted average if insufficient history
- Save ARIMA predictions

## Task 11

Implement XGBoost model:

```text
src/models/xgboost_model.py
```

Requirements:

- Separate model per target
- Train using time-based split
- Save model with joblib
- Generate feature importance

## Task 12

Implement backtesting:

```text
src/evaluation/backtest.py
```

Requirements:

- Rolling time-based validation
- Compare all models
- Save results to `/reports/`

## Task 13

Implement explainability:

```text
src/explainability/shap_explainer.py
src/explainability/explanation_generator.py
```

Requirements:

- Generate SHAP values
- Convert top features into plain-English explanation

## Task 14

Implement dashboard:

```text
src/app/streamlit_app.py
```

Dashboard requirements:

- Player dropdown
- Opponent dropdown
- Stat dropdown
- Projection display
- Confidence range display
- Reference line input
- Projection gap display
- Explanation display
- Historical model accuracy display

---

# 23. Definition of Done

The project is done when:

- Data pipeline runs end-to-end
- Feature table is generated
- Baseline models work
- ARIMA baseline works
- XGBoost models work
- Rolling backtest works
- Model evaluation report is generated
- Prediction output includes confidence range
- Prediction output includes explanation
- Streamlit dashboard runs locally
- README explains project clearly
- No betting recommendations are displayed
- Code is modular and organized
- Tests pass

---

# 24. Suggested README Summary

Use this in the project README:

```text
CourtEdge is a machine learning sports analytics project that predicts NBA player performance using recent form, season averages, matchup history, opponent defensive context, rest, pace, minutes trends, and usage trends. The project compares model projections against reference market lines for calibration and evaluation only. It does not provide betting advice or automated wagering.
```

---

# 25. Final Recommended Build Strategy

Do not start with the model first.

Build in this order:

1. Data ingestion
2. Data cleaning
3. Feature engineering
4. Baseline models
5. ARIMA benchmark
6. XGBoost contextual model
7. Rolling backtesting
8. Explainability
9. Streamlit dashboard

The strongest MVP is:

```text
Weighted average baseline + ARIMA benchmark + XGBoost contextual model + SHAP explanations + rolling backtest
```

This gives the project depth across:

- Data engineering
- Feature engineering
- Time-series forecasting
- Machine learning
- Model evaluation
- Explainability
- Dashboard development
- Responsible analytics design
