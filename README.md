# CourtEdge — NBA Player Performance Forecasting Engine

CourtEdge is a machine learning sports-analytics project that predicts NBA player
performance (points, rebounds, assists, threes, PRA) using recent form, season
averages, matchup history, opponent defensive context, rest, pace, minutes trends,
usage trends, and playoff/game-script context. It compares model projections
against reference sportsbook lines **for calibration and evaluation only**. It does
not provide betting advice or automated wagering.

The headline product is a daily **Top Edges** board: a ranked, risk-adjusted view
of the largest gaps between the model's projection and the market line.

> Responsible use: outputs are framed as model projections and "leans" for
> evaluation. No language like "lock", "guaranteed", or "bet" is used anywhere.

---

## Status

| Phase | Component | State |
|-------|-----------|-------|
| 1 | Data ingestion (`nba_api`) | ✅ done |
| 2 | Data cleaning (player + team logs) | ✅ done |
| — | Odds integration (The Odds API) | ✅ done |
| 3 | Feature engineering | ⏳ next |
| 4 | Baseline models (+ line baseline) | ⏳ |
| 5 | Two-stage XGBoost (minutes → rates, Poisson) | ⏳ |
| 5 | Quantile models (confidence bands) | ⏳ |
| 6 | Rolling backtest | ⏳ |
| 7 | SHAP explanations | ⏳ |
| 8 | FastAPI backend + Next.js board | ⏳ |

## Modeling approach (key design decisions)

- **Two-stage model:** predict minutes, then per-minute rates (Poisson loss for
  count stats), scaled by projected minutes. Decouples opportunity from efficiency.
- **Quantile regression** (~0.15 / 0.85) for asymmetric confidence bands instead
  of symmetric `prediction ± MAE`.
- **Vegas spread/total as features** (game-script: blowout & pace), and the line
  itself as a baseline to beat.
- **Playoff context:** `is_playoffs`, series game number, series familiarity.
- **Leakage discipline:** opponent-defense and league-average features are
  computed season-to-date (not full-season); strict `.shift(1)` on rolling
  windows; time-based backtest only.

## Setup

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env   # then add your ODDS_API_KEY
```

macOS note: XGBoost needs the OpenMP runtime — `brew install libomp`.

## Pipeline

```bash
# Phase 1 — fetch raw game logs (regular season + playoffs)
./.venv/bin/python -m src.data.fetch_nba_data --seasons 2023-24,2024-25

# Phase 2 — clean into standardized schema
./.venv/bin/python -m src.data.clean_player_logs
./.venv/bin/python -m src.data.clean_team_logs

# Odds — snapshot today's lines (also builds our own historical line store)
./.venv/bin/python -m src.odds.fetch_odds --max-events 3
```

## Odds data

Lines come through a swappable `OddsProvider` interface (`src/odds/`). The default
implementation is **The Odds API** (free tier: 500 requests/month; a request costs
`markets × regions`). The free tier serves **live** player props but **not**
historical odds, so we snapshot lines daily into `data/odds/` to grow our own
historical store for backtesting over time.

See [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) for column definitions.

## Project layout

```
src/
  config.py            # paths + .env settings
  data/                # fetch + clean (Phase 1–2)
  odds/                # OddsProvider interface + The Odds API client
  features/            # feature engineering (Phase 3)
  models/              # baselines, two-stage XGBoost, ensemble (Phase 4–5)
  evaluation/          # metrics, rolling backtest (Phase 6)
  explainability/      # SHAP + plain-English drivers (Phase 7)
backend/               # FastAPI app (Phase 8)
frontend/              # Next.js Top Edges board (Phase 8)
data/                  # raw / processed / features / odds / predictions
```
