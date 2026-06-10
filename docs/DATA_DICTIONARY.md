# Data Dictionary

## `data/processed/player_logs.parquet`

One row per player per game (regular season + playoffs), sorted by player then date.

| Column | Type | Description |
|--------|------|-------------|
| player_id | int | nba_api player id |
| player_name | str | Display name |
| player_name_norm | str | Accent-stripped name for joining to the odds feed |
| team_id | int | nba_api team id |
| team | str | Team abbreviation (standardized) |
| opponent | str | Opponent abbreviation (parsed from MATCHUP) |
| home_game | int | 1 = home, 0 = away |
| game_id | str | nba_api game id |
| game_date | datetime | Game date (tz-naive) |
| season | int | Season start year (e.g. 2024 = 2024-25) |
| season_type | str | "Regular Season" or "Playoffs" |
| minutes | float | Minutes played |
| points, rebounds, assists | float | Core box-score stats |
| threes_made, threes_att | float | 3PT made / attempted |
| fgm, fga, ftm, fta | float | Field goals / free throws made & attempted |
| oreb, dreb | float | Offensive / defensive rebounds |
| steals, blocks, turnovers, fouls | float | Other box-score stats |
| plus_minus | float | Plus/minus |
| win_loss | str | "W" / "L" |
| pra | float | points + rebounds + assists (a prediction target) |

## `data/processed/team_logs.parquet`

One row per team per game. Merges basic box score + advanced metrics, with
opponent output attached as `*_allowed` (the defensive context).

| Column | Type | Description |
|--------|------|-------------|
| team_id | int | nba_api team id |
| team, opponent | str | Standardized abbreviations |
| home_game | int | 1 = home, 0 = away |
| game_id | str | nba_api game id |
| game_date | datetime | Game date |
| season, season_type | int / str | Season start year / type |
| pts, reb, ast | float | Team's own output |
| threes_made, threes_att, fga, fta, tov | float | Team's own output |
| fg_pct, three_pct | float | Team shooting percentages |
| oreb, dreb | float | Team rebounds |
| pace | float | Possessions per 48 (advanced) |
| off_rating, def_rating | float | Points scored/allowed per 100 possessions |
| reb_pct, oreb_pct, dreb_pct | float | Rebound percentages |
| pts_allowed | float | Opponent points (what this team allowed) |
| reb_allowed, ast_allowed | float | Opponent rebounds / assists allowed |
| threes_made_allowed, threes_att_allowed | float | Opponent 3PT allowed |
| fga_allowed, fg_pct_allowed, three_pct_allowed | float | Opponent shot volume / efficiency allowed |
| fta_allowed | float | Opponent free-throw attempts allowed |
| tov_forced | float | Opponent turnovers (turnovers this team forced) |

> Defensive features (Phase 3) must aggregate these `*_allowed` columns
> **season-to-date** (rolling, shifted) to avoid leakage.

## `data/odds/player_props_YYYY-MM-DD.parquet`

Daily snapshot of player-prop lines (one row per player per stat per bookmaker).

| Column | Type | Description |
|--------|------|-------------|
| event_id | str | The Odds API event id |
| commence_time | str | ISO UTC tip-off |
| game_date | str | YYYY-MM-DD |
| home_team, away_team | str | Full team names |
| bookmaker | str | e.g. "fanduel" |
| player | str | Player name as given by the odds feed |
| stat | str | points / rebounds / assists / threes / pra |
| line | float | Over/under line |
| over_price, under_price | int | American odds |
| snapshot_ts | str | When we captured it |

## `data/odds/game_odds_YYYY-MM-DD.parquet`

Game-level odds used for game-script features.

| Column | Type | Description |
|--------|------|-------------|
| event_id, commence_time, game_date | | As above |
| home_team, away_team | str | Full team names |
| bookmaker | str | Sportsbook key |
| home_spread, away_spread | float | Point spread |
| total | float | Game over/under total |
| snapshot_ts | str | Capture timestamp |
