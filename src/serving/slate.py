"""Daily slate projection + edge board.

Pulls today's player-prop lines, projects every player with the trained two-stage
model, and ranks the gaps between our projection and the Vegas line. This is the
data behind the "Top Edges" board.

Responsible-use note (PRD section 19): this is an analytics/evaluation tool. It
surfaces model-vs-market discrepancies and never recommends a wager or stake.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import PREDICTIONS_DIR, STAT_TARGETS, get_logger
from src.models.dataset import ALL_STATS
from src.models.two_stage_xgb import TwoStageModel
from src.serving.inference import build_inference_features
from src.serving.team_names import to_abbr
from src.config import FEATURES_DIR
from src.data.utils import normalize_player_name

logger = get_logger("serving.slate")

POINT_KEY = {s: ("pra_pred" if s == "pra" else f"{s}_pred") for s in ALL_STATS}


def _feature_cols() -> list[str]:
    meta = json.loads((FEATURES_DIR / "feature_columns.json").read_text())
    cols = list(meta["feature_cols"])
    if "home_game" not in cols:
        cols.append("home_game")
    return cols


def _player_directory(player_logs: pd.DataFrame) -> pd.DataFrame:
    """Latest team/id per normalized player name (their current team)."""
    pl = player_logs.sort_values(["player_name_norm", "game_date"])
    latest = pl.groupby("player_name_norm").tail(1)
    return latest[["player_name_norm", "player_id", "player_name", "team", "team_id"]]


def _season_context(game_date: pd.Timestamp, team_logs: pd.DataFrame) -> tuple[int, str]:
    """Season start year + whether the date is in the playoffs (data-driven)."""
    y = game_date.year
    season = y if game_date.month >= 10 else y - 1
    reg = team_logs[(team_logs["season"] == season)
                    & (team_logs["season_type"] == "Regular Season")]
    if not reg.empty and game_date > reg["game_date"].max():
        return season, "Playoffs"
    return season, "Regular Season"


def build_slate(props: list[dict], player_logs: pd.DataFrame,
                team_logs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve prop players to ids/context. Returns (slate_per_player, props_df)."""
    props_df = pd.DataFrame(props)
    if props_df.empty:
        return pd.DataFrame(), props_df
    props_df["player_norm"] = props_df["player"].map(normalize_player_name)
    props_df["home_abbr"] = props_df["home_team"].map(to_abbr)
    props_df["away_abbr"] = props_df["away_team"].map(to_abbr)

    directory = _player_directory(player_logs)
    props_df = props_df.merge(directory, left_on="player_norm",
                              right_on="player_name_norm", how="left")

    unresolved = props_df["player_id"].isna().sum()
    if unresolved:
        names = props_df.loc[props_df["player_id"].isna(), "player"].unique()[:5]
        logger.warning("could not resolve %d prop rows to players (e.g. %s)",
                       unresolved, list(names))
    props_df = props_df.dropna(subset=["player_id", "home_abbr", "away_abbr"]).copy()
    props_df["player_id"] = props_df["player_id"].astype(int)

    # Player's team must be one of the two sides; opponent is the other.
    def _opp(row):
        if row["team"] == row["home_abbr"]:
            return row["away_abbr"], 1
        if row["team"] == row["away_abbr"]:
            return row["home_abbr"], 0
        return None, None
    opp = props_df.apply(_opp, axis=1, result_type="expand")
    props_df["opponent"], props_df["home_game"] = opp[0], opp[1]
    props_df = props_df.dropna(subset=["opponent"]).copy()
    props_df["home_game"] = props_df["home_game"].astype(int)

    # One slate row per player (dedupe across the player's stats).
    slate = props_df.drop_duplicates("player_id").copy()
    ctx = slate["game_date"].apply(
        lambda d: _season_context(pd.to_datetime(d), team_logs))
    slate["season"] = [c[0] for c in ctx]
    slate["season_type"] = [c[1] for c in ctx]
    slate["game_id"] = ("UPC_" + slate["game_date"].astype(str) + "_"
                        + slate["home_abbr"] + "_" + slate["away_abbr"])
    slate["player_name_norm"] = slate["player_norm"]
    # carry game_id back onto props for the merge
    props_df = props_df.merge(slate[["player_id", "game_id", "season", "season_type"]],
                              on="player_id", how="left")

    slate = slate[[
        "player_id", "player_name", "player_name_norm", "team_id", "team",
        "opponent", "game_id", "game_date", "season", "season_type", "home_game",
    ]]
    return slate, props_df


def project_slate(props: list[dict], player_logs: pd.DataFrame,
                  team_logs: pd.DataFrame, model: TwoStageModel) -> pd.DataFrame:
    """Full pipeline: features -> model -> per (player, stat) edge rows."""
    feature_cols = _feature_cols()
    slate, props_df = build_slate(props, player_logs, team_logs)
    if slate.empty:
        logger.warning("no resolvable players in slate")
        return pd.DataFrame()

    out, X = build_inference_features(slate, feature_cols, player_logs, team_logs)
    preds = model.predict(X)
    out = out.reset_index(drop=True)
    preds = preds.reset_index(drop=True)
    pred = pd.concat([out[["player_id"]], preds], axis=1)

    rows = []
    for _, p in props_df.iterrows():
        stat = p["stat"]
        if stat not in ALL_STATS or p.get("line") is None:
            continue
        mp = pred[pred["player_id"] == p["player_id"]]
        if mp.empty:
            continue
        mp = mp.iloc[0]
        proj = float(mp[POINT_KEY[stat]])
        low, high = float(mp[f"{stat}_low"]), float(mp[f"{stat}_high"])
        line = float(p["line"])
        edge = proj - line
        width = max(high - low, 1e-6)
        rows.append({
            "player": p["player"], "team": p["team"], "opponent": p["opponent"],
            "home_game": int(p["home_game"]), "stat": stat, "line": line,
            "projection": round(proj, 2), "proj_low": round(low, 2),
            "proj_high": round(high, 2), "edge": round(edge, 2),
            "abs_edge": round(abs(edge), 2),
            "band_width": round(width, 2),
            "risk_adj_edge": round(edge / width, 3),
            "abs_risk_adj_edge": round(abs(edge) / width, 3),
            "direction": "OVER" if edge > 0 else "UNDER",
            "pred_minutes": round(float(mp["pred_minutes"]), 1),
            "over_price": p.get("over_price"), "under_price": p.get("under_price"),
            "bookmaker": p.get("bookmaker"), "game_date": str(p["game_date"]),
            "commence_time": p.get("commence_time"),
        })
    edges = pd.DataFrame(rows)
    if edges.empty:
        return edges
    edges = edges.sort_values("abs_risk_adj_edge", ascending=False).reset_index(drop=True)
    edges.insert(0, "rank", edges.index + 1)
    return edges


def run(stats: list[str] | None = None) -> pd.DataFrame:
    """Fetch live props for today's events, project, and persist the edge board."""
    from src.config import PROCESSED_DIR
    from src.odds.the_odds_api import TheOddsAPIProvider

    stats = stats or STAT_TARGETS
    provider = TheOddsAPIProvider()
    events = provider.get_events()
    logger.info("found %d live events", len(events))

    props: list[dict] = []
    for ev in events:
        props.extend(provider.get_player_props(ev["id"], stats))
    logger.info("collected %d prop rows (quota remaining=%s)",
                len(props), provider.requests_remaining)

    player_logs = pd.read_parquet(PROCESSED_DIR / "player_logs.parquet")
    team_logs = pd.read_parquet(PROCESSED_DIR / "team_logs.parquet")
    model = TwoStageModel.load()

    edges = project_slate(props, player_logs, team_logs, model)
    if edges.empty:
        logger.warning("no edges produced")
        return edges

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    edges.to_parquet(PREDICTIONS_DIR / f"edges_{today}.parquet", index=False)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "date": today,
        "n_edges": len(edges),
        "quota_remaining": provider.requests_remaining,
        "edges": edges.to_dict(orient="records"),
    }
    (PREDICTIONS_DIR / f"edges_{today}.json").write_text(json.dumps(payload, indent=2, default=str))
    (PREDICTIONS_DIR / "edges_latest.json").write_text(json.dumps(payload, indent=2, default=str))
    logger.info("wrote %d edges -> edges_%s.json", len(edges), today)
    return edges


if __name__ == "__main__":
    run()
