"use client";

import { useEffect, useMemo, useState } from "react";
import type { Edge, EdgeBoard } from "./types";

const STATS = ["all", "points", "rebounds", "assists", "threes", "pra"] as const;
type StatFilter = (typeof STATS)[number];

function fmtGenerated(iso: string): string {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export default function Home() {
  const [board, setBoard] = useState<EdgeBoard | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [stat, setStat] = useState<StatFilter>("all");

  useEffect(() => {
    fetch("/api/edges?limit=200")
      .then((r) => {
        if (!r.ok) throw new Error(`API ${r.status}`);
        return r.json();
      })
      .then((d: EdgeBoard) => setBoard(d))
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, []);

  const rows: Edge[] = useMemo(() => {
    if (!board) return [];
    const r = stat === "all" ? board.edges : board.edges.filter((e) => e.stat === stat);
    return r;
  }, [board, stat]);

  return (
    <main className="wrap">
      <div className="header">
        <h1>CourtEdge</h1>
        <p className="sub">Model projections vs. market lines — tonight&apos;s biggest gaps.</p>
      </div>

      {board && (
        <div className="meta">
          <span>
            Slate <b>{board.date}</b>
          </span>
          <span>
            Generated <b>{fmtGenerated(board.generated_at)}</b>
          </span>
          <span>
            <b>{board.total_edges}</b> edges
          </span>
        </div>
      )}

      <div className="disclaimer">
        Analytics &amp; evaluation only. This board surfaces discrepancies between our model
        and posted lines. It does not recommend wagers or stakes.
      </div>

      <div className="controls">
        {STATS.map((s) => (
          <button
            key={s}
            className={`chip ${stat === s ? "active" : ""}`}
            onClick={() => setStat(s)}
          >
            {s === "all" ? "All" : s}
          </button>
        ))}
      </div>

      {loading && <div className="loading">Loading edge board…</div>}
      {error && (
        <div className="empty">
          Could not load edges ({error}). Is the API running on :8000?
        </div>
      )}
      {!loading && !error && rows.length === 0 && (
        <div className="empty">No edges for this filter.</div>
      )}

      {rows.length > 0 && (
        <div className="tablecard">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Player</th>
                <th>Stat</th>
                <th className="num">Line</th>
                <th className="num">Proj</th>
                <th>Pick</th>
                <th className="num">Edge</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((e) => (
                <tr key={`${e.player}-${e.stat}`}>
                  <td className="rank">{e.rank}</td>
                  <td>
                    <div className="player">{e.player}</div>
                    <div className="matchup">
                      {e.team} {e.home_game ? "vs" : "@"} {e.opponent}
                    </div>
                  </td>
                  <td>
                    <span className="stat-badge">{e.stat}</span>
                  </td>
                  <td className="num">{e.line}</td>
                  <td className="num proj">
                    {e.projection}
                    <div className="band">
                      {e.proj_low}–{e.proj_high}
                    </div>
                  </td>
                  <td>
                    <span className={`dir ${e.direction}`}>{e.direction}</span>
                  </td>
                  <td className="num">
                    <span className={`edge-pill ${e.edge >= 0 ? "pos" : "neg"}`}>
                      {e.edge >= 0 ? "+" : ""}
                      {e.edge}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="footer">
        Ranked by risk-adjusted edge (projection gap ÷ uncertainty band). Lines from{" "}
        {board?.edges?.[0]?.bookmaker ?? "sportsbook"}.
      </div>
    </main>
  );
}
