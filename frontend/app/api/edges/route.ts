import { NextRequest, NextResponse } from "next/server";
import fs from "fs";
import path from "path";

// If RAILWAY_URL is set on Vercel (e.g. https://your-app.up.railway.app),
// this route proxies to the live Railway backend.
// Without it, it serves the committed edges_latest.json from /public.
const RAILWAY_URL = process.env.RAILWAY_URL;

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const stat = searchParams.get("stat");
  const direction = searchParams.get("direction");
  const limit = Math.min(parseInt(searchParams.get("limit") || "100"), 500);

  if (RAILWAY_URL) {
    // Proxy to live Railway backend
    const upstream = `${RAILWAY_URL}/api/edges?${searchParams.toString()}`;
    try {
      const res = await fetch(upstream, { next: { revalidate: 60 } });
      const data = await res.json();
      return NextResponse.json(data);
    } catch {
      // fall through to static JSON below if Railway is unreachable
    }
  }

  // Serve the committed static edge board from /public
  const filePath = path.join(process.cwd(), "public", "edges_latest.json");
  const payload = JSON.parse(fs.readFileSync(filePath, "utf-8"));

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  let rows: any[] = payload.edges;
  if (stat) rows = rows.filter((r) => r.stat === stat.toLowerCase());
  if (direction) rows = rows.filter((r) => r.direction === direction.toUpperCase());
  rows = rows.slice(0, limit);

  return NextResponse.json({
    generated_at: payload.generated_at,
    date: payload.date,
    n_edges: rows.length,
    total_edges: payload.n_edges,
    edges: rows,
  });
}
