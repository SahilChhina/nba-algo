export interface Edge {
  rank: number;
  player: string;
  team: string;
  opponent: string;
  home_game: number;
  stat: string;
  line: number;
  projection: number;
  proj_low: number;
  proj_high: number;
  edge: number;
  abs_edge: number;
  band_width: number;
  risk_adj_edge: number;
  abs_risk_adj_edge: number;
  direction: "OVER" | "UNDER";
  pred_minutes: number;
  over_price: number | null;
  under_price: number | null;
  bookmaker: string | null;
  game_date: string;
  commence_time: string | null;
}

export interface EdgeBoard {
  generated_at: string;
  date: string;
  n_edges: number;
  total_edges: number;
  edges: Edge[];
}
