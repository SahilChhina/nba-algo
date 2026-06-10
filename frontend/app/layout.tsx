import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CourtEdge — NBA Prop Edge Board",
  description:
    "Model projections vs. market lines for NBA player props. Analytics only — not betting advice.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
