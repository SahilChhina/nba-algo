/** @type {import('next').NextConfig} */
// Set API_BASE on Vercel to your Railway backend URL (e.g. https://courtedge-api.railway.app).
// Locally it defaults to the uvicorn dev server.
const API_BASE = process.env.API_BASE || "http://127.0.0.1:8000";

const nextConfig = {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API_BASE}/api/:path*` }];
  },
};

export default nextConfig;
