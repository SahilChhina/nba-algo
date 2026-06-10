/** @type {import('next').NextConfig} */
// /api/edges is handled by the Next.js Route Handler (app/api/edges/route.ts).
// That handler proxies to RAILWAY_URL when set, otherwise serves public/edges_latest.json.
const nextConfig = {};

export default nextConfig;
