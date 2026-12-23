import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  outputFileTracingRoot: process.cwd(),
  turbopack: {
    root: process.cwd(),
  },
  // `next dev` would write an AGENTS.md of its own here. The one at the root of the repository is the only one.
  agentRules: false,
  experimental: { agentUpgrade: false },
};

export default nextConfig;
