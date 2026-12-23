import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // Addresses of the workspace before it was rebuilt around Ask, Codes and one page for each section.
  async redirects() {
    const section = [{ type: "query" as const, key: "code", value: "(?<code>[A-Za-z]+)" }, { type: "query" as const, key: "section", value: "(?<section>\\w+)" }];
    return [
      { source: "/research", destination: "/ask", permanent: false },
      { source: "/crosswalk", destination: "/codes", permanent: false },
      { source: "/timeline", has: section, destination: "/law/:code/:section", permanent: false },
      { source: "/timeline", destination: "/codes", permanent: false },
      { source: "/compare", has: [{ type: "query", key: "view", value: "versions" }], destination: "/changes?view=versions", permanent: false },
      { source: "/compare", has: section, destination: "/law/:code/:section", permanent: false },
      { source: "/compare", destination: "/codes", permanent: false },
    ];
  },
  outputFileTracingRoot: process.cwd(),
  turbopack: {
    root: process.cwd(),
  },
  // `next dev` would write an AGENTS.md of its own here. The one at the root of the repository is the only one.
  agentRules: false,
  experimental: { agentUpgrade: false },
};

export default nextConfig;
