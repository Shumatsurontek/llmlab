import path from "node:path";
import type { NextConfig } from "next";

const development = process.env.NODE_ENV === "development";

const config: NextConfig = {
  ...(development ? {} : { output: "export" as const }),
  trailingSlash: true,
  reactStrictMode: true,
  devIndicators: false,
  turbopack: { root: path.resolve(".") },
};

export default config;
