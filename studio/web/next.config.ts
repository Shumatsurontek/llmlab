import path from "node:path";
import type { NextConfig } from "next";

const development = process.env.NODE_ENV === "development";
const preview = process.env.NEXT_PUBLIC_STUDIO_PREVIEW === "1";

const config: NextConfig = {
  ...(development ? {} : { output: "export" as const }),
  ...(preview && !development ? { distDir: "out-preview" } : {}),
  trailingSlash: true,
  reactStrictMode: true,
  devIndicators: false,
  turbopack: { root: path.resolve(".") },
};

export default config;
