import crypto from "node:crypto";
import path from "node:path";
import dotenv from "dotenv";

dotenv.config();

// Never use a predictable static string for JWT signing; generate a random
// ephemeral key for local dev if JWT_SECRET is omitted, and enforce presence in prod.
function resolveJwtSecret(): string {
  const configured = process.env.JWT_SECRET?.trim();
  if (configured && configured.length >= 16) {
    return configured;
  }
  if (process.env.NODE_ENV === "production") {
    throw new Error("JWT_SECRET environment variable (min 16 chars) is required in production");
  }
  return crypto.randomBytes(32).toString("hex");
}

export const config = {
  port: Number(process.env.PORT || 4000),
  nodeEnv: process.env.NODE_ENV || "development",
  aiServiceUrl: (process.env.AI_SERVICE_URL || "http://127.0.0.1:8000").replace(/\/+$/, ""),
  internalApiKey: process.env.NEXUS_INTERNAL_API_KEY || "",
  jwtSecret: resolveJwtSecret(),
  jwtExpiresIn: process.env.JWT_EXPIRES_IN || "24h",
  corsOrigins: (process.env.CORS_ORIGIN || "http://localhost:5173,http://localhost:3000")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean),
  dbPath: process.env.GATEWAY_DB_PATH || path.resolve(process.cwd(), "data", "nexus_gateway.db"),
  enableDemoMode: (process.env.ENABLE_DEMO_MODE || "true").toLowerCase() === "true",
  demoUserName: process.env.DEMO_USER_NAME || "Alex Mercer (Demo)",
  demoUserEmail: (process.env.DEMO_USER_EMAIL || "demo@nexusai.local").toLowerCase(),
  demoUserPassword: process.env.DEMO_USER_PASSWORD || "",
  demoCorpusDir: process.env.DEMO_CORPUS_DIR || path.resolve(process.cwd(), "..", "..", "ai-service", "demo_corpus"),
  maxUploadBytes: 50 * 1024 * 1024,
};
