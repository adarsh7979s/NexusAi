import cors from "cors";
import express from "express";
import rateLimit from "express-rate-limit";
import helmet from "helmet";
import { AIServiceClient } from "./aiClient";
import { config } from "./config";
import { GatewayDatabase } from "./db";
import { createAuthRouter } from "./routes/authRoutes";
import { createChatRouter } from "./routes/chatRoutes";
import { createConversationRouter } from "./routes/conversationRoutes";
import { createDocumentRouter } from "./routes/documentRoutes";

export interface AppDependencies {
  db?: GatewayDatabase;
  aiClient?: AIServiceClient;
}

export function createGatewayApp(deps: AppDependencies = {}) {
  const db = deps.db || new GatewayDatabase(config.dbPath);
  const aiClient = deps.aiClient || new AIServiceClient();

  const app = express();

  app.set("trust proxy", 1);

  app.use(
    helmet({
      crossOriginResourcePolicy: { policy: "cross-origin" },
    })
  );

  app.use(
    cors({
      origin: config.corsOrigins,
      credentials: true,
      methods: ["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
      allowedHeaders: ["Content-Type", "Authorization"],
    })
  );

  app.use(express.json({ limit: "1mb" }));

  const apiLimiter = rateLimit({
    windowMs: 60 * 1000,
    max: 180,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: "Too many requests. Please slow down." },
  });
  app.use("/api", apiLimiter);

  app.get("/api/health", async (_req, res) => {
    let aiHealth: Record<string, unknown> = { status: "unreachable" };
    try {
      aiHealth = await aiClient.health();
    } catch {
      aiHealth = { status: "unreachable" };
    }
    res.json({
      gateway: "healthy",
      demo_mode_enabled: config.enableDemoMode,
      ai_service: aiHealth,
    });
  });

  app.use("/api/auth", createAuthRouter(db, aiClient));
  app.use("/api/conversations", createConversationRouter(db));
  app.use("/api/documents", createDocumentRouter(db, aiClient));
  app.use("/api/chat", createChatRouter(db, aiClient));

  // Global sanitized error handler (never expose internal stack traces)
  app.use(
    (
      err: Error & { status?: number },
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction
    ) => {
      const status = err.status && err.status >= 400 && err.status < 500 ? err.status : 500;
      res.status(status).json({
        error: status < 500 ? err.message : "An internal server error occurred",
      });
    }
  );

  return { app, db, aiClient };
}
