import crypto from "node:crypto";
import { Router } from "express";
import rateLimit from "express-rate-limit";
import { z } from "zod";
import {
  AuthenticatedRequest,
  createRequireAuth,
  ensureDemoUser,
  hashPassword,
  signToken,
  toAuthUser,
  verifyPassword,
} from "../auth";
import { config } from "../config";
import { GatewayDatabase } from "../db";
import { AIServiceClient } from "../aiClient";
import { loadDemoCorpusForUser } from "./documentRoutes";

const registerSchema = z.object({
  name: z.string().trim().min(2, "Name must be at least 2 characters").max(80),
  email: z.string().trim().email("Valid email address is required").max(160),
  password: z
    .string()
    .min(8, "Password must be at least 8 characters")
    .max(128),
});

const loginSchema = z.object({
  email: z.string().trim().email("Valid email address is required"),
  password: z.string().min(1, "Password is required"),
});

export function createAuthRouter(db: GatewayDatabase, aiClient: AIServiceClient): Router {
  const router = Router();
  const requireAuth = createRequireAuth(db);

  const authLimiter = rateLimit({
    windowMs: 15 * 60 * 1000,
    max: 40,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: "Too many authentication attempts. Please try again later." },
  });

  router.post("/register", authLimiter, (req, res) => {
    const parsed = registerSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || "Invalid input" });
      return;
    }

    const email = parsed.data.email.toLowerCase();
    if (db.findUserByEmail(email)) {
      res.status(409).json({ error: "An account with this email already exists" });
      return;
    }

    const userRow = db.createUser({
      id: `usr_${crypto.randomUUID()}`,
      name: parsed.data.name,
      email,
      password_hash: hashPassword(parsed.data.password),
      role: "member",
      is_demo: 0,
      created_at: new Date().toISOString(),
    });

    const user = toAuthUser(userRow);
    const token = signToken(user);
    res.status(201).json({ token, user });
  });

  router.post("/login", authLimiter, (req, res) => {
    const parsed = loginSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || "Invalid credentials" });
      return;
    }

    const email = parsed.data.email.toLowerCase();
    const userRow = db.findUserByEmail(email);
    if (!userRow || !verifyPassword(parsed.data.password, userRow.password_hash)) {
      res.status(401).json({ error: "Invalid email or password" });
      return;
    }

    const user = toAuthUser(userRow);
    const token = signToken(user);
    res.json({ token, user });
  });

  router.post("/demo", authLimiter, async (_req, res) => {
    if (!config.enableDemoMode) {
      res.status(403).json({ error: "Demo mode is disabled on this server" });
      return;
    }

    const demoRow = ensureDemoUser(db);
    // Preload enterprise sample PDFs for the demo account if none indexed yet
    try {
      const existingDocs = db.listDocuments(demoRow.id);
      if (existingDocs.length === 0) {
        await loadDemoCorpusForUser(demoRow.id, db, aiClient);
      }
    } catch {
      // Non-fatal if AI service is temporarily unreachable during demo sign-in
    }

    const user = toAuthUser(demoRow);
    const token = signToken(user);
    res.json({ token, user });
  });

  router.get("/me", requireAuth, (req: AuthenticatedRequest, res) => {
    res.json({ user: req.user });
  });

  router.post("/logout", requireAuth, (_req, res) => {
    // Stateless JWT logout acknowledgement (client discards bearer token)
    res.json({ message: "Signed out successfully" });
  });

  return router;
}
