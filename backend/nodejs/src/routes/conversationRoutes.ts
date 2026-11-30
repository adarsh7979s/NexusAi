import crypto from "node:crypto";
import { Router } from "express";
import { z } from "zod";
import { AuthenticatedRequest, createRequireAuth } from "../auth";
import { GatewayDatabase } from "../db";

const createConvSchema = z.object({
  title: z.string().trim().min(1).max(120).optional(),
  mode: z.enum(["agent", "custom_rag", "langchain_rag", "general"]).optional(),
});

const updateConvSchema = z.object({
  title: z.string().trim().min(1).max(120).optional(),
  mode: z.enum(["agent", "custom_rag", "langchain_rag", "general"]).optional(),
});

function formatMessage(row: ReturnType<GatewayDatabase["listMessages"]>[number]) {
  return {
    id: row.id,
    conversation_id: row.conversation_id,
    role: row.role,
    content: row.content,
    mode: row.mode,
    pipeline: row.pipeline,
    citations: row.citations_json ? JSON.parse(row.citations_json) : [],
    tool_traces: row.tool_traces_json ? JSON.parse(row.tool_traces_json) : [],
    steps: row.steps_json ? JSON.parse(row.steps_json) : [],
    pending_action: row.pending_action_json ? JSON.parse(row.pending_action_json) : null,
    status: row.status,
    retry_count: row.retry_count,
    duration_ms: row.duration_ms,
    model: row.model,
    created_at: row.created_at,
  };
}

export function createConversationRouter(db: GatewayDatabase): Router {
  const router = Router();
  const requireAuth = createRequireAuth(db);

  router.use(requireAuth);

  router.get("/", (req: AuthenticatedRequest, res) => {
    const items = db.listConversations(req.user!.id);
    res.json({ conversations: items });
  });

  router.post("/", (req: AuthenticatedRequest, res) => {
    const parsed = createConvSchema.safeParse(req.body || {});
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || "Invalid conversation payload" });
      return;
    }

    const now = new Date().toISOString();
    const conv = db.createConversation({
      id: `conv_${crypto.randomUUID()}`,
      user_id: req.user!.id,
      title: parsed.data.title || "New Conversation",
      mode: parsed.data.mode || "agent",
      created_at: now,
      updated_at: now,
    });
    res.status(201).json({ conversation: conv });
  });

  router.get("/:id", (req: AuthenticatedRequest, res) => {
    const convId = String(req.params.id);
    const conv = db.getConversation(convId, req.user!.id);
    if (!conv) {
      res.status(404).json({ error: "Conversation not found" });
      return;
    }
    const messages = db.listMessages(conv.id, req.user!.id).map(formatMessage);
    res.json({ conversation: conv, messages });
  });

  router.patch("/:id", (req: AuthenticatedRequest, res) => {
    const convId = String(req.params.id);
    const parsed = updateConvSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || "Invalid update payload" });
      return;
    }
    const updated = db.updateConversation(convId, req.user!.id, parsed.data);
    if (!updated) {
      res.status(404).json({ error: "Conversation not found" });
      return;
    }
    res.json({ conversation: db.getConversation(convId, req.user!.id) });
  });

  router.post("/:id/clear", (req: AuthenticatedRequest, res) => {
    const convId = String(req.params.id);
    const cleared = db.clearConversationMessages(convId, req.user!.id);
    if (!cleared) {
      res.status(404).json({ error: "Conversation not found" });
      return;
    }
    res.json({ message: "Conversation history cleared" });
  });

  router.delete("/:id", (req: AuthenticatedRequest, res) => {
    const convId = String(req.params.id);
    const deleted = db.deleteConversation(convId, req.user!.id);
    if (!deleted) {
      res.status(404).json({ error: "Conversation not found" });
      return;
    }
    res.json({ message: "Conversation deleted" });
  });

  return router;
}
