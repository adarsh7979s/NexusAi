import crypto from "node:crypto";
import { Router } from "express";
import rateLimit from "express-rate-limit";
import { z } from "zod";
import { AIChatMessage, AIAskResult, AIServiceClient } from "../aiClient";
import { AuthenticatedRequest, createRequireAuth } from "../auth";
import { GatewayDatabase } from "../db";

const askSchema = z.object({
  conversation_id: z.string().min(1).max(128).optional(),
  query: z.string().trim().min(1, "Query cannot be empty").max(10000),
  mode: z.enum(["agent", "custom_rag", "langchain_rag", "general"]).default("agent"),
  retrieval_mode: z.enum(["hybrid", "dense", "sparse"]).default("hybrid"),
  enable_query_rewriting: z.boolean().default(true),
  enable_reranking: z.boolean().default(false),
  rerank_method: z.enum(["llm", "cross_score"]).default("cross_score"),
  document_id: z.string().max(256).optional().nullable(),
  top_k: z.number().int().min(1).max(20).default(5),
  approval_status: z.enum(["approved", "rejected"]).optional(),
});

function buildHistory(db: GatewayDatabase, conversationId: string, userId: string): AIChatMessage[] {
  return db
    .listMessages(conversationId, userId)
    .slice(-10)
    .map((m) => ({
      role: (m.role === "assistant" || m.role === "system" ? m.role : "user") as AIChatMessage["role"],
      content: m.content,
    }));
}

function ensureConversation(
  db: GatewayDatabase,
  userId: string,
  convId: string | undefined,
  mode: string,
  query: string
) {
  if (convId) {
    const existing = db.getConversation(convId, userId);
    if (!existing) {
      return null;
    }
    if (existing.title === "New Conversation") {
      const smartTitle = query.length > 48 ? `${query.slice(0, 48).trim()}...` : query;
      db.updateConversation(existing.id, userId, { title: smartTitle, mode });
      return db.getConversation(existing.id, userId)!;
    }
    return existing;
  }

  const now = new Date().toISOString();
  const smartTitle = query.length > 48 ? `${query.slice(0, 48).trim()}...` : query;
  return db.createConversation({
    id: `conv_${crypto.randomUUID()}`,
    user_id: userId,
    title: smartTitle,
    mode,
    created_at: now,
    updated_at: now,
  });
}

export function createChatRouter(db: GatewayDatabase, aiClient: AIServiceClient): Router {
  const router = Router();
  const requireAuth = createRequireAuth(db);

  const chatLimiter = rateLimit({
    windowMs: 60 * 1000,
    max: 30,
    standardHeaders: true,
    legacyHeaders: false,
    message: { error: "Rate limit exceeded. Please wait a moment before sending another query." },
  });

  router.use(requireAuth);

  router.post("/ask", chatLimiter, async (req: AuthenticatedRequest, res) => {
    const parsed = askSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || "Invalid query payload" });
      return;
    }

    const input = parsed.data;
    const userId = req.user!.id;

    // Document ownership validation when scoping to a specific document
    if (input.document_id) {
      const doc = db.getDocument(input.document_id, userId);
      if (!doc) {
        res.status(404).json({ error: "Selected document was not found in your workspace" });
        return;
      }
    }

    const conv = ensureConversation(db, userId, input.conversation_id, input.mode, input.query);
    if (!conv) {
      res.status(404).json({ error: "Conversation not found" });
      return;
    }

    const history = buildHistory(db, conv.id, userId);

    // Save user message (skip duplicate text entry if resuming an approval gate)
    const userMsgRow = !input.approval_status
      ? db.addMessage({
          id: `msg_${crypto.randomUUID()}`,
          conversation_id: conv.id,
          user_id: userId,
          role: "user",
          content: input.query,
          mode: input.mode,
          pipeline: null,
          citations_json: null,
          tool_traces_json: null,
          steps_json: null,
          pending_action_json: null,
          status: "completed",
          retry_count: 0,
          duration_ms: null,
          model: null,
          created_at: new Date().toISOString(),
        })
      : null;

    const started = performance.now();
    try {
      let result: AIAskResult;

      if (input.mode === "general") {
        result = await aiClient.chat(input.query, history);
      } else if (input.mode === "custom_rag") {
        result = await aiClient.ragQuery({
          query: input.query,
          user_id: userId,
          pipeline: "custom",
          retrieval_mode: input.retrieval_mode,
          enable_query_rewriting: input.enable_query_rewriting,
          enable_reranking: input.enable_reranking,
          rerank_method: input.rerank_method,
          document_id: input.document_id || undefined,
          top_k: input.top_k,
          conversation_history: history,
        });
      } else if (input.mode === "langchain_rag") {
        result = await aiClient.ragQuery({
          query: input.query,
          user_id: userId,
          pipeline: "langchain",
          retrieval_mode: "dense",
          document_id: input.document_id || undefined,
          top_k: input.top_k,
          conversation_history: history,
        });
      } else {
        // Agentic LangGraph workflow (thread_id scoped per user + conversation)
        result = await aiClient.agentChat({
          query: input.query,
          conversation_id: `${userId}:${conv.id}`,
          user_id: userId,
          conversation_history: history,
          approval_status: input.approval_status,
        });
      }

      const elapsedMs = result.duration_ms ?? Math.round((performance.now() - started) * 100) / 100;

      const assistantRow = db.addMessage({
        id: `msg_${crypto.randomUUID()}`,
        conversation_id: conv.id,
        user_id: userId,
        role: "assistant",
        content: result.answer,
        mode: input.mode,
        pipeline: result.pipeline || input.mode,
        citations_json: JSON.stringify(result.citations || []),
        tool_traces_json: JSON.stringify(result.tool_traces || []),
        steps_json: JSON.stringify(result.steps || []),
        pending_action_json: result.pending_action ? JSON.stringify(result.pending_action) : null,
        status: result.status || "completed",
        retry_count: result.retry_count || 0,
        duration_ms: elapsedMs,
        model: result.model || "",
        created_at: new Date().toISOString(),
      });

      res.json({
        conversation: db.getConversation(conv.id, userId),
        user_message: userMsgRow,
        assistant_message: {
          ...assistantRow,
          citations: result.citations || [],
          tool_traces: result.tool_traces || [],
          steps: result.steps || [],
          pending_action: result.pending_action || null,
          retrieval_mode: result.retrieval_mode,
          rerank_applied: result.rerank_applied,
          was_rewritten: result.was_rewritten,
          rewritten_query: result.rewritten_query,
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "AI request failed";
      res.status(502).json({ error: msg });
    }
  });

  router.post("/stream", chatLimiter, async (req: AuthenticatedRequest, res) => {
    const parsed = askSchema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: parsed.error.issues[0]?.message || "Invalid query payload" });
      return;
    }

    const input = parsed.data;
    const userId = req.user!.id;

    if (input.document_id) {
      const doc = db.getDocument(input.document_id, userId);
      if (!doc) {
        res.status(404).json({ error: "Selected document was not found in your workspace" });
        return;
      }
    }

    const conv = ensureConversation(db, userId, input.conversation_id, input.mode, input.query);
    if (!conv) {
      res.status(404).json({ error: "Conversation not found" });
      return;
    }

    const history = buildHistory(db, conv.id, userId);

    if (!input.approval_status) {
      db.addMessage({
        id: `msg_${crypto.randomUUID()}`,
        conversation_id: conv.id,
        user_id: userId,
        role: "user",
        content: input.query,
        mode: input.mode,
        pipeline: null,
        citations_json: null,
        tool_traces_json: null,
        steps_json: null,
        pending_action_json: null,
        status: "completed",
        retry_count: 0,
        duration_ms: null,
        model: null,
        created_at: new Date().toISOString(),
      });
    }

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");

    const sendEvent = (payload: Record<string, unknown>) => {
      res.write(`data: ${JSON.stringify(payload)}\n\n`);
    };

    const started = performance.now();

    try {
      sendEvent({ type: "conversation", conversation: db.getConversation(conv.id, userId) });

      if (input.mode === "agent") {
        // Run LangGraph agent and stream operational steps + final response cleanly
        const result = await aiClient.agentChat({
          query: input.query,
          conversation_id: `${userId}:${conv.id}`,
          user_id: userId,
          conversation_history: history,
          approval_status: input.approval_status,
        });
        const elapsedMs = result.duration_ms ?? Math.round((performance.now() - started) * 100) / 100;

        sendEvent({
          type: "metadata",
          citations: result.citations || [],
          tool_traces: result.tool_traces || [],
          steps: result.steps || [],
          pending_action: result.pending_action || null,
          status: result.status || "completed",
          retry_count: result.retry_count || 0,
          duration_ms: elapsedMs,
          pipeline: "langgraph",
          model: result.model,
        });

        // Stream answer smoothly in chunks for responsive UX
        const words = result.answer.split(/(?<=\s)/);
        for (const chunk of words) {
          sendEvent({ type: "token", token: chunk });
        }

        const saved = db.addMessage({
          id: `msg_${crypto.randomUUID()}`,
          conversation_id: conv.id,
          user_id: userId,
          role: "assistant",
          content: result.answer,
          mode: "agent",
          pipeline: "langgraph",
          citations_json: JSON.stringify(result.citations || []),
          tool_traces_json: JSON.stringify(result.tool_traces || []),
          steps_json: JSON.stringify(result.steps || []),
          pending_action_json: result.pending_action ? JSON.stringify(result.pending_action) : null,
          status: result.status || "completed",
          retry_count: result.retry_count || 0,
          duration_ms: elapsedMs,
          model: result.model || "",
          created_at: new Date().toISOString(),
        });

        sendEvent({ type: "done", message_id: saved.id, duration_ms: elapsedMs });
        res.end();
        return;
      }

      if (input.mode === "general") {
        const upstream = await aiClient.chatStream(input.query, history);
        let fullAnswer = "";
        sendEvent({
          type: "metadata",
          citations: [],
          pipeline: "general",
          status: "completed",
        });

        if (upstream.body) {
          const reader = upstream.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";
            for (const line of lines) {
              if (!line.startsWith("data:")) continue;
              const payload = line.slice(5).trim();
              if (!payload || payload === "[DONE]") continue;
              if (payload.startsWith("[ERROR]")) {
                throw new Error(payload.replace("[ERROR]", "").trim());
              }
              fullAnswer += payload;
              sendEvent({ type: "token", token: payload });
            }
          }
        }

        const elapsedMs = Math.round((performance.now() - started) * 100) / 100;
        const saved = db.addMessage({
          id: `msg_${crypto.randomUUID()}`,
          conversation_id: conv.id,
          user_id: userId,
          role: "assistant",
          content: fullAnswer,
          mode: "general",
          pipeline: "general",
          citations_json: "[]",
          tool_traces_json: "[]",
          steps_json: JSON.stringify(["direct_llm_stream"]),
          pending_action_json: null,
          status: "completed",
          retry_count: 0,
          duration_ms: elapsedMs,
          model: "",
          created_at: new Date().toISOString(),
        });
        sendEvent({ type: "done", message_id: saved.id, duration_ms: elapsedMs });
        res.end();
        return;
      }

      // Custom RAG or LangChain RAG streaming via /rag/query/stream
      const pipeline = input.mode === "langchain_rag" ? "langchain" : "custom";
      const upstream = await aiClient.ragQueryStream({
        query: input.query,
        user_id: userId,
        pipeline,
        retrieval_mode: input.retrieval_mode,
        enable_query_rewriting: input.enable_query_rewriting,
        enable_reranking: input.enable_reranking,
        rerank_method: input.rerank_method,
        document_id: input.document_id || undefined,
        top_k: input.top_k,
        conversation_history: history,
      });

      let fullAnswer = "";
      let meta: Record<string, unknown> = { citations: [], pipeline };

      if (upstream.body) {
        const reader = upstream.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (!raw || raw === "[DONE]") continue;
            const ev = JSON.parse(raw) as Record<string, unknown>;
            if (ev.type === "metadata") {
              meta = {
                ...ev,
                citations: ev.sources || [],
              };
              sendEvent({
                type: "metadata",
                citations: ev.sources || [],
                retrieval_mode: ev.retrieval_mode,
                rerank_applied: ev.rerank_applied,
                was_rewritten: ev.was_rewritten,
                rewritten_query: ev.rewritten_query,
                pipeline: ev.pipeline,
                model: ev.model,
                steps: [
                  ev.was_rewritten ? "rewrite_query" : null,
                  `retrieve (${ev.retrieval_mode})`,
                  ev.rerank_applied ? "rerank" : null,
                  `generate (${ev.pipeline})`,
                ].filter(Boolean),
                status: "completed",
              });
            } else if (ev.type === "token") {
              const tok = String(ev.token || "");
              fullAnswer += tok;
              sendEvent({ type: "token", token: tok });
            } else if (ev.type === "error") {
              throw new Error(String(ev.error || "RAG stream error"));
            }
          }
        }
      }

      const elapsedMs = Math.round((performance.now() - started) * 100) / 100;
      const saved = db.addMessage({
        id: `msg_${crypto.randomUUID()}`,
        conversation_id: conv.id,
        user_id: userId,
        role: "assistant",
        content: fullAnswer,
        mode: input.mode,
        pipeline: String(meta.pipeline || pipeline),
        citations_json: JSON.stringify(meta.citations || []),
        tool_traces_json: "[]",
        steps_json: JSON.stringify([`rag_${pipeline}_stream`]),
        pending_action_json: null,
        status: "completed",
        retry_count: 0,
        duration_ms: elapsedMs,
        model: String(meta.model || ""),
        created_at: new Date().toISOString(),
      });

      sendEvent({ type: "done", message_id: saved.id, duration_ms: elapsedMs });
      res.end();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Streaming error";
      sendEvent({ type: "error", error: msg });
      res.end();
    }
  });

  return router;
}
