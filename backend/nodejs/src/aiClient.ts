import { config } from "./config";

export interface AIChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
}

export interface AISourceCitation {
  document_name: string;
  page_numbers: number[];
  chunk_preview: string;
  relevance_score: number;
}

export interface AIAskResult {
  answer: string;
  model: string;
  citations: AISourceCitation[];
  tool_traces?: Array<{
    tool_name: string;
    args: Record<string, unknown>;
    result: unknown;
    success: boolean;
  }>;
  steps?: string[];
  pending_action?: Record<string, unknown> | null;
  status?: string;
  retry_count?: number;
  duration_ms?: number;
  retrieval_mode?: string;
  rerank_applied?: boolean;
  was_rewritten?: boolean;
  rewritten_query?: string | null;
  pipeline?: string;
  context_chunks_used?: number;
}

export class AIServiceClient {
  private readonly baseUrl: string;
  private readonly internalApiKey: string;

  constructor(baseUrl = config.aiServiceUrl, internalApiKey = config.internalApiKey) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.internalApiKey = internalApiKey;
  }

  private buildHeaders(extra: Record<string, string> = {}): Record<string, string> {
    const headers: Record<string, string> = { ...extra };
    if (this.internalApiKey) {
      headers["X-Internal-API-Key"] = this.internalApiKey;
    }
    return headers;
  }

  async health(): Promise<Record<string, unknown>> {
    const resp = await fetch(`${this.baseUrl}/health`, {
      headers: this.buildHeaders(),
    });
    if (!resp.ok) {
      throw new Error(`AI service health check failed (${resp.status})`);
    }
    return (await resp.json()) as Record<string, unknown>;
  }

  async chat(message: string, history: AIChatMessage[]): Promise<AIAskResult> {
    const resp = await fetch(`${this.baseUrl}/chat`, {
      method: "POST",
      headers: this.buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ message, conversation_history: history }),
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(this.extractDetail(text, resp.status));
    }
    const data = (await resp.json()) as { response: string; model: string };
    return {
      answer: data.response,
      model: data.model,
      citations: [],
      status: "completed",
      pipeline: "general",
    };
  }

  async chatStream(message: string, history: AIChatMessage[]): Promise<globalThis.Response> {
    const resp = await fetch(`${this.baseUrl}/chat/stream`, {
      method: "POST",
      headers: this.buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ message, conversation_history: history }),
    });
    if (!resp.ok) {
      throw new Error(`AI streaming error (${resp.status})`);
    }
    return resp;
  }

  async ragQuery(payload: {
    query: string;
    user_id: string;
    pipeline?: "custom" | "langchain";
    retrieval_mode?: "hybrid" | "dense" | "sparse";
    enable_query_rewriting?: boolean;
    enable_reranking?: boolean;
    rerank_method?: "llm" | "cross_score";
    document_id?: string;
    top_k?: number;
    conversation_history?: AIChatMessage[];
  }): Promise<AIAskResult> {
    const resp = await fetch(`${this.baseUrl}/rag/query`, {
      method: "POST",
      headers: this.buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(this.extractDetail(text, resp.status));
    }
    const data = (await resp.json()) as {
      answer: string;
      model: string;
      sources: AISourceCitation[];
      context_chunks_used: number;
      rewritten_query?: string | null;
      was_rewritten: boolean;
      retrieval_mode: string;
      rerank_applied: boolean;
      pipeline: string;
    };
    return {
      answer: data.answer,
      model: data.model,
      citations: data.sources || [],
      context_chunks_used: data.context_chunks_used,
      rewritten_query: data.rewritten_query,
      was_rewritten: data.was_rewritten,
      retrieval_mode: data.retrieval_mode,
      rerank_applied: data.rerank_applied,
      pipeline: data.pipeline,
      status: "completed",
    };
  }

  async ragQueryStream(payload: {
    query: string;
    user_id: string;
    pipeline?: "custom" | "langchain";
    retrieval_mode?: "hybrid" | "dense" | "sparse";
    enable_query_rewriting?: boolean;
    enable_reranking?: boolean;
    rerank_method?: "llm" | "cross_score";
    document_id?: string;
    top_k?: number;
    conversation_history?: AIChatMessage[];
  }): Promise<globalThis.Response> {
    const resp = await fetch(`${this.baseUrl}/rag/query/stream`, {
      method: "POST",
      headers: this.buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      throw new Error(`RAG streaming error (${resp.status})`);
    }
    return resp;
  }

  async agentChat(payload: {
    query: string;
    conversation_id: string;
    user_id: string;
    conversation_history: AIChatMessage[];
    approval_status?: "approved" | "rejected";
  }): Promise<AIAskResult> {
    const resp = await fetch(`${this.baseUrl}/agent/chat`, {
      method: "POST",
      headers: this.buildHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(this.extractDetail(text, resp.status));
    }
    const data = (await resp.json()) as AIAskResult;
    return {
      ...data,
      citations: data.citations || [],
      tool_traces: data.tool_traces || [],
      steps: data.steps || [],
      pipeline: "langgraph",
    };
  }

  async uploadDocument(
    buffer: Buffer,
    filename: string,
    userId: string
  ): Promise<{
    document_id: string;
    filename: string;
    total_pages: number;
    total_chunks: number;
    message: string;
  }> {
    const form = new FormData();
    const blob = new Blob([new Uint8Array(buffer)], { type: "application/pdf" });
    form.append("file", blob, filename);
    form.append("user_id", userId);

    const resp = await fetch(`${this.baseUrl}/documents/upload`, {
      method: "POST",
      headers: this.buildHeaders(),
      body: form,
    });
    if (!resp.ok) {
      const text = await resp.text();
      const err = new Error(this.extractDetail(text, resp.status)) as Error & { status?: number };
      err.status = resp.status;
      throw err;
    }
    return (await resp.json()) as {
      document_id: string;
      filename: string;
      total_pages: number;
      total_chunks: number;
      message: string;
    };
  }

  async listDocuments(userId: string): Promise<{
    documents: Array<{
      document_id: string;
      document_name: string;
      chunk_count: number;
      total_pages: number;
    }>;
  }> {
    const resp = await fetch(
      `${this.baseUrl}/documents?user_id=${encodeURIComponent(userId)}`,
      { headers: this.buildHeaders() }
    );
    if (!resp.ok) {
      throw new Error(`Failed to list documents (${resp.status})`);
    }
    return (await resp.json()) as {
      documents: Array<{
        document_id: string;
        document_name: string;
        chunk_count: number;
        total_pages: number;
      }>;
    };
  }

  async deleteDocument(documentId: string, userId: string): Promise<void> {
    const resp = await fetch(
      `${this.baseUrl}/documents/${encodeURIComponent(documentId)}/delete?user_id=${encodeURIComponent(userId)}`,
      {
        method: "POST",
        headers: this.buildHeaders(),
      }
    );
    if (!resp.ok && resp.status !== 404) {
      const text = await resp.text();
      throw new Error(this.extractDetail(text, resp.status));
    }
  }

  private extractDetail(raw: string, status: number): string {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed.detail === "string") {
        return parsed.detail;
      }
    } catch {
      // ignore JSON parse failure
    }
    return `AI service error (HTTP ${status})`;
  }
}
