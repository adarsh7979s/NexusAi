import {
  ChatMessage,
  ConversationSummary,
  DocumentItem,
  QueryMode,
  RetrievalMode,
  SourceCitation,
  SystemHealth,
  ToolTrace,
  PendingAction,
  UserProfile,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");
const TOKEN_KEY = "nexus_ai_token";

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(init.headers || {});
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });

  if (resp.status === 401) {
    setStoredToken(null);
  }

  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || data.detail || `Request failed (${resp.status})`);
  }
  return data as T;
}

export const authApi = {
  register: (payload: { name: string; email: string; password: string }) =>
    apiFetch<{ token: string; user: UserProfile }>("/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  login: (payload: { email: string; password: string }) =>
    apiFetch<{ token: string; user: UserProfile }>("/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  demoLogin: () =>
    apiFetch<{ token: string; user: UserProfile }>("/auth/demo", {
      method: "POST",
    }),
  me: () => apiFetch<{ user: UserProfile }>("/auth/me"),
  logout: () => apiFetch<{ message: string }>("/auth/logout", { method: "POST" }),
};

export const healthApi = {
  get: () => apiFetch<SystemHealth>("/health"),
};

export const conversationsApi = {
  list: () => apiFetch<{ conversations: ConversationSummary[] }>("/conversations"),
  create: (payload: { title?: string; mode?: QueryMode } = {}) =>
    apiFetch<{ conversation: ConversationSummary }>("/conversations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  get: (id: string) =>
    apiFetch<{ conversation: ConversationSummary; messages: ChatMessage[] }>(`/conversations/${id}`),
  rename: (id: string, title: string) =>
    apiFetch<{ conversation: ConversationSummary }>(`/conversations/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ title }),
    }),
  clear: (id: string) =>
    apiFetch<{ message: string }>(`/conversations/${id}/clear`, { method: "POST" }),
  remove: (id: string) =>
    apiFetch<{ message: string }>(`/conversations/${id}`, { method: "DELETE" }),
};

export const documentsApi = {
  list: () => apiFetch<{ documents: DocumentItem[]; total_count: number }>("/documents"),
  loadDemo: () =>
    apiFetch<{ loaded: string[]; skipped: string[]; documents: DocumentItem[] }>(
      "/documents/load-demo",
      { method: "POST" }
    ),
  delete: (documentId: string) =>
    apiFetch<{ message: string }>(`/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    }),
  upload: (file: File, onProgress?: (pct: number) => void) =>
    new Promise<{ document: DocumentItem; message: string }>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE}/documents/upload`);
      const token = getStoredToken();
      if (token) {
        xhr.setRequestHeader("Authorization", `Bearer ${token}`);
      }
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        try {
          const parsed = JSON.parse(xhr.responseText || "{}");
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(parsed);
          } else {
            reject(new Error(parsed.error || `Upload failed (${xhr.status})`));
          }
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error while uploading PDF"));
      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    }),
};

export interface StreamCallbacks {
  onConversation?: (conv: ConversationSummary) => void;
  onMetadata?: (meta: {
    citations: SourceCitation[];
    tool_traces?: ToolTrace[];
    steps?: string[];
    pending_action?: PendingAction | null;
    status?: string;
    retry_count?: number;
    duration_ms?: number;
    pipeline?: string;
    model?: string;
    retrieval_mode?: string;
    rerank_applied?: boolean;
    was_rewritten?: boolean;
    rewritten_query?: string | null;
  }) => void;
  onToken?: (token: string) => void;
  onDone?: (info: { message_id: string; duration_ms: number }) => void;
}

export async function streamChatQuery(
  payload: {
    conversation_id?: string;
    query: string;
    mode: QueryMode;
    retrieval_mode: RetrievalMode;
    enable_query_rewriting: boolean;
    enable_reranking: boolean;
    rerank_method?: "llm" | "cross_score";
    document_id?: string | null;
    top_k?: number;
    approval_status?: "approved" | "rejected";
  },
  callbacks: StreamCallbacks
): Promise<void> {
  const token = getStoredToken();
  const resp = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(payload),
  });

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    throw new Error(err.error || `Stream failed (${resp.status})`);
  }

  const reader = resp.body?.getReader();
  if (!reader) {
    throw new Error("Streaming not supported by browser");
  }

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
      if (!raw) continue;

      const ev = JSON.parse(raw) as Record<string, unknown>;
      if (ev.type === "conversation" && ev.conversation) {
        callbacks.onConversation?.(ev.conversation as ConversationSummary);
      } else if (ev.type === "metadata") {
        callbacks.onMetadata?.({
          citations: (ev.citations as SourceCitation[]) || [],
          tool_traces: (ev.tool_traces as ToolTrace[]) || [],
          steps: (ev.steps as string[]) || [],
          pending_action: (ev.pending_action as PendingAction | null) || null,
          status: ev.status as string | undefined,
          retry_count: ev.retry_count as number | undefined,
          duration_ms: ev.duration_ms as number | undefined,
          pipeline: ev.pipeline as string | undefined,
          model: ev.model as string | undefined,
          retrieval_mode: ev.retrieval_mode as string | undefined,
          rerank_applied: ev.rerank_applied as boolean | undefined,
          was_rewritten: ev.was_rewritten as boolean | undefined,
          rewritten_query: ev.rewritten_query as string | null | undefined,
        });
      } else if (ev.type === "token") {
        callbacks.onToken?.(String(ev.token || ""));
      } else if (ev.type === "done") {
        callbacks.onDone?.({
          message_id: String(ev.message_id || ""),
          duration_ms: Number(ev.duration_ms || 0),
        });
      } else if (ev.type === "error") {
        throw new Error(String(ev.error || "Streaming error"));
      }
    }
  }
}
