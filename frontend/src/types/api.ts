export interface UserProfile {
  id: string;
  name: string;
  email: string;
  role: string;
  isDemo: boolean;
}

export type QueryMode = "agent" | "custom_rag" | "langchain_rag" | "general";
export type RetrievalMode = "hybrid" | "dense" | "sparse";

export interface SourceCitation {
  document_name: string;
  page_numbers: number[];
  chunk_preview: string;
  relevance_score: number;
}

export interface ToolTrace {
  tool_name: string;
  args: Record<string, unknown>;
  result: unknown;
  success: boolean;
}

export interface PendingAction {
  action_type: string;
  description: string;
  parameters: Record<string, unknown>;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  mode?: QueryMode | string | null;
  pipeline?: string | null;
  citations: SourceCitation[];
  tool_traces: ToolTrace[];
  steps: string[];
  pending_action?: PendingAction | null;
  status?: string | null;
  retry_count?: number;
  duration_ms?: number | null;
  model?: string | null;
  retrieval_mode?: string;
  rerank_applied?: boolean;
  was_rewritten?: boolean;
  rewritten_query?: string | null;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  user_id: string;
  title: string;
  mode: string;
  created_at: string;
  updated_at: string;
}

export interface DocumentItem {
  id: string;
  user_id: string;
  document_id: string;
  document_name: string;
  size_bytes: number;
  total_pages: number;
  total_chunks: number;
  status: string;
  created_at: string;
}

export interface SystemHealth {
  gateway: string;
  demo_mode_enabled: boolean;
  ai_service: {
    status: string;
    ollama_connected?: boolean;
    model_available?: boolean;
    model?: string;
    embedding_model?: string;
    embedding_model_available?: boolean;
    llm_provider?: string;
    embed_provider?: string;
  };
}
