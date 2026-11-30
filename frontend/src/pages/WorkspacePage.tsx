import React, { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  AlertCircle,
  BookOpen,
  Bot,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Eraser,
  FileText,
  FolderOpen,
  Layers,
  LogOut,
  Menu,
  MessageSquarePlus,
  PanelRightOpen,
  Send,
  Settings2,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import { ArchitectureView } from "../components/ArchitectureView";
import { DocumentsView } from "../components/DocumentsView";
import { SourceInspectorPanel } from "../components/SourceInspectorPanel";
import { useAuth } from "../context/AuthContext";
import {
  conversationsApi,
  documentsApi,
  healthApi,
  streamChatQuery,
} from "../lib/api";
import {
  ChatMessage,
  ConversationSummary,
  DocumentItem,
  QueryMode,
  RetrievalMode,
  SystemHealth,
} from "../types/api";

type SidebarTab = "chat" | "documents" | "architecture";

const SUGGESTED_PROMPTS = [
  {
    label: "What is our remote work and hybrid policy?",
    mode: "custom_rag" as QueryMode,
  },
  {
    label: "Compare Project Orion BM25 vs Dense latency benchmarks",
    mode: "agent" as QueryMode,
  },
  {
    label: "What encryption and MFA standards does NexusCorp enforce?",
    mode: "custom_rag" as QueryMode,
  },
  {
    label: "Calculate 450000 * 0.28",
    mode: "agent" as QueryMode,
  },
];

export function WorkspacePage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [activeNav, setActiveNav] = useState<SidebarTab>("chat");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(true);

  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);

  // Query controls
  const [queryInput, setQueryInput] = useState("");
  const [mode, setMode] = useState<QueryMode>("agent");
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [enableReranking, setEnableReranking] = useState(false);
  const [enableQueryRewriting, setEnableQueryRewriting] = useState(true);
  const [selectedDocId, setSelectedDocId] = useState<string>("");
  const [showOptions, setShowOptions] = useState(false);

  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const refreshSidebarData = useCallback(async () => {
    try {
      const [convRes, docRes, healthRes] = await Promise.all([
        conversationsApi.list(),
        documentsApi.list(),
        healthApi.get(),
      ]);
      setConversations(convRes.conversations);
      setDocuments(docRes.documents);
      setHealth(healthRes);
    } catch {
      // handled per interaction
    }
  }, []);

  useEffect(() => {
    void refreshSidebarData();
  }, [refreshSidebarData]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  const loadConversation = async (id: string) => {
    setError(null);
    setActiveConvId(id);
    setActiveNav("chat");
    setMobileMenuOpen(false);
    try {
      const res = await conversationsApi.get(id);
      setMessages(res.messages);
      const lastAssistant = [...res.messages].reverse().find((m) => m.role === "assistant");
      setSelectedMessageId(lastAssistant?.id || null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load conversation");
    }
  };

  const handleNewConversation = () => {
    setActiveConvId(null);
    setMessages([]);
    setSelectedMessageId(null);
    setError(null);
    setActiveNav("chat");
    setMobileMenuOpen(false);
  };

  const handleClearConversation = async () => {
    if (!activeConvId) {
      setMessages([]);
      return;
    }
    try {
      await conversationsApi.clear(activeConvId);
      setMessages([]);
      setSelectedMessageId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear conversation");
    }
  };

  const handleDeleteConversation = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await conversationsApi.remove(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConvId === id) {
        handleNewConversation();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete conversation");
    }
  };

  const submitQuery = async (
    overrideQuery?: string,
    overrideMode?: QueryMode,
    approvalStatus?: "approved" | "rejected"
  ) => {
    const text = (overrideQuery ?? queryInput).trim();
    if (!text || sending) return;

    const targetMode = overrideMode ?? mode;
    setError(null);
    setSending(true);
    if (!approvalStatus) {
      setQueryInput("");
    }

    const tempUserId = `temp_u_${Date.now()}`;
    const tempAssistantId = `temp_a_${Date.now()}`;

    const nowIso = new Date().toISOString();
    if (!approvalStatus) {
      setMessages((prev) => [
        ...prev,
        {
          id: tempUserId,
          conversation_id: activeConvId || "pending",
          role: "user",
          content: text,
          mode: targetMode,
          citations: [],
          tool_traces: [],
          steps: [],
          created_at: nowIso,
        },
        {
          id: tempAssistantId,
          conversation_id: activeConvId || "pending",
          role: "assistant",
          content: "",
          mode: targetMode,
          citations: [],
          tool_traces: [],
          steps: [],
          status: "streaming",
          created_at: nowIso,
        },
      ]);
    } else {
      setMessages((prev) => [
        ...prev,
        {
          id: tempAssistantId,
          conversation_id: activeConvId || "pending",
          role: "assistant",
          content: "",
          mode: targetMode,
          citations: [],
          tool_traces: [],
          steps: [],
          status: "streaming",
          created_at: nowIso,
        },
      ]);
    }

    setSelectedMessageId(tempAssistantId);

    let resolvedConvId = activeConvId;

    try {
      await streamChatQuery(
        {
          conversation_id: activeConvId || undefined,
          query: text,
          mode: targetMode,
          retrieval_mode: retrievalMode,
          enable_query_rewriting: enableQueryRewriting,
          enable_reranking: enableReranking,
          rerank_method: "cross_score",
          document_id: selectedDocId || null,
          top_k: 5,
          approval_status: approvalStatus,
        },
        {
          onConversation: (conv) => {
            resolvedConvId = conv.id;
            setActiveConvId(conv.id);
            setConversations((prev) => {
              const filtered = prev.filter((c) => c.id !== conv.id);
              return [conv, ...filtered];
            });
          },
          onMetadata: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      citations: meta.citations || [],
                      tool_traces: meta.tool_traces || [],
                      steps: meta.steps || [],
                      pending_action: meta.pending_action || null,
                      status: meta.status || "completed",
                      retry_count: meta.retry_count ?? 0,
                      duration_ms: meta.duration_ms ?? null,
                      pipeline: meta.pipeline || targetMode,
                      model: meta.model || m.model,
                      retrieval_mode: meta.retrieval_mode,
                      rerank_applied: meta.rerank_applied,
                      was_rewritten: meta.was_rewritten,
                      rewritten_query: meta.rewritten_query,
                    }
                  : m
              )
            );
          },
          onToken: (tok) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId ? { ...m, content: m.content + tok } : m
              )
            );
          },
          onDone: (info) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === tempAssistantId
                  ? {
                      ...m,
                      id: info.message_id || m.id,
                      duration_ms: m.duration_ms ?? info.duration_ms,
                    }
                  : m
              )
            );
            if (info.message_id) {
              setSelectedMessageId(info.message_id);
            }
          },
        }
      );

      // Sync persisted messages cleanly if conversation ID is resolved
      if (resolvedConvId) {
        const refreshed = await conversationsApi.get(resolvedConvId);
        setMessages(refreshed.messages);
        const lastAst = [...refreshed.messages].reverse().find((m) => m.role === "assistant");
        if (lastAst) setSelectedMessageId(lastAst.id);
      }
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : "Failed to generate answer";
      setError(errMsg);
      setMessages((prev) => prev.filter((m) => m.id !== tempAssistantId));
    } finally {
      setSending(false);
    }
  };

  const selectedMessage =
    messages.find((m) => m.id === selectedMessageId && m.role === "assistant") ||
    [...messages].reverse().find((m) => m.role === "assistant") ||
    null;

  const copyContent = (id: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1600);
  };

  const handleLogout = async () => {
    await logout();
    navigate("/");
  };

  const modeLabel = (m: QueryMode) => {
    switch (m) {
      case "agent":
        return "Agentic (LangGraph)";
      case "custom_rag":
        return "Custom Hybrid RAG";
      case "langchain_rag":
        return "LangChain RAG";
      case "general":
        return "General Chat";
    }
  };

  return (
    <div className="h-screen w-screen overflow-hidden bg-[#090d16] text-slate-100 flex">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* LEFT SIDEBAR */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-72 bg-[#0b101b] border-r border-slate-800/80 flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand Header */}
        <div className="p-4 border-b border-slate-800/80 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center">
              <Sparkles className="h-4 w-4 text-white" />
            </div>
            <div>
              <div className="text-sm font-semibold text-white leading-none">Nexus AI</div>
              <div className="text-[11px] text-slate-400 mt-1 flex items-center gap-1.5">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health?.ai_service?.status === "healthy" ? "bg-emerald-400" : "bg-amber-400"
                  }`}
                />
                {health?.ai_service?.model || "llama3.2:3b"}
              </div>
            </div>
          </div>
          <button
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden rounded-lg p-1 text-slate-400 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Primary Navigation */}
        <div className="p-3 space-y-1 border-b border-slate-800/80">
          <NavButton
            active={activeNav === "chat"}
            icon={<Sparkles className="h-4 w-4" />}
            label="Ask AI Workspace"
            onClick={() => {
              setActiveNav("chat");
              setMobileMenuOpen(false);
            }}
          />
          <NavButton
            active={activeNav === "documents"}
            icon={<FolderOpen className="h-4 w-4" />}
            label={`Source Library (${documents.length})`}
            onClick={() => {
              setActiveNav("documents");
              setMobileMenuOpen(false);
            }}
          />
          <NavButton
            active={activeNav === "architecture"}
            icon={<Cpu className="h-4 w-4" />}
            label="System & Architecture"
            onClick={() => {
              setActiveNav("architecture");
              setMobileMenuOpen(false);
            }}
          />
        </div>

        {/* Conversations History */}
        <div className="flex-1 flex flex-col min-h-0 p-3">
          <button
            onClick={handleNewConversation}
            className="w-full flex items-center justify-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-500/10 hover:bg-indigo-500/20 px-3 py-2 text-xs font-semibold text-indigo-300 transition cursor-pointer mb-3"
          >
            <MessageSquarePlus className="h-4 w-4" />
            New Conversation
          </button>

          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 px-2 mb-2">
            Conversation History
          </div>

          <div className="flex-1 overflow-y-auto space-y-1 pr-1">
            {conversations.length === 0 ? (
              <div className="px-2 py-4 text-xs text-slate-500 text-center">
                No conversations yet. Ask a question to begin.
              </div>
            ) : (
              conversations.map((conv) => {
                const isActive = conv.id === activeConvId && activeNav === "chat";
                return (
                  <div
                    key={conv.id}
                    onClick={() => loadConversation(conv.id)}
                    className={`group flex items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-xs cursor-pointer transition ${
                      isActive
                        ? "bg-slate-800/90 text-white font-medium"
                        : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                    }`}
                  >
                    <span className="truncate">{conv.title}</span>
                    <button
                      onClick={(e) => handleDeleteConversation(conv.id, e)}
                      className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-slate-700 text-slate-400 hover:text-rose-300 transition"
                      title="Delete conversation"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* User Profile Footer */}
        <div className="p-3 border-t border-slate-800/80 bg-[#090d16]/70">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="text-xs font-semibold text-white truncate flex items-center gap-1.5">
                {user?.name}
                {user?.isDemo && (
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] text-indigo-300">
                    DEMO
                  </span>
                )}
              </div>
              <div className="text-[11px] text-slate-500 truncate">{user?.email}</div>
            </div>
            <button
              onClick={handleLogout}
              className="rounded-lg p-2 text-slate-400 hover:bg-slate-800 hover:text-white transition cursor-pointer"
              title="Sign out"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT REGION */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Mobile/Context Bar */}
        <header className="h-14 border-b border-slate-800/80 bg-[#0b101b]/70 backdrop-blur-md px-4 flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="text-sm font-medium text-white truncate">
              {activeNav === "chat"
                ? conversations.find((c) => c.id === activeConvId)?.title || "Enterprise Knowledge Workspace"
                : activeNav === "documents"
                ? "Document Management & Indexing"
                : "System Health & Architecture"}
            </div>
          </div>

          {activeNav === "chat" && (
            <div className="flex items-center gap-2">
              {messages.length > 0 && (
                <button
                  onClick={handleClearConversation}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 hover:bg-slate-800 px-2.5 py-1.5 text-xs text-slate-300 transition cursor-pointer"
                  title="Clear messages in this thread"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Clear</span>
                </button>
              )}
              <button
                onClick={() => setInspectorOpen((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs transition cursor-pointer ${
                  inspectorOpen
                    ? "border-indigo-500/40 bg-indigo-500/10 text-indigo-300"
                    : "border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800"
                }`}
              >
                <PanelRightOpen className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Inspector</span>
              </button>
            </div>
          )}
        </header>

        {/* Workspace Switcher */}
        {activeNav === "documents" ? (
          <DocumentsView
            documents={documents}
            onRefresh={refreshSidebarData}
            onAskAboutDocument={(doc) => {
              setSelectedDocId(doc.document_id);
              setMode("custom_rag");
              setActiveNav("chat");
            }}
          />
        ) : activeNav === "architecture" ? (
          <ArchitectureView health={health} />
        ) : (
          <div className="flex-1 flex min-h-0 relative">
            {/* CENTER CHAT COLUMN */}
            <div className="flex-1 flex flex-col min-w-0">
              {/* Messages / Empty State */}
              <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-6">
                <div className="mx-auto max-w-3xl space-y-6">
                  {messages.length === 0 ? (
                    <div className="pt-8 sm:pt-14 space-y-8">
                      <div className="text-center space-y-3">
                        <div className="mx-auto h-12 w-12 rounded-2xl bg-gradient-to-br from-indigo-500/20 to-violet-500/20 border border-indigo-500/30 flex items-center justify-center">
                          <Sparkles className="h-6 w-6 text-indigo-400" />
                        </div>
                        <h2 className="text-2xl font-semibold text-white">
                          Ask Nexus AI anything about your enterprise knowledge
                        </h2>
                        <p className="text-sm text-slate-400 max-w-xl mx-auto">
                          {documents.length > 0
                            ? `${documents.length} PDF document(s) indexed and ready. Choose Custom Hybrid RAG, LangChain RAG, LangGraph Agent, or General Chat below.`
                            : "No documents indexed yet. Visit Source Library to upload PDFs or load the Enterprise Demo Corpus."}
                        </p>
                      </div>

                      {/* Quick Mode Summary Cards */}
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                        {(["agent", "custom_rag", "langchain_rag", "general"] as QueryMode[]).map((m) => (
                          <button
                            key={m}
                            onClick={() => setMode(m)}
                            className={`rounded-xl border p-3 text-left transition cursor-pointer ${
                              mode === m
                                ? "border-indigo-500 bg-indigo-500/10"
                                : "border-slate-800 bg-[#0e1422] hover:border-slate-700"
                            }`}
                          >
                            <div className="text-xs font-semibold text-white">{modeLabel(m)}</div>
                            <div className="text-[11px] text-slate-400 mt-0.5">
                              {m === "agent"
                                ? "Tools + RAG + HITL"
                                : m === "custom_rag"
                                ? "Hybrid BM25 + RRF"
                                : m === "langchain_rag"
                                ? "LCEL Chroma"
                                : "Direct LLM"}
                            </div>
                          </button>
                        ))}
                      </div>

                      {/* Suggested Prompts */}
                      <div className="space-y-2.5">
                        <div className="text-xs font-medium text-slate-500">Suggested Questions</div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                          {SUGGESTED_PROMPTS.map((item, idx) => (
                            <button
                              key={idx}
                              onClick={() => {
                                setMode(item.mode);
                                void submitQuery(item.label, item.mode);
                              }}
                              className="rounded-xl border border-slate-800 bg-[#0e1422] hover:border-indigo-500/40 hover:bg-slate-900/70 p-3.5 text-left text-xs text-slate-300 transition cursor-pointer flex items-center justify-between gap-2"
                            >
                              <span>{item.label}</span>
                              <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-indigo-300">
                                {item.mode === "agent" ? "Agent" : "RAG"}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  ) : (
                    messages.map((msg) => {
                      const isUser = msg.role === "user";
                      const isSelected = msg.id === selectedMessage?.id;
                      const isGrounded = (msg.citations?.length || 0) > 0;
                      const isWaitingApproval = msg.status === "interrupted_pending_approval" && msg.pending_action;

                      if (isUser) {
                        return (
                          <div key={msg.id} className="flex justify-end">
                            <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-indigo-600/20 border border-indigo-500/30 px-4 py-3 text-sm text-white">
                              {msg.content}
                            </div>
                          </div>
                        );
                      }

                      return (
                        <div
                          key={msg.id}
                          onClick={() => setSelectedMessageId(msg.id)}
                          className={`rounded-2xl border p-4 sm:p-5 transition cursor-pointer ${
                            isSelected
                              ? "border-indigo-500/50 bg-[#0f1625]"
                              : "border-slate-800/90 bg-[#0e1422] hover:border-slate-700"
                          }`}
                        >
                          {/* Assistant Card Header */}
                          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                            <div className="flex items-center gap-2">
                              <div className="h-6 w-6 rounded-md bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center">
                                <Bot className="h-3.5 w-3.5 text-white" />
                              </div>
                              <span className="text-xs font-semibold text-white">Nexus AI</span>
                              {isGrounded ? (
                                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                                  <FileText className="h-3 w-3" />
                                  Document Grounded ({msg.citations.length})
                                </span>
                              ) : (msg.tool_traces?.length || 0) > 0 ? (
                                <span className="inline-flex items-center gap-1 rounded-full bg-violet-500/10 border border-violet-500/30 px-2 py-0.5 text-[10px] font-medium text-violet-300">
                                  Tool Assisted
                                </span>
                              ) : (
                                <span className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2 py-0.5 text-[10px] font-medium text-slate-400">
                                  General Response
                                </span>
                              )}
                            </div>

                            <div className="flex items-center gap-2 text-[11px] text-slate-500">
                              {msg.duration_ms ? <span>{Math.round(msg.duration_ms)}ms</span> : null}
                              <button
                                onClick={(e) => {
                                  e.stopPropagation();
                                  copyContent(msg.id, msg.content);
                                }}
                                className="rounded p-1 hover:bg-slate-800 text-slate-400 hover:text-white"
                                title="Copy response"
                              >
                                {copiedId === msg.id ? (
                                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                                ) : (
                                  <Copy className="h-3.5 w-3.5" />
                                )}
                              </button>
                            </div>
                          </div>

                          {/* Answer Text */}
                          <div className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
                            {msg.content || (
                              <span className="inline-flex items-center gap-2 text-slate-400 animate-pulse">
                                Thinking &amp; retrieving knowledge...
                              </span>
                            )}
                          </div>

                          {/* HITL Approval Gate UI */}
                          {isWaitingApproval && msg.pending_action && (
                            <div
                              onClick={(e) => e.stopPropagation()}
                              className="mt-4 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 space-y-3"
                            >
                              <div className="flex items-start gap-2.5">
                                <ShieldAlert className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
                                <div>
                                  <div className="text-xs font-semibold text-amber-200">
                                    Human Operator Authorization Required
                                  </div>
                                  <div className="text-xs text-amber-100/80 mt-1">
                                    {msg.pending_action.description}
                                  </div>
                                </div>
                              </div>
                              <div className="flex items-center gap-2.5">
                                <button
                                  onClick={() => void submitQuery("Proceed with approved action", "agent", "approved")}
                                  disabled={sending}
                                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-white transition cursor-pointer disabled:opacity-50"
                                >
                                  <CheckCircle2 className="h-3.5 w-3.5" />
                                  Approve &amp; Execute
                                </button>
                                <button
                                  onClick={() => void submitQuery("Reject proposed action", "agent", "rejected")}
                                  disabled={sending}
                                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 px-3.5 py-1.5 text-xs font-semibold text-rose-200 transition cursor-pointer disabled:opacity-50"
                                >
                                  <XCircle className="h-3.5 w-3.5" />
                                  Reject
                                </button>
                              </div>
                            </div>
                          )}

                          {/* Citations Pill Row */}
                          {isGrounded && (
                            <div className="mt-3.5 pt-3 border-t border-slate-800/80 flex flex-wrap items-center gap-2">
                              <span className="text-[11px] text-slate-500">Sources:</span>
                              {msg.citations.map((cit, ci) => (
                                <button
                                  key={ci}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    setSelectedMessageId(msg.id);
                                    setInspectorOpen(true);
                                  }}
                                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-700/80 bg-slate-900 hover:border-indigo-500/40 px-2 py-1 text-[11px] text-slate-300 transition cursor-pointer"
                                >
                                  <FileText className="h-3 w-3 text-sky-400" />
                                  <span>{cit.document_name}</span>
                                  <span className="text-slate-500">p.{cit.page_numbers.join(",")}</span>
                                </button>
                              ))}
                            </div>
                          )}

                          {/* Quick Inspector Trigger */}
                          <div className="mt-2.5 flex items-center justify-between text-[11px] text-slate-500">
                            <span>Pipeline: {msg.pipeline || msg.mode || "agent"}</span>
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                setSelectedMessageId(msg.id);
                                setInspectorOpen(true);
                              }}
                              className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300 font-medium cursor-pointer"
                            >
                              <BookOpen className="h-3 w-3" />
                              Inspect Sources &amp; Trace
                            </button>
                          </div>
                        </div>
                      );
                    })
                  )}
                  <div ref={messagesEndRef} />
                </div>
              </div>

              {/* Error Banner */}
              {error && (
                <div className="mx-4 sm:mx-6 mb-2">
                  <div className="mx-auto max-w-3xl flex items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300">
                    <span className="inline-flex items-center gap-2">
                      <AlertCircle className="h-4 w-4 shrink-0" />
                      {error}
                    </span>
                    <button onClick={() => setError(null)} className="hover:text-white">
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              )}

              {/* Bottom Composer Card (Matching Sleek Dark SaaS Input) */}
              <div className="p-3 sm:p-5 border-t border-slate-800/80 bg-[#0b101b]/70">
                <div className="mx-auto max-w-3xl space-y-2.5">
                  {/* Optional Advanced Retrieval Controls Drawer */}
                  {showOptions && (
                    <div className="rounded-xl border border-slate-800 bg-[#0e1422] p-3.5 grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                      <div>
                        <label className="block text-[11px] text-slate-400 mb-1">Retrieval Strategy</label>
                        <select
                          value={retrievalMode}
                          onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                          disabled={mode !== "custom_rag"}
                          className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white disabled:opacity-50"
                        >
                          <option value="hybrid">Hybrid (Dense + BM25 RRF)</option>
                          <option value="dense">Dense Vector Only</option>
                          <option value="sparse">Sparse BM25 Keywords</option>
                        </select>
                      </div>

                      <label className="flex items-center gap-2 cursor-pointer self-end pb-1.5">
                        <input
                          type="checkbox"
                          checked={enableQueryRewriting}
                          onChange={(e) => setEnableQueryRewriting(e.target.checked)}
                          className="rounded border-slate-700 bg-slate-900 text-indigo-500"
                        />
                        <span className="text-slate-300">Query Rewriting</span>
                      </label>

                      <label className="flex items-center gap-2 cursor-pointer self-end pb-1.5">
                        <input
                          type="checkbox"
                          checked={enableReranking}
                          onChange={(e) => setEnableReranking(e.target.checked)}
                          className="rounded border-slate-700 bg-slate-900 text-indigo-500"
                        />
                        <span className="text-slate-300">Post-Retrieval Reranking</span>
                      </label>
                    </div>
                  )}

                  {/* Input Box */}
                  <div className="rounded-2xl border border-slate-700/80 bg-[#0e1422] focus-within:border-indigo-500/70 transition p-3 shadow-lg">
                    <textarea
                      rows={2}
                      value={queryInput}
                      onChange={(e) => setQueryInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && !e.shiftKey) {
                          e.preventDefault();
                          void submitQuery();
                        }
                      }}
                      placeholder="Ask a question about company documents, run calculations, or chat..."
                      className="w-full resize-none bg-transparent text-sm text-white placeholder-slate-500 focus:outline-none"
                    />

                    {/* Controls Bar inside Input Card */}
                    <div className="mt-2.5 pt-2.5 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        {/* Mode Selector */}
                        <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs">
                          <Layers className="h-3.5 w-3.5 text-indigo-400" />
                          <select
                            value={mode}
                            onChange={(e) => setMode(e.target.value as QueryMode)}
                            className="bg-transparent text-xs text-slate-200 focus:outline-none cursor-pointer"
                          >
                            <option value="agent" className="bg-slate-900">Agentic (LangGraph)</option>
                            <option value="custom_rag" className="bg-slate-900">Custom Hybrid RAG</option>
                            <option value="langchain_rag" className="bg-slate-900">LangChain RAG</option>
                            <option value="general" className="bg-slate-900">General Chat</option>
                          </select>
                        </div>

                        {/* Document Scope Selector */}
                        <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs max-w-[190px]">
                          <FileText className="h-3.5 w-3.5 text-sky-400 shrink-0" />
                          <select
                            value={selectedDocId}
                            onChange={(e) => {
                              setSelectedDocId(e.target.value);
                              if (e.target.value && mode === "general") {
                                setMode("custom_rag");
                              }
                            }}
                            className="bg-transparent text-xs text-slate-200 focus:outline-none truncate cursor-pointer"
                          >
                            <option value="" className="bg-slate-900">All Documents</option>
                            {documents.map((doc) => (
                              <option key={doc.document_id} value={doc.document_id} className="bg-slate-900">
                                {doc.document_name}
                              </option>
                            ))}
                          </select>
                        </div>

                        {/* Retrieval Tune Toggle */}
                        <button
                          type="button"
                          onClick={() => setShowOptions((v) => !v)}
                          className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs transition cursor-pointer ${
                            showOptions
                              ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-300"
                              : "border-slate-700/80 bg-slate-900 text-slate-300 hover:text-white"
                          }`}
                          title="Retrieval options"
                        >
                          <SlidersHorizontal className="h-3.5 w-3.5" />
                          <span className="hidden sm:inline">Tune</span>
                        </button>

                        {/* Quick Jump to Upload */}
                        <button
                          type="button"
                          onClick={() => setActiveNav("documents")}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1 text-xs text-slate-300 hover:text-white transition cursor-pointer"
                          title="Manage PDFs"
                        >
                          <Settings2 className="h-3.5 w-3.5" />
                          <span className="hidden sm:inline">PDFs</span>
                        </button>
                      </div>

                      <button
                        type="button"
                        onClick={() => void submitQuery()}
                        disabled={sending || !queryInput.trim()}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 px-4 py-1.5 text-xs font-semibold text-white shadow-md shadow-indigo-500/20 transition cursor-pointer disabled:opacity-50"
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        {sending ? "Generating..." : "Ask AI"}
                        <Send className="h-3 w-3 ml-0.5" />
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* RIGHT INSPECTOR PANEL (Desktop fixed width, Mobile slide-over) */}
            {inspectorOpen && (
              <div className="fixed inset-y-0 right-0 z-40 w-80 sm:w-96 lg:static lg:z-0 lg:w-96 shrink-0 shadow-2xl lg:shadow-none">
                <SourceInspectorPanel
                  message={selectedMessage}
                  onClose={() => setInspectorOpen(false)}
                />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function NavButton({
  active,
  icon,
  label,
  onClick,
}: {
  active: boolean;
  icon: React.ReactNode;
  label: string;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className={`w-full flex items-center gap-2.5 rounded-xl px-3 py-2 text-xs font-medium transition cursor-pointer ${
        active
          ? "bg-indigo-600/20 text-indigo-200 border border-indigo-500/30"
          : "text-slate-400 hover:bg-slate-900 hover:text-slate-200 border border-transparent"
      }`}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
}
