import { Activity, Cpu, Database, Layers, Server, ShieldCheck } from "lucide-react";
import { SystemHealth } from "../types/api";

export function ArchitectureView({ health }: { health: SystemHealth | null }) {
  const ai = health?.ai_service;
  const isHealthy = ai?.status === "healthy";

  return (
    <div className="flex-1 overflow-y-auto p-4 sm:p-8 max-w-6xl mx-auto w-full space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-white">System Health &amp; Architecture</h1>
        <p className="text-sm text-slate-400 mt-1">
          Live service diagnostics, inference backend configuration, and multi-tier RAG + LangGraph architecture.
        </p>
      </div>

      {/* Status Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          icon={<Server className="h-4 w-4 text-indigo-400" />}
          label="API Gateway"
          value={health?.gateway || "checking..."}
          sub="Express + TypeScript + SQLite WAL"
          ok={health?.gateway === "healthy"}
        />
        <MetricCard
          icon={<Activity className="h-4 w-4 text-emerald-400" />}
          label="AI Service"
          value={ai?.status || "unreachable"}
          sub="FastAPI + ChromaDB + BM25"
          ok={isHealthy}
        />
        <MetricCard
          icon={<Cpu className="h-4 w-4 text-violet-400" />}
          label="Inference Provider"
          value={`${ai?.llm_provider || "ollama"} · ${ai?.model || "llama3.2:3b"}`}
          sub={ai?.ollama_connected ? "Connected & Ready" : "Check provider host"}
          ok={Boolean(ai?.ollama_connected)}
        />
        <MetricCard
          icon={<Database className="h-4 w-4 text-sky-400" />}
          label="Embedding Model"
          value={ai?.embedding_model || "nomic-embed-text"}
          sub={`Provider: ${ai?.embed_provider || "ollama"}`}
          ok={Boolean(ai?.embedding_model_available)}
        />
      </div>

      {/* Architecture Overview */}
      <div className="rounded-2xl border border-slate-800 bg-[#0e1422] p-6 space-y-5">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <Layers className="h-4 w-4 text-indigo-400" />
          End-to-End Request &amp; Isolation Flow
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div className="rounded-xl border border-slate-800 bg-[#090d16] p-4 space-y-2">
            <div className="font-semibold text-indigo-300">1. Client SPA (React + TS)</div>
            <p className="text-slate-400 leading-relaxed">
              Streams Server-Sent Events (`SSE`), enforces token session persistence, validates PDF uploads client-side,
              and displays verified page citations alongside operational LangGraph traces.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#090d16] p-4 space-y-2">
            <div className="font-semibold text-violet-300">2. Security Gateway (Node + Express)</div>
            <p className="text-slate-400 leading-relaxed">
              Scrypt password hashing, JWT authentication, per-route rate limiting, Helmet headers, SQLite WAL
              conversation/document ownership checks, and `X-Internal-API-Key` service signing.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#090d16] p-4 space-y-2">
            <div className="font-semibold text-sky-300">3. AI Engine (Python + FastAPI)</div>
            <p className="text-slate-400 leading-relaxed">
              Runs Custom Hybrid RAG (Dense + BM25 + RRF + Reranking + Query Rewriting), LangChain LCEL, and
              LangGraph cyclic agent workflows backed by durable SQLite checkpointing and prompt-injection fences.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/20 bg-emerald-500/5 px-4 py-3 text-xs text-emerald-300">
          <ShieldCheck className="h-4 w-4 shrink-0" />
          <span>
            Every vector search, BM25 lookup, document delete, and LangGraph checkpoint thread is partitioned by
            authenticated user identity (`user_id`).
          </span>
        </div>
      </div>
    </div>
  );
}

function MetricCard({
  icon,
  label,
  value,
  sub,
  ok,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  sub: string;
  ok: boolean;
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-[#0e1422] p-4 space-y-2">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span className="inline-flex items-center gap-1.5">{icon} {label}</span>
        <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-amber-400"}`} />
      </div>
      <div className="text-sm font-semibold text-white truncate" title={value}>
        {value}
      </div>
      <div className="text-[11px] text-slate-500">{sub}</div>
    </div>
  );
}
