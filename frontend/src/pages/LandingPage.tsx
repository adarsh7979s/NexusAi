import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  ArrowRight,
  Bot,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  Layers,
  Lock,
  Search,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";

export function LandingPage() {
  const { user, demoLogin } = useAuth();
  const navigate = useNavigate();
  const [demoLoading, setDemoLoading] = useState(false);
  const [demoError, setDemoError] = useState<string | null>(null);

  const handleDemoStart = async () => {
    setDemoLoading(true);
    setDemoError(null);
    try {
      await demoLogin();
      navigate("/app");
    } catch (err) {
      setDemoError(err instanceof Error ? err.message : "Could not start demo session");
    } finally {
      setDemoLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#090d16] text-slate-100 flex flex-col">
      {/* Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#090d16]/85 backdrop-blur-md">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <Sparkles className="h-5 w-5 text-white" />
            </div>
            <div>
              <span className="font-semibold text-base tracking-tight text-white">Nexus AI</span>
              <span className="ml-2 hidden sm:inline-block rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[11px] font-medium text-indigo-300">
                Enterprise Knowledge OS
              </span>
            </div>
          </div>

          <nav className="flex items-center gap-3">
            {user ? (
              <Link
                to="/app"
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 px-4 py-2 text-sm font-medium text-white transition"
              >
                Open Workspace <ArrowRight className="h-4 w-4" />
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="rounded-lg px-3.5 py-2 text-sm font-medium text-slate-300 hover:text-white hover:bg-slate-800/60 transition"
                >
                  Sign In
                </Link>
                <Link
                  to="/register"
                  className="rounded-lg bg-indigo-600 hover:bg-indigo-500 px-4 py-2 text-sm font-medium text-white shadow-sm shadow-indigo-500/25 transition"
                >
                  Get Started
                </Link>
              </>
            )}
          </nav>
        </div>
      </header>

      {/* Hero Section */}
      <main className="flex-1">
        <section className="relative overflow-hidden py-16 sm:py-24 px-4 sm:px-6 lg:px-8">
          <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top,rgba(99,102,241,0.16),transparent_60%)]" />
          <div className="relative mx-auto max-w-5xl text-center">
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-700/80 bg-slate-900/80 px-3.5 py-1.5 text-xs font-medium text-slate-300 mb-6">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              Hybrid RAG + LangChain LCEL + Stateful LangGraph Agent
            </div>

            <h1 className="text-4xl sm:text-5xl lg:text-6xl font-bold tracking-tight text-white leading-tight">
              Verifiable Answers from Your{" "}
              <span className="bg-gradient-to-r from-indigo-400 via-violet-400 to-sky-400 bg-clip-text text-transparent">
                Enterprise Documents
              </span>
            </h1>

            <p className="mt-6 max-w-2xl mx-auto text-base sm:text-lg text-slate-400 leading-relaxed">
              Nexus AI unifies custom Hybrid Retrieval (ChromaDB + BM25 + RRF), LangChain pipelines,
              and deterministic LangGraph agents with page-level source citations, human-in-the-loop
              approvals, and tenant-isolated privacy.
            </p>

            {demoError && (
              <div className="mt-6 max-w-md mx-auto rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-300">
                {demoError}
              </div>
            )}

            <div className="mt-9 flex flex-wrap items-center justify-center gap-4">
              <button
                onClick={handleDemoStart}
                disabled={demoLoading}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 px-6 py-3.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/25 transition cursor-pointer disabled:opacity-60"
              >
                <Sparkles className="h-4 w-4" />
                {demoLoading ? "Preparing Demo Workspace..." : "Launch Live Demo Workspace"}
              </button>

              <Link
                to="/register"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/70 hover:bg-slate-800 px-6 py-3.5 text-sm font-semibold text-slate-200 transition"
              >
                Create Private Account
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>

            <div className="mt-8 flex flex-wrap items-center justify-center gap-x-8 gap-y-3 text-xs text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                Preloaded Enterprise PDF Corpus
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                Page-Exact Source Excerpts
              </span>
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                Zero-Trust User Data Isolation
              </span>
            </div>
          </div>
        </section>

        {/* Core Capabilities Grid */}
        <section className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 pb-20">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
            <FeatureCard
              icon={<Search className="h-5 w-5 text-indigo-400" />}
              title="Hybrid Search + RRF + Reranking"
              description="Combines 768-dim dense embeddings with BM25Okapi keyword scoring via Reciprocal Rank Fusion and relevance reranking so exact codes and semantic queries both succeed."
            />
            <FeatureCard
              icon={<Bot className="h-5 w-5 text-violet-400" />}
              title="Stateful LangGraph Agent"
              description="Classifies intent dynamically between RAG retrieval, AST-sandboxed calculations, catalog inspection, query-rewriting retry cycles, and human approval gates."
            />
            <FeatureCard
              icon={<FileText className="h-5 w-5 text-sky-400" />}
              title="Auditable Page Citations"
              description="Every document answer surfaces exact filenames, page numbers, relevance scores, and chunk previews in a dedicated inspector—never fabricated citations."
            />
            <FeatureCard
              icon={<Layers className="h-5 w-5 text-emerald-400" />}
              title="Selectable RAG Engines"
              description="Switch between Custom Advanced RAG, LangChain LCEL RAG, Agentic mode, or General Chat on demand without locking into a single pipeline."
            />
            <FeatureCard
              icon={<Lock className="h-5 w-5 text-amber-400" />}
              title="Enterprise Security Controls"
              description="Authenticated API gateway with per-user document and conversation partitioning, PDF header verification, rate limiting, and prompt-injection defense."
            />
            <FeatureCard
              icon={<Cpu className="h-5 w-5 text-rose-400" />}
              title="Configurable Model Layer"
              description="Runs privately on local Ollama (Llama 3.2 3B + nomic-embed-text) or connects seamlessly to hosted OpenAI-compatible inference endpoints."
            />
          </div>

          {/* Mini Architecture Summary Strip */}
          <div className="mt-12 rounded-2xl border border-slate-800 bg-[#0e1422] p-6 sm:p-8 flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6">
            <div className="space-y-2 max-w-2xl">
              <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-indigo-400">
                <Database className="h-4 w-4" /> Three-Tier Production Architecture
              </div>
              <h2 className="text-xl font-semibold text-white">
                React SPA → Express TypeScript Gateway → FastAPI AI Microservice
              </h2>
              <p className="text-sm text-slate-400">
                Stateful conversation persistence in SQLite WAL, multi-tenant ChromaDB + BM25 vector/lexical
                retrieval, and durable LangGraph checkpointing across restarts.
              </p>
            </div>
            <button
              onClick={handleDemoStart}
              disabled={demoLoading}
              className="shrink-0 inline-flex items-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-500/10 hover:bg-indigo-500/20 px-5 py-3 text-sm font-medium text-indigo-300 transition cursor-pointer"
            >
              Inspect Live Workspace <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-6 text-center text-xs text-slate-500">
        Nexus AI — Enterprise Knowledge &amp; Agentic AI Assistant
      </footer>
    </div>
  );
}

function FeatureCard({
  icon,
  title,
  description,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#0e1422] p-6 hover:border-slate-700 transition">
      <div className="h-10 w-10 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center mb-4">
        {icon}
      </div>
      <h3 className="text-base font-semibold text-white mb-2">{title}</h3>
      <p className="text-sm text-slate-400 leading-relaxed">{description}</p>
    </div>
  );
}
