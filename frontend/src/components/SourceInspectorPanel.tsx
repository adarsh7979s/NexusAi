import { useState } from "react";
import {
  Activity,
  BookOpen,
  CheckCircle2,
  Clock,
  FileText,
  Layers,
  RefreshCw,
  ShieldAlert,
  Wrench,
  X,
} from "lucide-react";
import { ChatMessage } from "../types/api";

interface SourceInspectorPanelProps {
  message: ChatMessage | null;
  onClose?: () => void;
}

export function SourceInspectorPanel({ message, onClose }: SourceInspectorPanelProps) {
  const [activeTab, setActiveTab] = useState<"sources" | "trace">("sources");

  if (!message) {
    return (
      <aside className="h-full flex flex-col items-center justify-center p-6 text-center bg-[#0b101b] border-l border-slate-800/80">
        <BookOpen className="h-8 w-8 text-slate-600 mb-3" />
        <h3 className="text-sm font-medium text-slate-300">Source &amp; Trace Inspector</h3>
        <p className="mt-1.5 text-xs text-slate-500 max-w-[230px]">
          Select any AI response to inspect supporting document pages, excerpts, and LangGraph execution steps.
        </p>
      </aside>
    );
  }

  const citations = message.citations || [];
  const toolTraces = message.tool_traces || [];
  const steps = message.steps || [];
  const topRelevance = citations.length
    ? Math.max(...citations.map((c) => Math.round((c.relevance_score || 0) * 100)))
    : null;

  const durationSec =
    typeof message.duration_ms === "number"
      ? message.duration_ms >= 1000
        ? `${(message.duration_ms / 1000).toFixed(1)}s`
        : `${Math.round(message.duration_ms)}ms`
      : "—";

  return (
    <aside className="h-full flex flex-col bg-[#0b101b] border-l border-slate-800/80 overflow-hidden">
      {/* Header */}
      <div className="px-4 py-3.5 border-b border-slate-800/80 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-indigo-400" />
          <span className="text-sm font-semibold text-white">Response Inspector</span>
        </div>
        {onClose && (
          <button
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white transition cursor-pointer"
            title="Close inspector"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Metrics Summary Cards (Matching Dark SaaS Mockup) */}
      <div className="grid grid-cols-3 gap-2 p-3.5 border-b border-slate-800/80 bg-[#090d16]/60">
        <div className="rounded-xl border border-slate-800 bg-[#0f1624] p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Latency</span>
            <Clock className="h-3 w-3 text-indigo-400" />
          </div>
          <div className="mt-1 text-base font-semibold text-white">{durationSec}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f1624] p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Sources</span>
            <Layers className="h-3 w-3 text-sky-400" />
          </div>
          <div className="mt-1 text-base font-semibold text-white">{citations.length}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#0f1624] p-2.5">
          <div className="flex items-center justify-between text-[11px] text-slate-400">
            <span>Top Match</span>
            <CheckCircle2 className="h-3 w-3 text-emerald-400" />
          </div>
          <div className="mt-1 text-base font-semibold text-emerald-400">
            {topRelevance !== null ? `${Math.max(1, Math.min(99, topRelevance))}%` : "N/A"}
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div className="grid grid-cols-2 border-b border-slate-800/80 text-xs font-medium">
        <button
          onClick={() => setActiveTab("sources")}
          className={`py-2.5 text-center border-b-2 transition cursor-pointer ${
            activeTab === "sources"
              ? "border-indigo-500 text-indigo-300 bg-indigo-500/5"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          Sources ({citations.length})
        </button>
        <button
          onClick={() => setActiveTab("trace")}
          className={`py-2.5 text-center border-b-2 transition cursor-pointer ${
            activeTab === "trace"
              ? "border-indigo-500 text-indigo-300 bg-indigo-500/5"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          Execution Trace ({steps.length})
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
        {activeTab === "sources" ? (
          citations.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-[#0e1422] p-4 text-xs text-slate-400 space-y-2">
              <div className="font-medium text-slate-200">No Document Sources Cited</div>
              <p>
                This response was answered using general assistant reasoning or a tool call without citing
                uploaded PDF passages.
              </p>
            </div>
          ) : (
            citations.map((cit, idx) => {
              const pct = Math.max(0, Math.min(100, Math.round((cit.relevance_score || 0) * 100)));
              return (
                <div
                  key={`${cit.document_name}-${idx}`}
                  className="rounded-xl border border-slate-800 bg-[#0e1422] p-3.5 space-y-2.5 hover:border-slate-700 transition"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="h-5 w-5 shrink-0 rounded-full bg-indigo-500/20 text-indigo-300 text-[11px] font-semibold flex items-center justify-center">
                        {idx + 1}
                      </span>
                      <FileText className="h-4 w-4 shrink-0 text-sky-400" />
                      <span className="text-xs font-semibold text-white truncate" title={cit.document_name}>
                        {cit.document_name}
                      </span>
                    </div>
                    <span className="shrink-0 rounded-md bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-300">
                      Page {cit.page_numbers.join(", ") || "?"}
                    </span>
                  </div>

                  <p className="text-xs text-slate-300 leading-relaxed bg-[#090d16] rounded-lg p-2.5 border border-slate-800/70">
                    “{cit.chunk_preview}”
                  </p>

                  <div className="flex items-center gap-2">
                    <div className="h-1.5 flex-1 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-indigo-500 to-emerald-400 rounded-full"
                        style={{ width: `${Math.max(8, pct)}%` }}
                      />
                    </div>
                    <span className="text-[11px] font-medium text-slate-400">{pct}% score</span>
                  </div>
                </div>
              );
            })
          )
        ) : (
          <div className="space-y-3">
            {/* Operational Metadata */}
            <div className="rounded-xl border border-slate-800 bg-[#0e1422] p-3.5 space-y-2 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Pipeline</span>
                <span className="font-mono text-indigo-300">{message.pipeline || message.mode || "agent"}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Status</span>
                <span className="rounded-full bg-emerald-500/15 text-emerald-300 px-2 py-0.5 text-[11px] font-medium">
                  {message.status || "completed"}
                </span>
              </div>
              {message.retrieval_mode && (
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Retrieval Strategy</span>
                  <span className="font-mono text-slate-200">{message.retrieval_mode}</span>
                </div>
              )}
              <div className="flex items-center justify-between">
                <span className="text-slate-400">Retry Attempts</span>
                <span className="inline-flex items-center gap-1 text-slate-200">
                  <RefreshCw className="h-3 w-3 text-slate-400" />
                  {message.retry_count ?? 0}
                </span>
              </div>
              {message.was_rewritten && message.rewritten_query && (
                <div className="pt-2 border-t border-slate-800">
                  <span className="text-[11px] text-slate-400 block mb-1">Rewritten Standalone Query</span>
                  <div className="rounded bg-[#090d16] p-2 text-slate-200 font-mono text-[11px]">
                    {message.rewritten_query}
                  </div>
                </div>
              )}
            </div>

            {/* Steps Timeline */}
            {steps.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-[#0e1422] p-3.5 space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
                  <Activity className="h-3.5 w-3.5 text-indigo-400" />
                  Graph &amp; Pipeline Steps
                </div>
                <ol className="space-y-1.5">
                  {steps.map((step, i) => (
                    <li key={i} className="flex items-start gap-2 text-xs text-slate-300">
                      <span className="mt-0.5 h-4 w-4 shrink-0 rounded bg-slate-800 text-[10px] text-slate-400 flex items-center justify-center font-mono">
                        {i + 1}
                      </span>
                      <span className="font-mono text-[11px] break-all">{step}</span>
                    </li>
                  ))}
                </ol>
              </div>
            )}

            {/* Tool Traces */}
            {toolTraces.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-[#0e1422] p-3.5 space-y-2.5">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
                  <Wrench className="h-3.5 w-3.5 text-violet-400" />
                  Tools Executed
                </div>
                {toolTraces.map((tool, i) => (
                  <div
                    key={i}
                    className="rounded-lg border border-slate-800/90 bg-[#090d16] p-2.5 text-[11px] space-y-1"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-violet-300">{tool.tool_name}</span>
                      <span className={tool.success ? "text-emerald-400" : "text-rose-400"}>
                        {tool.success ? "success" : "blocked/failed"}
                      </span>
                    </div>
                    <div className="text-slate-400 font-mono break-all">
                      args: {JSON.stringify(tool.args)}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="flex items-center gap-1.5 text-[11px] text-slate-500 px-1">
              <ShieldAlert className="h-3.5 w-3.5 shrink-0" />
              <span>Operational trace only. Private chain-of-thought and secrets are never exposed.</span>
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
