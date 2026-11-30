import React, { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileText,
  FolderOpen,
  MessageSquare,
  Sparkles,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { documentsApi } from "../lib/api";
import { DocumentItem } from "../types/api";

interface DocumentsViewProps {
  documents: DocumentItem[];
  onRefresh: () => Promise<void>;
  onAskAboutDocument: (doc: DocumentItem) => void;
}

export function DocumentsView({
  documents,
  onRefresh,
  onAskAboutDocument,
}: DocumentsViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [demoLoading, setDemoLoading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const validateAndUpload = async (file: File) => {
    setError(null);
    setNotice(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setError(`Unsupported file type '${file.name}'. Only PDF documents are permitted.`);
      return;
    }
    if (file.size === 0) {
      setError("The selected PDF file is empty.");
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      setError("File exceeds the 50 MB upload limit.");
      return;
    }

    setUploading(true);
    setProgress(15);
    try {
      const res = await documentsApi.upload(file, (pct) => {
        setProgress(Math.min(85, Math.max(20, pct)));
      });
      setProgress(100);
      setNotice(
        `Indexed '${res.document.document_name}' (${res.document.total_pages} pages, ${res.document.total_chunks} chunks).`
      );
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
      setProgress(0);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleLoadDemo = async () => {
    setError(null);
    setNotice(null);
    setDemoLoading(true);
    try {
      const res = await documentsApi.loadDemo();
      if (res.loaded.length > 0) {
        setNotice(`Loaded ${res.loaded.length} enterprise demo PDF(s): ${res.loaded.join(", ")}`);
      } else {
        setNotice("All enterprise sample documents are already indexed in your library.");
      }
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load enterprise sample documents");
    } finally {
      setDemoLoading(false);
    }
  };

  const handleDelete = async (doc: DocumentItem) => {
    setError(null);
    setNotice(null);
    setDeletingId(doc.document_id);
    try {
      await documentsApi.delete(doc.document_id);
      setNotice(`Deleted '${doc.document_name}' from vector store and keyword index.`);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document");
    } finally {
      setDeletingId(null);
    }
  };

  const formatBytes = (bytes: number) => {
    if (!bytes) return "Sample PDF";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  return (
    <div className="flex-1 overflow-y-auto p-4 sm:p-8 max-w-6xl mx-auto w-full space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-white">Source Library</h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload private PDF documents. Each file is isolated strictly to your user account and indexed across
            ChromaDB vectors + BM25 keywords.
          </p>
        </div>

        <button
          onClick={handleLoadDemo}
          disabled={demoLoading || uploading}
          className="shrink-0 inline-flex items-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-500/10 hover:bg-indigo-500/20 px-4 py-2.5 text-xs font-semibold text-indigo-300 transition cursor-pointer disabled:opacity-60"
        >
          <Sparkles className="h-4 w-4" />
          {demoLoading ? "Indexing Demo Corpus..." : "Load Enterprise Demo PDFs"}
        </button>
      </div>

      {/* Feedback alerts */}
      {error && (
        <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-sm text-rose-300">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="flex items-start gap-2.5 rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3.5 text-sm text-emerald-300">
          <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{notice}</span>
        </div>
      )}

      {/* Drag and drop uploader */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const dropped = e.dataTransfer.files?.[0];
          if (dropped) void validateAndUpload(dropped);
        }}
        onClick={() => !uploading && fileInputRef.current?.click()}
        className={`rounded-2xl border-2 border-dashed p-8 text-center transition cursor-pointer ${
          dragging
            ? "border-indigo-400 bg-indigo-500/10"
            : "border-slate-700/80 bg-[#0e1422] hover:border-slate-600"
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          className="hidden"
          onChange={(e) => {
            const chosen = e.target.files?.[0];
            if (chosen) void validateAndUpload(chosen);
          }}
        />
        <div className="mx-auto h-12 w-12 rounded-xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center mb-3">
          <UploadCloud className="h-6 w-6 text-indigo-400" />
        </div>
        <div className="text-sm font-medium text-white">
          {uploading ? "Extracting text, chunking, and generating embeddings..." : "Drop a PDF here or click to browse"}
        </div>
        <div className="text-xs text-slate-400 mt-1">
          Text-based PDFs up to 50 MB · Duplicate content automatically detected per user
        </div>

        {uploading && (
          <div className="mt-4 max-w-md mx-auto">
            <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-indigo-500 transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>
            <div className="mt-1.5 text-[11px] text-indigo-300">Processing PDF pipeline ({progress}%)...</div>
          </div>
        )}
      </div>

      {/* Document Inventory */}
      <div className="rounded-2xl border border-slate-800 bg-[#0e1422] overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="h-4 w-4 text-sky-400" />
            Indexed Knowledge Base ({documents.length})
          </div>
        </div>

        {documents.length === 0 ? (
          <div className="p-10 text-center space-y-2">
            <FolderOpen className="h-8 w-8 text-slate-600 mx-auto" />
            <p className="text-sm text-slate-300 font-medium">No documents uploaded yet</p>
            <p className="text-xs text-slate-500">
              Upload your own PDF above or click “Load Enterprise Demo PDFs” to try instant citations.
            </p>
          </div>
        ) : (
          <div className="divide-y divide-slate-800/80">
            {documents.map((doc) => (
              <div
                key={doc.document_id}
                className="p-4 sm:px-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 hover:bg-slate-900/40 transition"
              >
                <div className="flex items-start gap-3 min-w-0">
                  <div className="h-10 w-10 shrink-0 rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center">
                    <FileText className="h-5 w-5 text-sky-400" />
                  </div>
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-white truncate">{doc.document_name}</div>
                    <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
                      <span>{formatBytes(doc.size_bytes)}</span>
                      <span>·</span>
                      <span>{doc.total_pages} pages</span>
                      <span>·</span>
                      <span>{doc.total_chunks} chunks</span>
                      <span>·</span>
                      <span>{new Date(doc.created_at).toLocaleDateString()}</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2.5 self-end sm:self-center">
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                    {doc.status}
                  </span>

                  <button
                    onClick={() => onAskAboutDocument(doc)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 hover:bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition cursor-pointer"
                  >
                    <MessageSquare className="h-3.5 w-3.5 text-indigo-400" />
                    Ask PDF
                  </button>

                  <button
                    onClick={() => handleDelete(doc)}
                    disabled={deletingId === doc.document_id}
                    className="inline-flex items-center justify-center rounded-lg border border-rose-500/30 bg-rose-500/10 hover:bg-rose-500/20 p-1.5 text-rose-300 transition cursor-pointer disabled:opacity-50"
                    title="Delete document"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
