import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { Router } from "express";
import multer from "multer";
import { AIServiceClient } from "../aiClient";
import { AuthenticatedRequest, createRequireAuth } from "../auth";
import { config } from "../config";
import { GatewayDatabase } from "../db";

export async function loadDemoCorpusForUser(
  userId: string,
  db: GatewayDatabase,
  aiClient: AIServiceClient
): Promise<{ loaded: string[]; skipped: string[] }> {
  const corpusDir = config.demoCorpusDir;
  if (!fs.existsSync(corpusDir)) {
    return { loaded: [], skipped: [] };
  }

  const files = fs
    .readdirSync(corpusDir)
    .filter((f) => f.toLowerCase().endsWith(".pdf"))
    .sort();

  // Sync any documents already indexed in AI Service for this user (e.g. via CLI loader)
  try {
    const remote = await aiClient.listDocuments(userId);
    const localIds = new Set(db.listDocuments(userId).map((d) => d.document_id));
    for (const rd of remote.documents || []) {
      if (!localIds.has(rd.document_id)) {
        db.upsertDocument({
          id: `doc_${crypto.randomUUID()}`,
          user_id: userId,
          document_id: rd.document_id,
          document_name: rd.document_name,
          size_bytes: 0,
          total_pages: rd.total_pages,
          total_chunks: rd.chunk_count,
          status: "indexed",
          created_at: new Date().toISOString(),
        });
      }
    }
  } catch {
    // ignore remote sync failure and proceed with upload check
  }

  const existingNames = new Set(db.listDocuments(userId).map((d) => d.document_name));
  const loaded: string[] = [];
  const skipped: string[] = [];

  for (const filename of files) {
    if (existingNames.has(filename)) {
      skipped.push(filename);
      continue;
    }
    const fullPath = path.join(corpusDir, filename);
    const buffer = fs.readFileSync(fullPath);
    try {
      const uploaded = await aiClient.uploadDocument(buffer, filename, userId);
      db.upsertDocument({
        id: `doc_${crypto.randomUUID()}`,
        user_id: userId,
        document_id: uploaded.document_id,
        document_name: uploaded.filename,
        size_bytes: buffer.byteLength,
        total_pages: uploaded.total_pages,
        total_chunks: uploaded.total_chunks,
        status: "indexed",
        created_at: new Date().toISOString(),
      });
      loaded.push(filename);
    } catch (err) {
      const status = (err as { status?: number }).status;
      if (status === 409) {
        skipped.push(filename);
      } else {
        throw err;
      }
    }
  }

  return { loaded, skipped };
}

export function createDocumentRouter(db: GatewayDatabase, aiClient: AIServiceClient): Router {
  const router = Router();
  const requireAuth = createRequireAuth(db);

  const upload = multer({
    storage: multer.memoryStorage(),
    limits: { fileSize: config.maxUploadBytes },
  });

  router.use(requireAuth);

  router.get("/", async (req: AuthenticatedRequest, res) => {
    const userId = req.user!.id;
    let docs = db.listDocuments(userId);

    // Sync any indexed docs that exist in AI service for this user (e.g. seeded externally)
    try {
      const remote = await aiClient.listDocuments(userId);
      const localIds = new Set(docs.map((d) => d.document_id));
      for (const rd of remote.documents || []) {
        if (!localIds.has(rd.document_id)) {
          db.upsertDocument({
            id: `doc_${crypto.randomUUID()}`,
            user_id: userId,
            document_id: rd.document_id,
            document_name: rd.document_name,
            size_bytes: 0,
            total_pages: rd.total_pages,
            total_chunks: rd.chunk_count,
            status: "indexed",
            created_at: new Date().toISOString(),
          });
        }
      }
      docs = db.listDocuments(userId);
    } catch {
      // Fall back to local gateway DB records if AI service is busy
    }

    res.json({ documents: docs, total_count: docs.length });
  });

  router.post("/upload", upload.single("file"), async (req: AuthenticatedRequest, res) => {
    const file = req.file;
    if (!file) {
      res.status(400).json({ error: "A PDF file is required" });
      return;
    }

    const safeName = path.basename(file.originalname || "document.pdf");
    if (!safeName.toLowerCase().endsWith(".pdf")) {
      res.status(400).json({ error: "Unsupported file type. Only PDF files are allowed." });
      return;
    }
    if (file.buffer.byteLength === 0) {
      res.status(400).json({ error: "Uploaded file is empty" });
      return;
    }
    if (!file.buffer.subarray(0, 8).toString("latin1").trimStart().startsWith("%PDF")) {
      res.status(400).json({ error: "Invalid PDF file header" });
      return;
    }

    try {
      const result = await aiClient.uploadDocument(file.buffer, safeName, req.user!.id);
      const record = db.upsertDocument({
        id: `doc_${crypto.randomUUID()}`,
        user_id: req.user!.id,
        document_id: result.document_id,
        document_name: result.filename,
        size_bytes: file.buffer.byteLength,
        total_pages: result.total_pages,
        total_chunks: result.total_chunks,
        status: "indexed",
        created_at: new Date().toISOString(),
      });
      res.status(201).json({ document: record, message: result.message });
    } catch (err) {
      const status = (err as { status?: number }).status || 500;
      const msg = err instanceof Error ? err.message : "Failed to upload document";
      res.status(status >= 400 && status < 600 ? status : 500).json({ error: msg });
    }
  });

  router.post("/load-demo", async (req: AuthenticatedRequest, res) => {
    try {
      const result = await loadDemoCorpusForUser(req.user!.id, db, aiClient);
      res.json({
        ...result,
        documents: db.listDocuments(req.user!.id),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to load demo documents";
      res.status(502).json({ error: msg });
    }
  });

  router.delete("/:documentId", async (req: AuthenticatedRequest, res) => {
    const documentId = String(req.params.documentId);
    const existing = db.getDocument(documentId, req.user!.id);
    if (!existing) {
      res.status(404).json({ error: "Document not found in your workspace" });
      return;
    }

    try {
      await aiClient.deleteDocument(documentId, req.user!.id);
      db.deleteDocument(documentId, req.user!.id);
      res.json({ document_id: documentId, message: "Document deleted successfully" });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to delete document";
      res.status(502).json({ error: msg });
    }
  });

  return router;
}
