import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import type { DatabaseSync as DatabaseSyncType } from "node:sqlite";

const nodeRequire = createRequire(__filename);
const { DatabaseSync } = nodeRequire("node:sqlite") as typeof import("node:sqlite");

export interface UserRow {
  id: string;
  name: string;
  email: string;
  password_hash: string;
  role: string;
  is_demo: number;
  created_at: string;
}

export interface ConversationRow {
  id: string;
  user_id: string;
  title: string;
  mode: string;
  created_at: string;
  updated_at: string;
}

export interface MessageRow {
  id: string;
  conversation_id: string;
  user_id: string;
  role: string;
  content: string;
  mode: string | null;
  pipeline: string | null;
  citations_json: string | null;
  tool_traces_json: string | null;
  steps_json: string | null;
  pending_action_json: string | null;
  status: string | null;
  retry_count: number;
  duration_ms: number | null;
  model: string | null;
  created_at: string;
}

export interface DocumentRow {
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

export class GatewayDatabase {
  public readonly db: DatabaseSyncType;

  constructor(dbPath: string) {
    if (dbPath !== ":memory:") {
      const dir = path.dirname(dbPath);
      fs.mkdirSync(dir, { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;

      CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'member',
        is_demo INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT NOT NULL,
        mode TEXT NOT NULL DEFAULT 'agent',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id, updated_at DESC);

      CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        mode TEXT,
        pipeline TEXT,
        citations_json TEXT,
        tool_traces_json TEXT,
        steps_json TEXT,
        pending_action_json TEXT,
        status TEXT,
        retry_count INTEGER NOT NULL DEFAULT 0,
        duration_ms REAL,
        model TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at ASC);

      CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        document_id TEXT NOT NULL,
        document_name TEXT NOT NULL,
        size_bytes INTEGER NOT NULL DEFAULT 0,
        total_pages INTEGER NOT NULL DEFAULT 0,
        total_chunks INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'indexed',
        created_at TEXT NOT NULL,
        UNIQUE(user_id, document_id),
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
      );

      CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id, created_at DESC);
    `);
  }

  // ---- Users ----
  createUser(user: UserRow): UserRow {
    this.db
      .prepare(
        `INSERT INTO users (id, name, email, password_hash, role, is_demo, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .run(user.id, user.name, user.email, user.password_hash, user.role, user.is_demo, user.created_at);
    return user;
  }

  findUserByEmail(email: string): UserRow | undefined {
    return this.db
      .prepare(`SELECT * FROM users WHERE email = ?`)
      .get(email.toLowerCase()) as UserRow | undefined;
  }

  findUserById(id: string): UserRow | undefined {
    return this.db
      .prepare(`SELECT * FROM users WHERE id = ?`)
      .get(id) as UserRow | undefined;
  }

  // ---- Conversations ----
  createConversation(conv: ConversationRow): ConversationRow {
    this.db
      .prepare(
        `INSERT INTO conversations (id, user_id, title, mode, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(conv.id, conv.user_id, conv.title, conv.mode, conv.created_at, conv.updated_at);
    return conv;
  }

  listConversations(userId: string): ConversationRow[] {
    return this.db
      .prepare(`SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC`)
      .all(userId) as unknown as ConversationRow[];
  }

  getConversation(id: string, userId: string): ConversationRow | undefined {
    return this.db
      .prepare(`SELECT * FROM conversations WHERE id = ? AND user_id = ?`)
      .get(id, userId) as ConversationRow | undefined;
  }

  updateConversation(id: string, userId: string, fields: { title?: string; mode?: string }): boolean {
    const existing = this.getConversation(id, userId);
    if (!existing) return false;
    const now = new Date().toISOString();
    this.db
      .prepare(`UPDATE conversations SET title = ?, mode = ?, updated_at = ? WHERE id = ? AND user_id = ?`)
      .run(fields.title ?? existing.title, fields.mode ?? existing.mode, now, id, userId);
    return true;
  }

  deleteConversation(id: string, userId: string): boolean {
    const res = this.db
      .prepare(`DELETE FROM conversations WHERE id = ? AND user_id = ?`)
      .run(id, userId);
    return Number(res.changes) > 0;
  }

  clearConversationMessages(conversationId: string, userId: string): boolean {
    const existing = this.getConversation(conversationId, userId);
    if (!existing) return false;
    this.db
      .prepare(`DELETE FROM messages WHERE conversation_id = ? AND user_id = ?`)
      .run(conversationId, userId);
    this.db
      .prepare(`UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?`)
      .run(new Date().toISOString(), conversationId, userId);
    return true;
  }

  // ---- Messages ----
  addMessage(msg: MessageRow): MessageRow {
    this.db
      .prepare(
        `INSERT INTO messages (
          id, conversation_id, user_id, role, content, mode, pipeline,
          citations_json, tool_traces_json, steps_json, pending_action_json,
          status, retry_count, duration_ms, model, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        msg.id,
        msg.conversation_id,
        msg.user_id,
        msg.role,
        msg.content,
        msg.mode,
        msg.pipeline,
        msg.citations_json,
        msg.tool_traces_json,
        msg.steps_json,
        msg.pending_action_json,
        msg.status,
        msg.retry_count,
        msg.duration_ms,
        msg.model,
        msg.created_at
      );
    this.db
      .prepare(`UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?`)
      .run(msg.created_at, msg.conversation_id, msg.user_id);
    return msg;
  }

  listMessages(conversationId: string, userId: string): MessageRow[] {
    return this.db
      .prepare(
        `SELECT * FROM messages WHERE conversation_id = ? AND user_id = ? ORDER BY created_at ASC`
      )
      .all(conversationId, userId) as unknown as MessageRow[];
  }

  // ---- Documents ----
  upsertDocument(doc: DocumentRow): DocumentRow {
    this.db
      .prepare(
        `INSERT INTO documents (id, user_id, document_id, document_name, size_bytes, total_pages, total_chunks, status, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(user_id, document_id) DO UPDATE SET
           document_name = excluded.document_name,
           size_bytes = excluded.size_bytes,
           total_pages = excluded.total_pages,
           total_chunks = excluded.total_chunks,
           status = excluded.status`
      )
      .run(
        doc.id,
        doc.user_id,
        doc.document_id,
        doc.document_name,
        doc.size_bytes,
        doc.total_pages,
        doc.total_chunks,
        doc.status,
        doc.created_at
      );
    return doc;
  }

  listDocuments(userId: string): DocumentRow[] {
    return this.db
      .prepare(`SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC`)
      .all(userId) as unknown as DocumentRow[];
  }

  getDocument(documentId: string, userId: string): DocumentRow | undefined {
    return this.db
      .prepare(`SELECT * FROM documents WHERE document_id = ? AND user_id = ?`)
      .get(documentId, userId) as DocumentRow | undefined;
  }

  deleteDocument(documentId: string, userId: string): boolean {
    const res = this.db
      .prepare(`DELETE FROM documents WHERE document_id = ? AND user_id = ?`)
      .run(documentId, userId);
    return Number(res.changes) > 0;
  }

  close(): void {
    this.db.close();
  }
}
