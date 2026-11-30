import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import request from "supertest";
import { AIServiceClient } from "../src/aiClient";
import { createGatewayApp } from "../src/app";
import { GatewayDatabase } from "../src/db";

function createMockAIClient(): AIServiceClient {
  const client = new AIServiceClient("http://mock-ai:8000", "test-key");
  vi.spyOn(client, "health").mockResolvedValue({
    status: "healthy",
    ollama_connected: true,
    model_available: true,
    model: "llama3.2:3b",
    llm_provider: "ollama",
  });
  vi.spyOn(client, "uploadDocument").mockImplementation(async (_buf, filename, userId) => ({
    document_id: `${filename.replace(".pdf", "")}_${userId.slice(0, 6)}`,
    filename,
    total_pages: 2,
    total_chunks: 4,
    message: "Uploaded",
  }));
  vi.spyOn(client, "listDocuments").mockResolvedValue({ documents: [] });
  vi.spyOn(client, "deleteDocument").mockResolvedValue(undefined);
  vi.spyOn(client, "ragQuery").mockImplementation(async (payload) => ({
    answer: `Grounded answer for user ${payload.user_id}`,
    model: "llama3.2:3b",
    citations: [
      {
        document_name: "security_policy.pdf",
        page_numbers: [1],
        chunk_preview: "AES-256-GCM encryption is mandatory.",
        relevance_score: 0.94,
      },
    ],
    context_chunks_used: 1,
    retrieval_mode: payload.retrieval_mode || "hybrid",
    rerank_applied: Boolean(payload.enable_reranking),
    was_rewritten: false,
    pipeline: payload.pipeline || "custom",
    status: "completed",
  }));
  vi.spyOn(client, "agentChat").mockImplementation(async (payload) => ({
    answer: `Agent answer for thread ${payload.conversation_id}`,
    model: "llama3.2:3b",
    citations: [],
    tool_traces: [{ tool_name: "calculate", args: { expression: "10 * 5" }, result: { result: 50 }, success: true }],
    steps: ["analyze_query", "execute_tools", "generate_direct_answer", "validate_response"],
    pending_action: null,
    status: "completed",
    retry_count: 0,
    duration_ms: 12.5,
    pipeline: "langgraph",
  }));
  return client;
}

describe("Nexus AI Gateway Security, Auth, Isolation & Persistence", () => {
  let db: GatewayDatabase;
  let aiClient: AIServiceClient;

  beforeEach(() => {
    db = new GatewayDatabase(":memory:");
    aiClient = createMockAIClient();
  });

  afterEach(() => {
    db.close();
  });

  it("registers, logs in, rejects invalid passwords, and enforces auth on protected routes", async () => {
    const { app } = createGatewayApp({ db, aiClient });

    // Protected route rejects unauthenticated access
    const unauth = await request(app).get("/api/conversations");
    expect(unauth.status).toBe(401);

    // Register user
    const reg = await request(app).post("/api/auth/register").send({
      name: "Alice Engineer",
      email: "alice@example.com",
      password: "StrongPassword123!",
    });
    expect(reg.status).toBe(201);
    expect(reg.body.token).toBeTruthy();
    expect(reg.body.user.email).toBe("alice@example.com");

    // Duplicate registration blocked
    const dup = await request(app).post("/api/auth/register").send({
      name: "Alice Two",
      email: "alice@example.com",
      password: "StrongPassword123!",
    });
    expect(dup.status).toBe(409);

    // Wrong password rejected
    const badLogin = await request(app).post("/api/auth/login").send({
      email: "alice@example.com",
      password: "WrongPassword!",
    });
    expect(badLogin.status).toBe(401);

    // Valid login succeeds
    const goodLogin = await request(app).post("/api/auth/login").send({
      email: "alice@example.com",
      password: "StrongPassword123!",
    });
    expect(goodLogin.status).toBe(200);
    expect(goodLogin.body.token).toBeTruthy();
  });

  it("enforces strict user-level conversation and document isolation", async () => {
    const { app } = createGatewayApp({ db, aiClient });

    const aliceRes = await request(app).post("/api/auth/register").send({
      name: "Alice",
      email: "alice_iso@example.com",
      password: "Password123!",
    });
    const bobRes = await request(app).post("/api/auth/register").send({
      name: "Bob",
      email: "bob_iso@example.com",
      password: "Password123!",
    });

    const aliceToken = aliceRes.body.token;
    const bobToken = bobRes.body.token;

    // Alice uploads a valid PDF
    const pdfBytes = Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF");
    const uploadRes = await request(app)
      .post("/api/documents/upload")
      .set("Authorization", `Bearer ${aliceToken}`)
      .attach("file", pdfBytes, "alice_confidential.pdf");
    expect(uploadRes.status).toBe(201);
    const aliceDocId = uploadRes.body.document.document_id;

    // Bob lists documents -> sees 0 documents
    const bobDocs = await request(app)
      .get("/api/documents")
      .set("Authorization", `Bearer ${bobToken}`);
    expect(bobDocs.status).toBe(200);
    expect(bobDocs.body.documents).toHaveLength(0);

    // Bob tries to delete Alice's document -> rejected 404
    const bobDel = await request(app)
      .delete(`/api/documents/${aliceDocId}`)
      .set("Authorization", `Bearer ${bobToken}`);
    expect(bobDel.status).toBe(404);

    // Bob tries to query scoped to Alice's document -> rejected 404
    const bobQueryDoc = await request(app)
      .post("/api/chat/ask")
      .set("Authorization", `Bearer ${bobToken}`)
      .send({
        query: "Tell me Alice's secrets",
        mode: "custom_rag",
        document_id: aliceDocId,
      });
    expect(bobQueryDoc.status).toBe(404);

    // Alice creates and queries a conversation
    const aliceChat = await request(app)
      .post("/api/chat/ask")
      .set("Authorization", `Bearer ${aliceToken}`)
      .send({
        query: "What encryption standard is required?",
        mode: "custom_rag",
        document_id: aliceDocId,
      });
    expect(aliceChat.status).toBe(200);
    expect(aliceChat.body.assistant_message.citations).toHaveLength(1);
    const convId = aliceChat.body.conversation.id;

    // Bob tries to read or delete Alice's conversation -> 404
    const bobReadConv = await request(app)
      .get(`/api/conversations/${convId}`)
      .set("Authorization", `Bearer ${bobToken}`);
    expect(bobReadConv.status).toBe(404);

    const bobDelConv = await request(app)
      .delete(`/api/conversations/${convId}`)
      .set("Authorization", `Bearer ${bobToken}`);
    expect(bobDelConv.status).toBe(404);
  });

  it("rejects non-PDF uploads and spoofed PDF headers", async () => {
    const { app } = createGatewayApp({ db, aiClient });
    const reg = await request(app).post("/api/auth/register").send({
      name: "Validator",
      email: "val@example.com",
      password: "Password123!",
    });
    const token = reg.body.token;

    const spoofed = await request(app)
      .post("/api/documents/upload")
      .set("Authorization", `Bearer ${token}`)
      .attach("file", Buffer.from("<html>malicious</html>"), "fake.pdf");
    expect(spoofed.status).toBe(400);
    expect(spoofed.body.error).toContain("PDF");

    const txtFile = await request(app)
      .post("/api/documents/upload")
      .set("Authorization", `Bearer ${token}`)
      .attach("file", Buffer.from("plain text"), "notes.txt");
    expect(txtFile.status).toBe(400);
  });

  it("supports agent execution with scoped thread_id and demo account login", async () => {
    const { app } = createGatewayApp({ db, aiClient });

    const demoLogin = await request(app).post("/api/auth/demo");
    expect(demoLogin.status).toBe(200);
    expect(demoLogin.body.user.isDemo).toBe(true);
    const token = demoLogin.body.token;

    const agentRes = await request(app)
      .post("/api/chat/ask")
      .set("Authorization", `Bearer ${token}`)
      .send({ query: "Calculate 10 * 5", mode: "agent" });
    expect(agentRes.status).toBe(200);
    expect(agentRes.body.assistant_message.tool_traces).toHaveLength(1);
    expect(agentRes.body.assistant_message.steps.length).toBeGreaterThan(0);
  });
});
