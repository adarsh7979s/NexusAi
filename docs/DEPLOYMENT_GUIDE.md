# Nexus AI — Deployment Guide (Local, Docker & Cloud)

## 1. Local Development Deployment (Windows / macOS / Linux)

### Step 1: Pull Local Models via Ollama
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### Step 2: Start Python AI Service (`:8000`)
```powershell
cd ai-service
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Optional: preload sample PDFs for the demo account
python load_demo_corpus.py --user-id user_demo_nexusai
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Step 3: Start Node.js API Gateway (`:4000`)
```powershell
cd backend/nodejs
npm install
Copy-Item .env.example .env
npm run build
npm start
```

### Step 4: Start React Frontend (`:5173`)
```powershell
cd frontend
npm install
npm run dev
```

Access the application at **http://localhost:5173**.

---

## 2. Containerized Multi-Service Deployment (Docker Compose)

Docker isolates `ai-service` and `gateway` on an internal bridge network (`nexus-internal`) so neither vector DB nor AI endpoints are exposed directly to the public internet—only the Nginx frontend on port `8080` accepts inbound browser traffic and proxies `/api/*` with SSE buffering disabled.

### Configuration
```bash
cp .env.example .env
# Edit .env and set strong random values for:
# - JWT_SECRET
# - NEXUS_INTERNAL_API_KEY
```

### Build & Run
```bash
docker compose up --build -d
docker compose ps
```

Verify health:
```bash
curl http://localhost:8080/api/health
```

> **Note on Inference Inside Docker:**
> When `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://host.docker.internal:11434`, ensure Ollama on the host listens on `0.0.0.0:11434` (set `OLLAMA_HOST=0.0.0.0` in host environment) so container traffic reaches Ollama.

---

## 3. Cloud / Live Production Hosting Options & Honest Trade-Offs

Local Llama 3.2 3B (`~2.0 GB` VRAM/RAM) cannot run on standard free CPU-only PaaS tiers (`512 MB RAM` on Render Free / Fly free). Below are the realistic deployment topologies:

| Option | Frontend Host | Backend + AI Service Host | Inference Backend | Est. Monthly Cost | Trade-offs |
|---|---|---|---|---|---|
| **A. Free Hybrid Cloud (Recommended for Portfolio)** | **Vercel** or **Cloudflare Pages** (Free) | **Render / Railway / Koyeb** (Docker container for Gateway + AI Service with mounted disk or `LLM_PROVIDER=demo` / `openai_compatible`) | **Groq Free Tier** (`llama-3.1-8b-instant` via `LLM_PROVIDER=openai_compatible`) or `demo` extractive mode | **\$0/mo** (within free limits) | Cold starts on free tier; Groq rate limits apply; zero GPU needed |
| **B. Self-Hosted GPU / VPS** | Nginx container (`frontend/Dockerfile`) | Docker Compose on single VPS (e.g., Hetzner / DigitalOcean / AWS EC2 with 8–16GB RAM or T4 GPU) | **Ollama (`llama3.2:3b` + `nomic-embed-text`)** running locally in Docker | **\$12–\$50/mo** | 100% private data sovereignty, zero external API calls, persistent disks |
| **C. Local Presentation Mode** | Vite / Nginx localhost | Node + FastAPI locally | Local GPU Ollama (`RTX 3050 Ti` verified) | **\$0** | Instant latency (~1–2s), full offline reliability during live university/interview demos |

---

## 4. Required Production Environment Variables Checklist

### `ai-service`
- `LLM_PROVIDER`: `ollama` | `openai_compatible` | `demo`
- `EMBED_PROVIDER`: `ollama` | `openai_compatible` | `demo`
- `OLLAMA_BASE_URL` / `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`
- `NEXUS_INTERNAL_API_KEY`: Shared secret matching Gateway (required in production)
- `NEXUS_CORS_ORIGINS`: Exact allowed origins (comma-separated)
- `NEXUS_CHROMA_DIR`, `NEXUS_UPLOAD_DIR`, `NEXUS_AGENT_SQLITE_DB`: Persistent disk paths

### `backend/nodejs`
- `NODE_ENV=production`
- `JWT_SECRET`: Random >= 32-char string (gateway refuses to start in production without it)
- `AI_SERVICE_URL`: Internal URL (`http://ai-service:8000` in Docker, or private service URL)
- `NEXUS_INTERNAL_API_KEY`: Matches AI service secret
- `CORS_ORIGIN`: Exact frontend domain (e.g., `https://nexus-ai.vercel.app`)
- `GATEWAY_DB_PATH`: Persistent volume path (`/app/data/nexus_gateway.db`)
- `ENABLE_DEMO_MODE`: `true` or `false`

### `frontend`
- `VITE_API_BASE_URL`: `/api` (behind Nginx/proxy) or `https://your-gateway-domain.com/api`
