# Nexus AI — Local Multi-Service Runner (Windows PowerShell)
# Starts: Python AI Service (:8000), Node.js Gateway (:4000), React Vite UI (:5173)

$Root = $PSScriptRoot
Write-Host "Starting Nexus AI local stack..." -ForegroundColor Cyan

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\ai-service'; .\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\backend\nodejs'; npm run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev"

Write-Host "Services launching:" -ForegroundColor Green
Write-Host "  - Frontend UI: http://localhost:5173"
Write-Host "  - API Gateway: http://127.0.0.1:4000/api/health"
Write-Host "  - AI Service : http://127.0.0.1:8000/health"
