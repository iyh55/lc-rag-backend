# Local Content Assistant (RAG) — Setup & Usage

A lightweight **RAG** backend (FastAPI) + **Arabic RTL** web UI that answers **Local Content (LCGPA)** questions from your documents.  
Optionally integrates with a **Hugging Face Inference Endpoint** for generative answers.

---

## ✨ Features

- Arabic-first UI (RTL) with typewriter + Markdown render
- Simple FastAPI backend with RAG (vector search over your docs)
- Pluggable LLM via Hugging Face Inference Endpoint (OpenAI-compatible `/v1`)
- Friendly “out-of-scope” behavior customized for LCGPA topics
- One-file frontend (`web/index.html`)—no build step

---

## 🗂 Project Structure


> Files like `app.js` or `rag.json` are **not required** unless you explicitly use them.

---

## ✅ Requirements

- **Windows 10/11** (PowerShell) or **macOS/Linux** (Terminal)
- **Python 3.10+**
- (Optional) **Hugging Face** account + **Fine-grained Access Token** if using an Inference Endpoint

---

## 🧪 Create the Environment

### Windows (PowerShell)

```powershell
cd "C:\Path\To\LC-RAG"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install fastapi uvicorn pydantic python-docx numpy scipy
# If you have a requirements.txt:
# pip install -r requirements.txt


cd /path/to/LC-RAG
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn pydantic python-docx numpy scipy
# or: pip install -r requirements.txt



🔐 Environment Variables (Optional but Recommended)

If you call a Hugging Face Inference Endpoint (e.g. /v1/chat/completions), set HF_TOKEN.
# Remove any old variable (sometimes hidden Unicode chars cause issues)
Remove-Item Env:HF_TOKEN -ErrorAction SilentlyContinue

# Paste your real token (must start with hf_)
$env:HF_TOKEN = 'hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'

# Extra safety: strip hidden Unicode direction chars
$env:HF_TOKEN = ($env:HF_TOKEN -replace '[\u200B-\u200F\u202A-\u202E\u2066-\u2069]','').Trim()

# Verify (should return your HF user info, not an error)
curl.exe -sS -H "Authorization: Bearer $env:HF_TOKEN" https://huggingface.co/api/whoami


▶️ Run the Backend
# Windows
cd "C:\Path\To\LC-RAG"
.\.venv\Scripts\Activate.ps1
python .\rag_service_strict_lcgpa.py

Wait for:
Uvicorn running on http://127.0.0.1:8000

Health check:
curl.exe -sS http://127.0.0.1:8000/api/health
# Example:
# {"ok":true,"docs":58,"index_dim":384,"llm_base":"https://.../v1","model_id":"...","uses_auth":true,"has_token":true}

🖥 Open the Frontend
Start-Process "C:\Path\To\LC-RAG\web\index.html"

