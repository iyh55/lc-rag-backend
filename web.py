# web.py — serve ./web and proxy to local OpenAI-compatible server (supports GET/POST)
import os, json, asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import httpx

LLM_BASE  = os.environ.get("LOCAL_LLM_BASE", "http://127.0.0.1:8001/v1")
MODEL_ID  = os.environ.get("LLAMA_MODEL_ID", "humain-ai/ALLaM-7B-Instruct-preview")

app = FastAPI(title="LC RAG Web (Local)")

# Serve the SPA under /web, and redirect root -> /web/index.html
app.mount("/web", StaticFiles(directory="web", html=True), name="web")

@app.get("/")
async def _root():
    return RedirectResponse(url="/web/index.html", status_code=307)

def _json(o, status=200):
    return JSONResponse(o, status_code=status)

# ===== Health =====
@app.get("/kb_health")
async def kb_health():
    return _json({"ok": True, "note": "frontend alive"})

@app.get("/_proxy_health")
async def _proxy_health():
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{LLM_BASE}/models")
            ok = r.status_code == 200
            return _json({"ok": ok, "to": f"{LLM_BASE}/models", "data": r.json()}, r.status_code)
    except Exception as e:
        return _json({"ok": False, "error": str(e), "to": f"{LLM_BASE}/models"}, 502)

# ===== Helpers =====
def _build_payload(body: dict) -> dict:
    """حوّل جسم الطلب إلى شكل OpenAI /chat/completions"""
    messages = body.get("messages") or [{"role": "user", "content": ""}]
    max_tokens = int(body.get("max_tokens", 256))
    temperature = float(body.get("temperature", 0.7))
    top_p = float(body.get("top_p", 0.95))
    return {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }

def _extract_text(openai_resp: dict) -> str:
    try:
        return openai_resp["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(openai_resp, ensure_ascii=False)

@app.api_route("/_proxy_chat", methods=["GET", "POST"])
async def _proxy_chat(req: Request):
    try:
        if req.method == "GET":
            q = (req.query_params.get("q") or "").strip()
            body = {"messages": [{"role": "user", "content": q}],
                    "k": 5, "temperature": 0.2, "max_tokens": 256}
        else:
            body = await req.json()
    except Exception:
        body = {"messages": [{"role": "user", "content": ""}], "k": 5}

    payload = _build_payload(body)
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{LLM_BASE}/chat/completions", json=payload)
            data = r.json()
            text = _extract_text(data)
            return _json({"ok": True, "content": text, "raw": data}, r.status_code)
    except Exception as e:
        return _json({"ok": False, "error": str(e), "to": f"{LLM_BASE}/chat/completions"}, 502)

# ===== Chat proxy (SSE-ish single chunk) =====
@app.api_route("/_proxy_chat_stream", methods=["GET", "POST"])
async def _proxy_chat_stream(req: Request):
    try:
        if req.method == "GET":
            q = (req.query_params.get("q") or "").strip()
            body = {"messages": [{"role": "user", "content": q}],
                    "k": 5, "temperature": 0.2, "max_tokens": 256}
        else:
            body = await req.json()
    except Exception:
        body = {"messages": [{"role": "user", "content": ""}], "k": 5}

    payload = _build_payload(body)

    async def gen():
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                r = await client.post(f"{LLM_BASE}/chat/completions", json=payload)
                data = r.json()
                text = _extract_text(data)
                # SSE heartbeat + single data chunk + end
                yield ":\n\n"
                await asyncio.sleep(0.05)
                yield f"data: {text}\n\n"
                yield "event: end\ndata: done\n\n"
        except Exception as e:
            yield f"event: end\ndata: error: {e}\n\n"

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store"}
    )
