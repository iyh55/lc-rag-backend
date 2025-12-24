import os
from pathlib import Path
from typing import List, Optional, Any, Dict, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import httpx

from dotenv import load_dotenv


# ==============================
# ✅ Boot: load .env reliably
# ==============================
ENV_PATH = Path(__file__).with_name(".env")

# Force load .env from SAME folder as this file (works even if you run from a different cwd)
load_dotenv(dotenv_path=ENV_PATH, override=True, encoding="utf-8")

# Extra safety: manually parse .env if Windows/PowerShell env is weird
if ENV_PATH.exists():
    try:
        raw = ENV_PATH.read_text(encoding="utf-8", errors="ignore")
        for line in raw.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


def _clean_secret(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\ufeff", "")  # BOM
    s = "".join(
        ch
        for ch in s
        if ch
        not in "\u200B\u200C\u200D\u200E\u200F\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069"
    )
    return s.strip().strip('"').strip("'").strip()


# ==============================
# ✅ Env vars (AFTER loading .env)
# ==============================
HF_TOKEN = _clean_secret(os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN") or "")
MODEL_ID = os.getenv("HF_MODEL_ID", "humain-ai/ALLaM-7B-Instruct-preview")

# LLM_BASE might already include /v1
LLM_BASE_RAW = (os.getenv("LLM_BASE") or "").rstrip("/")


def normalize_llm_base(v: str) -> str:
    """
    Accept:
      - https://.../v1
      - https://... (adds /v1)
      - http://127.0.0.1:8000/v1
    """
    if not v:
        return ""
    v = v.rstrip("/")
    if v.endswith("/v1"):
        return v
    return v + "/v1"


LLM_BASE = normalize_llm_base(LLM_BASE_RAW)

app = FastAPI(title="HF OpenAI Proxy (Endpoint)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # لو تبين أمان أكثر حددي دومينك بدل *
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

AllowedRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = 0.2
    top_p: Optional[float] = 0.95
    stream: Optional[bool] = False


def _safe_role(role: str) -> AllowedRole:
    r = (role or "").strip().lower()
    if r in ("system", "user", "assistant"):
        return r  # type: ignore
    return "user"


def normalize_messages_for_strict_alternation(messages: List[ChatMessage]) -> List[Dict[str, str]]:
    """
    بعض السيرفرات تشترط تناوب user/assistant/user/assistant...
    ندمج الرسائل المتتالية بنفس الدور في رسالة واحدة.
    - ندعم system ونخليه في البداية فقط
    """
    if not messages:
        return [{"role": "user", "content": "مرحبًا"}]

    raw: List[Dict[str, str]] = []
    for m in messages:
        content = (m.content or "").strip()
        if not content:
            continue
        raw.append({"role": _safe_role(m.role), "content": content})

    if not raw:
        return [{"role": "user", "content": "مرحبًا"}]

    system_parts: List[str] = []
    rest: List[Dict[str, str]] = []
    for item in raw:
        if item["role"] == "system":
            system_parts.append(item["content"])
        else:
            rest.append(item)

    out: List[Dict[str, str]] = []
    if system_parts:
        out.append({"role": "system", "content": "\n\n".join(system_parts).strip()})

    for item in rest:
        if not out:
            out.append(item)
            continue
        last = out[-1]
        if last["role"] == item["role"]:
            last["content"] = (last["content"] + "\n\n" + item["content"]).strip()
        else:
            out.append(item)

    if len(out) == 1 and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "مرحبًا"})

    return out


@app.get("/health")
def health():
    return {
        "ok": True,
        "model_id": MODEL_ID,
        "llm_base": LLM_BASE or None,
        "env_path": str(ENV_PATH),
        "env_exists": ENV_PATH.exists(),
    }


@app.get("/_proxy_health")
def proxy_health():
    return {
        "ok": True,
        "has_token": bool(HF_TOKEN),
        "model_id": MODEL_ID,
        "llm_base_raw": LLM_BASE_RAW or None,
        "llm_base": LLM_BASE or None,
        "env_path": str(ENV_PATH),
        "env_exists": ENV_PATH.exists(),
    }


@app.get("/v1/models")
async def models():
    if not LLM_BASE:
        raise HTTPException(status_code=500, detail="LLM_BASE is not set")

    url = f"{LLM_BASE}/models"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.get(url, headers=headers)
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Endpoint request failed: {str(e)}")

    if r.status_code >= 400:
        raise HTTPException(status_code=r.status_code, detail=r.text)

    return r.json()


@app.post("/v1/chat/completions")
async def chat(req: ChatRequest):
    if not LLM_BASE:
        raise HTTPException(status_code=500, detail="LLM_BASE is not set. Example: https://.../v1")

    url = f"{LLM_BASE}/chat/completions"

    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"

    normalized_msgs = normalize_messages_for_strict_alternation(req.messages)

    payload: Dict[str, Any] = {
        "model": req.model or MODEL_ID,
        "messages": normalized_msgs,
        "max_tokens": int(req.max_tokens or 256),
        "temperature": float(req.temperature or 0.2),
        "stream": False,
    }
    if req.top_p is not None:
        payload["top_p"] = float(req.top_p)

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(url, headers=headers, json=payload)
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Endpoint request failed: {str(e)}")

    if r.status_code >= 400:
        try:
            detail = r.json()
        except Exception:
            detail = {"raw": r.text}
        raise HTTPException(status_code=r.status_code, detail=detail)

    return r.json()
