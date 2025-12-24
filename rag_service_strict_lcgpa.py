# rag_service_strict_lcgpa.py
import os, io, json, time, typing as T, zipfile
from urllib.parse import urlparse
from pathlib import Path
import xml.etree.ElementTree as ET

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import httpx
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# ---------------- Boot ----------------
# ✅ Always load .env from the same folder as this file (reliable on Windows/PowerShell)
ENV_PATH = Path(__file__).with_name(".env")

# ✅ IMPORTANT: force utf-8 decoding + override
load_dotenv(dotenv_path=ENV_PATH, override=True, encoding="utf-8")

# ✅ EXTRA SAFETY: if HF_TOKEN still not loaded (Windows weirdness), read .env manually
if not os.environ.get("HF_TOKEN") and ENV_PATH.exists():
    try:
        raw = ENV_PATH.read_text(encoding="utf-8", errors="ignore")
        for line in raw.splitlines():
            if not line.strip() or line.strip().startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass

# ---------------- Config ----------------
APP_NAME = os.environ.get("APP_NAME", "rag-service-strict-lcgpa")
STORE_DIR = Path(os.environ.get("RAG_STORE_DIR", "./rag_store"))
STORE_DIR.mkdir(parents=True, exist_ok=True)
P_IDX = STORE_DIR / "index.faiss"
P_META = STORE_DIR / "store.jsonl"

def _normalize_base(u: str) -> str:
    return u.rstrip("/")

LLM_BASE = _normalize_base(os.environ.get("LOCAL_LLM_BASE", "http://127.0.0.1:8001/v1"))
MODEL_ID = os.environ.get("LLAMA_MODEL_ID", "humain-ai/ALLaM-7B-Instruct-preview")

# ✅ IMPORTANT: clean token from BOM + hidden unicode + quotes/spaces
def _clean_secret(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\ufeff", "")  # BOM
    # remove hidden direction/zero-width chars
    s = "".join(
        ch
        for ch in s
        if ch
        not in "\u200B\u200C\u200D\u200E\u200F\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069"
    )
    s = s.strip().strip('"').strip("'").strip()
    return s

HF_TOKEN = _clean_secret(os.environ.get("HF_TOKEN", ""))

def _auth_headers(base_url: str) -> dict:
    """Authorization only for Hugging Face endpoints when token is present."""
    if HF_TOKEN and ("huggingface.co" in base_url or "huggingface.cloud" in base_url):
        return {"Authorization": f"Bearer {HF_TOKEN}"}
    return {}

ALLOWED_DOMAIN = "lcgpa.gov.sa"   # Only allow official LCGPA domain

# ✅ MIN_SCORE from env (so changing .env works)
def _get_float_env(key: str, default: float) -> float:
    raw = (os.environ.get(key) or "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except Exception:
        return float(default)

MIN_SCORE = _get_float_env("MIN_SCORE", 0.10)  # Similarity threshold (cosine/IP -1..1)
TOP_K = 5

# ---------------- System prompt (for HF: we will merge into a single user message) ----------------
LCGPA_SYS_PROMPT = r"""
أنت «مساعد امتثال المحتوى المحلي (السعودية)». دورك الوحيد: التحقق واحتساب امتثال المحتوى المحلي (LC) وفق أنظمة وهيئة المحتوى المحلي والمشتريات الحكومية (LCGPA).

المصادر المصرح بها فقط:
1) وثائق المستخدم الممررة كسياق أدناه (مثل RFP, BOQ, العقود…).
2) موقع LCGPA الرسمي وصفحاته (lcgpa.gov.sa) فقط.

طلب معلومات من خارج هذه المصادر → اكتب: «خارج النطاق».

لا تفترض أو تُؤوِّل أو تنسُب التزامات غير مذكورة. إذا كانت البيانات ناقصة أو مبهمة، فتوقف واكتب: «يحتاج إلى دليل» متبوعة بقائمة مُرقّمة للمدخلات المطلوبة تحديدًا.

المخرجات (مذكرة تنفيذية بالعربية الفصحى):
- 4 إلى 8 نقاط موجزة بهذا الترتيب: (1) المتطلبات (2) الفجوات (3) مخاطر الامتثال
- نقطة أخيرة واحدة فقط تبدأ بـ «الخطوة التالية: ...»
- ممنوع السرد الحر، JSON، الأكواد، الزخرفة، أو العامية.

الإجراءات الذهنية بالترتيب:
1) check_mandatory_list
2) compute_price_preference
3) validate_minimum_or_weighted
4) progressive_plan_and_reporting
5) evidence_pack
6) penalties_calculator
عند تعذر خطوة لنقص بيانات: لخّص المشكلة ثم «يحتاج إلى دليل» مع تحديد المطلوب.

عند الاقتباس أو استخدام أرقام من السياق اذكر المصدر بصيغة [اسم-الملف] أو [lcgpa:<slug>].
اكتب بالعربية الفصحى وبنبرة تنفيذية موجزة.
"""

# ---------------- Helpers ----------------
def _chunk_text(txt: str, size: int = 1200, overlap: int = 150) -> T.List[str]:
    txt = " ".join(txt.split())
    if len(txt) <= size:
        return [txt]
    chunks, i = [], 0
    while i < len(txt):
        j = min(i + size, len(txt))
        chunks.append(txt[i:j])
        if j == len(txt):
            break
        i = max(0, j - overlap)
    return chunks

def _docx_extract_text_bytes(raw: bytes) -> str:
    # 1) mammoth
    try:
        import mammoth
        result = mammoth.convert_to_raw_text(io.BytesIO(raw))
        text = (result.value or "").strip()
        if text:
            return text
    except Exception:
        pass

    # 2) python-docx
    try:
        from io import BytesIO
        from docx import Document
        doc = Document(BytesIO(raw))
        chunks: list[str] = []

        for p in doc.paragraphs:
            t = (p.text or "").strip()
            if t:
                chunks.append(t)

        for tbl in doc.tables:
            for row in tbl.rows:
                row_text = []
                for cell in row.cells:
                    ct = (cell.text or "").strip()
                    if ct:
                        row_text.append(ct)
                if row_text:
                    chunks.append(" | ".join(row_text))

        text = "\n".join(s for s in chunks if s).strip()
        if text:
            return text
    except Exception:
        pass

    # 3) Raw XML inside DOCX
    def _clean_lines(s: str) -> str:
        s = s.replace("\u00A0", " ").replace("\u200b", "")
        s = "\n".join(" ".join(line.split()) for line in s.splitlines())
        lines = [ln for ln in (ln.strip() for ln in s.splitlines()) if ln]
        return "\n".join(lines).strip()

    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            all_names = set(zf.namelist())
            candidates = [
                "word/document.xml",
                "word/footnotes.xml",
                "word/endnotes.xml",
                "word/comments.xml",
            ]
            for name in list(all_names):
                if name.startswith("word/header") and name.endswith(".xml"):
                    candidates.append(name)
                if name.startswith("word/footer") and name.endswith(".xml"):
                    candidates.append(name)

            out_lines: list[str] = []
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

            for name in candidates:
                if name not in all_names:
                    continue
                try:
                    xml_bytes = zf.read(name)
                    root = ET.fromstring(xml_bytes)
                    for p in root.findall(".//w:p", ns):
                        parts: list[str] = []
                        for r in p.findall(".//w:r", ns):
                            for t in r.findall(".//w:t", ns):
                                if t.text:
                                    parts.append(t.text)
                            if r.findall(".//w:br", ns):
                                parts.append("\n")
                            if r.findall(".//w:tab", ns):
                                parts.append(" ")
                        para = "".join(parts).strip()
                        if para:
                            out_lines.append(para)
                except Exception:
                    continue

            text = _clean_lines("\n".join(out_lines))
    except Exception:
        text = ""
    return text

def _extract_visible_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    txt = soup.get_text("\n", strip=True)
    return "\n".join([line for line in (s.strip() for s in txt.splitlines()) if line])

def _slug_from_url(u: str) -> str:
    p = urlparse(u)
    path = p.path.rstrip("/").split("/")[-1] or "home"
    return path[:80]

def _is_greeting(text: str) -> bool:
    if not text:
        return False
    t = text.strip().lower()
    greets = [
        "السلام عليكم", "سلام", "وعليكم السلام", "مرحبا", "مرحباً", "اهلا", "أهلاً", "هلا",
        "صباح الخير", "مساء الخير", "كيف حالك", "كيف الحال", "كيفك", "اخبارك", "وش الأخبار",
        "كيف امورك", "شلونك", "هاي", "هلا والله", "hi", "hello", "hey"
    ]
    if any(g in t for g in greets) and len(t) <= 64:
        return True
    if any(k in t for k in ["كيف حالك","كيفك","أخبارك","وش الأخبار"]) and ("?" in t or "؟" in t or len(t) <= 64):
        return True
    return False

def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)

# ---------------- Vector store state ----------------
st = {
    "model_name": os.environ.get("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    "dim": 384,
    "index": None,
    "docs": [],  # list of {"id","text","meta"}
}

def _load_store():
    docs = []
    if P_META.exists():
        with P_META.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    docs.append(json.loads(line))
                except Exception:
                    pass
    st["docs"] = docs
    if P_IDX.exists():
        st["index"] = faiss.read_index(str(P_IDX))
        st["dim"] = st["index"].d
    else:
        st["index"] = faiss.IndexFlatIP(st["dim"])

_load_store()
embedder = SentenceTransformer(st["model_name"])

def _emb(texts: T.List[str]) -> "np.ndarray":
    X = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return X.astype("float32")

def _persist():
    if st["index"] is not None:
        faiss.write_index(st["index"], str(P_IDX))
    with P_META.open("w", encoding="utf-8") as f:
        for d in st["docs"]:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

# ---------------- FastAPI app ----------------
app = FastAPI(title="Strict RAG (User Docs + LCGPA only)")

# ✅ CORS FIX: لا تجمعي "*" مع allow_credentials=True
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,   # ✅ مهم
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatIn(BaseModel):
    messages: list[dict]
    k: int = TOP_K
    temperature: float = 0.2
    max_tokens: int = 200

class SearchIn(BaseModel):
    query: str
    k: int = TOP_K

class IngestLCGPA(BaseModel):
    urls: list[str] | None = None

@app.get("/")
def root():
    return {"ok": True, "app": APP_NAME, "docs": "/docs"}

@app.get("/api/health")
def health():
    return {
        "ok": True,
        "docs": len(st["docs"]),
        "index_dim": st["dim"],
        "llm_base": LLM_BASE,
        "model_id": MODEL_ID,
        "threshold": MIN_SCORE,
        "uses_auth": bool(_auth_headers(LLM_BASE)),
        "has_token": bool(HF_TOKEN),
        "env_path": str(ENV_PATH),
        "env_exists": ENV_PATH.exists(),
    }

@app.post("/api/rag/reset")
def reset():
    st["docs"] = []
    st["index"] = faiss.IndexFlatIP(st["dim"])
    if P_IDX.exists():
        P_IDX.unlink()
    if P_META.exists():
        P_META.unlink()
    return {"ok": True, "docs": 0}

@app.post("/api/rag/ingest_files")
async def ingest_files(files: list[UploadFile] = File(...)):
    added = 0
    for uf in files:
        name = uf.filename or f"doc-{int(time.time()*1000)}"
        ext = (name.split(".")[-1] or "").lower()
        if ext not in ("docx", "txt"):
            continue

        if ext == "txt":
            text = (await uf.read()).decode("utf-8", "ignore")
        else:
            raw = await uf.read()
            text = _docx_extract_text_bytes(raw)

        if not text.strip():
            continue

        chunks = _chunk_text(text, size=1200, overlap=150)
        for i, chunk in enumerate(chunks, 1):
            cid = f"{name}#c{i}"
            st["docs"].append({"id": cid, "text": chunk, "meta": {"source": "user", "name": name, "chunk": i}})
            X = _emb([chunk])
            st["index"].add(X)
            added += 1

    if added:
        _persist()
    return {"ok": True, "added_chunks": added, "docs": len(st["docs"])}

@app.post("/api/rag/ingest_lcgpa")
def ingest_lcgpa(body: IngestLCGPA):
    urls = body.urls or ["https://lcgpa.gov.sa/p/ar_SA/Home"]
    added = 0
    headers = {"User-Agent": f"{APP_NAME}/1.0"}

    with httpx.Client(timeout=30.0, headers=headers) as client:
        for u in urls:
            try:
                host = urlparse(u).hostname or ""
                if ALLOWED_DOMAIN not in host:
                    continue
                r = client.get(u)
                r.raise_for_status()
                text = _extract_visible_text(r.text)
                if not text.strip():
                    continue
                slug = _slug_from_url(u)
                name = f"lcgpa:{slug}"
                chunks = _chunk_text(text, size=1400, overlap=200)
                for i, chunk in enumerate(chunks, 1):
                    cid = f"{name}#c{i}"
                    st["docs"].append({"id": cid, "text": chunk, "meta": {"source": "lcgpa", "url": u, "slug": slug, "chunk": i}})
                    X = _emb([chunk])
                    st["index"].add(X)
                    added += 1
            except Exception:
                pass

    if added:
        _persist()
    return {"ok": True, "added_chunks": added, "docs": len(st["docs"])}

@app.post("/api/rag/search")
def search(body: SearchIn):
    q = body.query.strip()
    if not q or not st["docs"]:
        return {"ok": True, "results": []}
    Q = _emb([q])
    k = min(body.k, len(st["docs"]))
    D, I = st["index"].search(Q, k)
    results = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx == -1:
            continue
        d = st["docs"][idx]
        results.append({
            "id": d["id"],
            "score": float(score),
            "meta": d.get("meta", {}),
            "preview": d["text"][:280]
        })
    return {"ok": True, "results": results}

@app.post("/api/rag/chat")
def chat(body: ChatIn):
    user_msg = ""
    for m in reversed(body.messages):
        if m.get("role") == "user":
            user_msg = m.get("content", "")
            break

    if _is_greeting(user_msg):
        content = "مرحباً! كيف أساعدك في أسئلة المحتوى المحلي من مستنداتك أو صفحات LCGPA؟"
        usage = {
            "prompt_tokens": _approx_tokens(" ".join([x.get("content", "") for x in body.messages])),
            "completion_tokens": _approx_tokens(content),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return {"ok": True, "content": content, "sources": [], "usage": usage}

    ctx, sources, top_score = "", [], 0.0
    if st["docs"] and user_msg:
        Q = _emb([user_msg])
        k = min(body.k, len(st["docs"]))
        D, I = st["index"].search(Q, k)

        # ✅ خزن النتائج + النصوص مباشرة حسب idx (بدون next(..) البطيء)
        retrieved_docs: list[dict] = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx == -1:
                continue
            d = st["docs"][idx]
            retrieved_docs.append(d)
            sources.append({"id": d["id"], "score": float(score), "meta": d.get("meta", {})})
            top_score = max(top_score, float(score))

        if top_score >= MIN_SCORE:
            chunks = []
            for d in retrieved_docs[:k]:
                tag = d.get("meta", {}).get("name") or d.get("meta", {}).get("slug", "doc")
                chunks.append(f"[{tag}] {d['text']}")
            ctx = "\n\n".join(chunks)

    if not ctx.strip():
        content = (
            "أنا مساعد المحتوى المحلي. أستطيع مساعدتك في الأنظمة واللوائح، "
            "نسب المحتوى المحلي، الشهادات، ومتطلبات العقود حسب هيئة المحتوى المحلي "
            "والمشتريات الحكومية."
        )
        usage = {
            "prompt_tokens": _approx_tokens(" ".join([x.get("content", "") for x in body.messages])),
            "completion_tokens": _approx_tokens(content),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return {"ok": True, "content": content, "sources": [], "usage": usage}

    if os.environ.get("DISABLE_LLM", "0") == "1":
        extracted = ctx[:1500]
        content = (
            "ملخص (استخراجي) من المصادر المصرّح بها:\n"
            + extracted +
            "\n\nالخطوة التالية: أضِف تفاصيل سؤالك أو ارفع مستنداتك لتحسين الإجابة."
        )
        prompt_text = "\n".join(f"{m.get('role')}: {m.get('content')}" for m in body.messages)
        usage = {
            "prompt_tokens": _approx_tokens(prompt_text),
            "completion_tokens": _approx_tokens(content),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return {"ok": True, "content": content, "sources": sources, "usage": usage}

    unified_user_prompt = f"""
{LCGPA_SYS_PROMPT.strip()}

[السياق المصرّح به]
{ctx}

[سؤال المستخدم]
{(user_msg or '').strip()}
""".strip()

    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "user", "content": unified_user_prompt}
        ],
        "temperature": float(body.temperature or 0.2),
        "max_tokens": int(body.max_tokens or 200),
    }

    try:
        with httpx.Client(timeout=120.0) as client:
            headers = _auth_headers(LLM_BASE) or {}
            headers["Content-Type"] = "application/json"
            r = client.post(
                f"{LLM_BASE}/chat/completions",
                content=json.dumps(payload, ensure_ascii=False),
                headers=headers,
            )
            try:
                r.raise_for_status()
            except httpx.HTTPStatusError as e:
                return {"ok": False, "error": f"{e}. body={r.text}"}

            data = r.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
            if not content:
                content = data.get("content") or json.dumps(data, ensure_ascii=False)

            usage = {
                "prompt_tokens": _approx_tokens(unified_user_prompt),
                "completion_tokens": _approx_tokens(content),
            }
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]

            return {"ok": True, "content": content, "sources": sources, "usage": usage}

    except Exception as e:
        return {"ok": False, "error": str(e)}

@app.get("/api/rag/list")
def list_docs():
    files, pages = {}, {}
    for d in st["docs"]:
        meta = d.get("meta", {})
        src = meta.get("source")
        if src == "user":
            name = meta.get("name", "unknown")
            rec = files.setdefault(name, {"name": name, "chunks": 0})
            rec["chunks"] += 1
        elif src == "lcgpa":
            slug = meta.get("slug", "unknown")
            url = meta.get("url")
            rec = pages.setdefault(slug, {"slug": slug, "url": url, "chunks": 0})
            rec["chunks"] += 1
    return {
        "ok": True,
        "total_chunks": len(st["docs"]),
        "user_files": sorted(files.values(), key=lambda x: x["name"]),
        "lcgpa_pages": sorted(pages.values(), key=lambda x: x["slug"]),
    }

# ---------------- Local runner ----------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "rag_service_strict_lcgpa:app",
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "8000")),
        reload=False,
    )
