from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
from pathlib import Path
import shutil

app = FastAPI(title="LC RAG API (temp)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/health")
def health():
    return {"ok": True, "note": "temp RAG ingest API running"}

@app.post("/api/rag/ingest_files")
async def ingest_files(files: List[UploadFile] = File(...)):
    saved = []
    for f in files:
        target = UPLOAD_DIR / f.filename
        with target.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append({"filename": f.filename, "path": str(target)})
    return {"ok": True, "count": len(saved), "saved": saved}
