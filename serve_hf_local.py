import os
import time
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
import torch
from threading import Thread


MODEL_ID = os.getenv("LLAMA_MODEL_ID", "humain-ai/ALLaM-7B-Instruct-preview")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = (
    torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported()
    else torch.float16 if DEVICE == "cuda"
    else torch.float32
)

print(f"[boot] Loading model: {MODEL_ID} on {DEVICE} dtype={DTYPE}")

try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, use_fast=True, trust_remote_code=True
    )
except Exception as e:
    print("[warn] Fast tokenizer failed, falling back to slow. Reason:", e)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, use_fast=False, trust_remote_code=True
    )

if getattr(tokenizer, "pad_token", None) is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
    device_map="auto" if DEVICE == "cuda" else None,
    trust_remote_code=True
)
if DEVICE == "cpu":
    model = model.to(DEVICE)

app = FastAPI(title="Local OpenAI-Compatible Server (HF)")

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.95
    stream: Optional[bool] = False

@app.get("/v1/models")
def list_models():
    return {"data": [{"id": MODEL_ID, "object": "model"}]}

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_ID, "device": DEVICE, "dtype": str(DTYPE)}

def build_prompt(messages: List[ChatMessage]) -> str:
    """
    يفضّل استخدام apply_chat_template إن كان الموديل يدعمه.
    وإلا نطيح على fallback بسيط.
    """
    try:
        return tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False,
            add_generation_prompt=True
        )
    except Exception:
      
        prompt_lines = []
        for m in messages:
            role = m.role.lower()
            if role == "system":
                prompt_lines.append(f"System: {m.content}")
            elif role == "assistant":
                prompt_lines.append(f"Assistant: {m.content}")
            else:
                prompt_lines.append(f"User: {m.content}")
        prompt_lines.append("Assistant:")
        return "\n".join(prompt_lines)

@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    prompt = build_prompt(req.messages)
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=False
    ).to(model.device)

    max_new_tokens = int(req.max_tokens or 512)
    temperature = float(req.temperature or 0.7)
    top_p = float(req.top_p or 0.95)

    gen_kwargs = dict(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    if req.stream:
      
        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs.update(streamer=streamer)

        t = Thread(target=model.generate, kwargs=gen_kwargs)
        t.start()

        text = ""
        for chunk in streamer:
            text += chunk

        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }

    else:
        with torch.no_grad():
            output_ids = model.generate(**gen_kwargs)
        
        gen_part = output_ids[0][enc["input_ids"].shape[-1]:]
        text = tokenizer.decode(gen_part, skip_special_tokens=True)

        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }
