"""Thin wrapper around the Google Gemini REST API (no SDK, so nothing breaks on SDK updates).

If GEMINI_API_KEY is missing or the API fails, callers fall back to offline mode.
"""
import os
import time

import numpy as np
import requests

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
TIMEOUT = 60
_models = {
    "chat": os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
    "embed": os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip(),
}
_discovered = set()


class LLMError(Exception):
    pass


def api_key():
    return os.getenv("GEMINI_API_KEY", "").strip()


def available():
    return bool(api_key())


def _headers():
    return {"x-goog-api-key": api_key(), "Content-Type": "application/json"}


def _post(path, body):
    last = None
    for attempt in range(3):
        try:
            r = requests.post(f"{BASE_URL}/{path}", headers=_headers(), json=body, timeout=TIMEOUT)
        except requests.RequestException as e:
            last = LLMError(f"Network error: {e}")
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        last = LLMError(f"Gemini API {r.status_code}: {r.text[:300]}")
        last.status = r.status_code
        if r.status_code in (429, 500, 503):
            time.sleep(2 * (attempt + 1))
            continue
        break
    raise last


def _discover(kind):
    """Pick a working model automatically if the configured one is unavailable."""
    r = requests.get(f"{BASE_URL}/models", headers=_headers(), params={"pageSize": 1000}, timeout=TIMEOUT)
    r.raise_for_status()
    method = "generateContent" if kind == "chat" else "embedContent"
    names = [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
             if method in m.get("supportedGenerationMethods", [])]
    bad = ("image", "tts", "audio", "live", "vision", "exp", "preview")
    if kind == "chat":
        good = [n for n in names if "flash" in n and not any(b in n for b in bad)]
    else:
        good = [n for n in names if "embedding" in n]
    if not good:
        raise LLMError(f"No {kind} model available for this API key")
    _models[kind] = sorted(good)[-1]


def _call(kind, action, make_body):
    """make_body(model_name) -> request body; rebuilt if the model is switched."""
    try:
        return _post(f"models/{_models[kind]}:{action}", make_body(_models[kind]))
    except LLMError as e:
        if getattr(e, "status", None) in (400, 404) and kind not in _discovered:
            _discovered.add(kind)
            _discover(kind)
            return _post(f"models/{_models[kind]}:{action}", make_body(_models[kind]))
        raise


def generate(prompt, temperature=0.2):
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    data = _call("chat", "generateContent", lambda m: body)
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        raise LLMError("Empty response from Gemini")
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise LLMError("Empty response from Gemini")
    return text.strip()


def embed(texts, task="RETRIEVAL_DOCUMENT"):
    """Return a (n, d) array of L2-normalised embeddings."""
    out = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        def make_body(model, batch=batch):
            return {"requests": [{
                "model": f"models/{model}",
                "content": {"parts": [{"text": t[:8000] or " "}]},
                "taskType": task,
            } for t in batch]}
        data = _call("embed", "batchEmbedContents", make_body)
        out.extend(e["values"] for e in data["embeddings"])
    arr = np.array(out, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms
