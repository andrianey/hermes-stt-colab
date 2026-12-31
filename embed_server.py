"""bge-m3 embeddings server for Google Colab (OpenAI-compatible /v1/embeddings).

Run:  python /content/embed_server.py
Env:  EMBED_MODEL (default BAAI/bge-m3), EMBED_PORT (8001), EMBED_SERVE_PORT (8081)

Same tailnet conventions as serve_tailnet.py: userspace tailscaled on the DEFAULT
socket path (/var/run/tailscale/tailscaled.sock — the CLI ignores TS_SOCKET), then
`tailscale serve --http=<port>` so the endpoint is reachable only inside the tailnet.
"""
import os
import requests
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional, Union

MODEL_NAME = os.environ.get("EMBED_MODEL", "BAAI/bge-m3")
PORT = int(os.environ.get("EMBED_PORT", "8001"))
SERVE_PORT = os.environ.get("EMBED_SERVE_PORT", "8081")
TS_SOCK = "/var/run/tailscale/tailscaled.sock"


def say(msg: str) -> None:
    print(msg, flush=True)


say(f"[embed] loading {MODEL_NAME}")
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
kw = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
model = SentenceTransformer(MODEL_NAME, device=device, **kw)
dim = model.get_sentence_embedding_dimension()
say(f"[embed] EMBED_READY {MODEL_NAME} dim={dim} device={device}")

app = FastAPI()


class EmbeddingRequest(BaseModel):
    model: Optional[str] = MODEL_NAME
    input: Union[str, List[str]]
    encoding_format: Optional[str] = "float"


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "dim": dim, "device": device}


@app.post("/v1/embeddings")
def embeddings(req: EmbeddingRequest):
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32,
                        show_progress_bar=False)
    data = [{"object": "embedding", "index": i, "embedding": [float(x) for x in v]}
            for i, v in enumerate(vecs)]
    tokens = sum(len(t.split()) for t in texts)
    return {"object": "list", "data": data, "model": MODEL_NAME,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


# --- tailnet exposure -------------------------------------------------------
try:
    if os.path.exists(TS_SOCK):
        import subprocess
        r = subprocess.run(["tailscale", "serve", "--bg", f"--http={SERVE_PORT}",
                            f"http://127.0.0.1:{PORT}"],
                           capture_output=True, text=True, timeout=60)
        say(r.stdout.strip() or r.stderr.strip())
        say(f"[embed] SERVE_DONE http://colab-stt:{SERVE_PORT}")
    else:
        say("[embed] no tailscaled socket — serving on localhost only")
except Exception as exc:  # pragma: no cover
    say(f"[embed] tailscale serve failed: {exc}")

uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
