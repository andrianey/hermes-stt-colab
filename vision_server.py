"""Qwen2.5-VL vision/OCR server for Colab T4 — a fallback rung for the vision chain.

Why: the bansos free pool returns HTTP 200 with empty content and sometimes hallucinates
text instead of reading the image. A local VLM answers offline and predictably.

Endpoints
  GET  /health                  -> {ok, model, device, dtype}
  POST /ocr   (multipart file)  -> {text, ms, prompt}

Tailnet: joins as colab-vision and serves :8082 -> 127.0.0.1:8002
(cloud Colab has no systemd, and the tailscale CLI ignores TS_SOCKET, so the daemon must
be started by hand on the DEFAULT socket path; same fix as serve_tailnet.py).
"""
import os
import subprocess
import sys
import time

SAY = lambda m: print(m, flush=True)

SAY("[1/5] installing packages")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.49",
                "accelerate", "qwen-vl-utils", "pillow", "fastapi", "uvicorn",
                "python-multipart", "requests"], check=False)

SAY("[2/5] loading model")
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor  # noqa: E402

MODEL = os.environ.get("VISION_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL, torch_dtype=DTYPE, device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL)
SAY(f"[3/5] VISION_READY {MODEL} device={DEVICE} dtype={DTYPE}")

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from qwen_vl_utils import process_vision_info  # noqa: E402

app = FastAPI()
DEFAULT_PROMPT = "Read all text in this image. Output only the text, preserving line breaks."


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "device": DEVICE, "dtype": str(DTYPE)}


@app.post("/ocr")
def ocr(file: UploadFile = File(...), prompt: str = Form(DEFAULT_PROMPT), max_new_tokens: int = Form(512)):
    import io
    t0 = time.time()
    img = Image.open(io.BytesIO(file.file.read())).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens)
    trimmed = out[:, inputs.input_ids.shape[1]:]
    answer = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    return {"text": answer, "ms": int((time.time() - t0) * 1000), "prompt": prompt}


# --- tailnet exposure -------------------------------------------------------
SAY("[4/5] tailnet")
TS_SOCK = "/var/run/tailscale/tailscaled.sock"
TS_STATE = "/var/lib/tailscale/tailscaled.state"
PORT = 8002
try:
    if not os.path.exists("/usr/bin/tailscale"):
        subprocess.run("curl -fsSL https://tailscale.com/install.sh | sh", shell=True, check=False)
    os.makedirs("/var/run/tailscale", exist_ok=True)
    os.makedirs("/var/lib/tailscale", exist_ok=True)
    subprocess.run("pkill -f tailscaled 2>/dev/null; sleep 1", shell=True, check=False)
    subprocess.Popen(["tailscaled", "--tun=userspace-networking", f"--state={TS_STATE}",
                      f"--socket={TS_SOCK}"],
                     stdout=open("/content/tailscaled.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(30):
        if os.path.exists(TS_SOCK):
            break
        time.sleep(1)
    SAY(f"tailscaled socket: {'up' if os.path.exists(TS_SOCK) else 'MISSING'}")
    key = os.environ.get("TS_AUTHKEY", "").strip()
    cmd = ["tailscale", "up", f"--authkey={key}", "--hostname=colab-vision", "--accept-dns=false"] \
        if key else ["tailscale", "up", "--hostname=colab-vision", "--accept-dns=false"]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(60):
        st = subprocess.run(["tailscale", "status"], capture_output=True, text=True).stdout
        if st.strip() and "Logged out" not in st:
            SAY("TAILNET_JOINED")
            break
        time.sleep(2)
    else:
        SAY("TAILNET_TIMEOUT")
    r = subprocess.run(["tailscale", "serve", "--bg", "--http=8082", f"http://127.0.0.1:{PORT}"],
                       capture_output=True, text=True)
    SAY(r.stdout.strip() or r.stderr.strip())
    SAY("SERVE_DONE")
except Exception as exc:
    SAY(f"tailnet step failed: {type(exc).__name__}: {exc}")

SAY("[5/5] serving")
uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
