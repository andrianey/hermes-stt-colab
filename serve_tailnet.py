#!/usr/bin/env python3
"""Colab: serve whisper-large-v3-turbo, join the tailnet as colab-stt, publish on :8080.

Runs headless end to end so a single cell can start it:
  !curl -fsSL -o /content/s.py <raw url of this file> && !python /content/s.py

Prints LOGIN_URL=<...> when Tailscale wants the browser, then TAILNET_JOINED,
then SERVE_DONE, then blocks (the API server must keep the process alive).
"""
import glob
import os
import re
import subprocess
import sys
import threading
import time

PY = sys.executable
TS_SOCK = "/content/ts/tailscaled.sock"
TS_STATE = "/content/ts/tailscaled.state"


def say(msg):
    print(msg, flush=True)


def pip(*args):
    subprocess.run([PY, "-m", "pip", "install", "-q", *args], check=False)


say("[1/6] installing packages")
pip("faster-whisper", "fastapi", "uvicorn", "python-multipart", "requests")
pip("nvidia-cudnn-cu12==9.*", "nvidia-cublas-cu12")

libs = []
for pat in ("/usr/local/lib/python3*/dist-packages/nvidia/cudnn/lib",
            "/usr/local/lib/python3*/dist-packages/nvidia/cublas/lib",
            "/usr/lib/python3*/dist-packages/nvidia/cudnn/lib",
            "/usr/lib/python3*/dist-packages/nvidia/cublas/lib",
            "/content/nvidia/cudnn/lib", "/content/nvidia/cublas/lib"):
    libs += glob.glob(pat)
say(f"[2/6] cudnn/cublas libs: {len(libs)}")
# The dynamic linker reads LD_LIBRARY_PATH only at process start, so re-exec once with it set.
_ld = os.environ.get("LD_LIBRARY_PATH", "")
if libs and not os.environ.get("HERMES_STT_REEXEC"):
    os.environ["HERMES_STT_REEXEC"] = "1"
    os.environ["LD_LIBRARY_PATH"] = ":".join(libs) + (":" + _ld if _ld else "")
    say("[2/6] re-exec with LD_LIBRARY_PATH so ctranslate2 can dlopen libcublas.so.12")
    os.execve(sys.executable, [sys.executable] + sys.argv, os.environ)

import numpy as np
import requests
from faster_whisper import WhisperModel

model = None
try:
    model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    say("[3/6] model loaded on cuda fp16")
except Exception as exc:
    say(f"[3/6] cuda failed ({type(exc).__name__}: {str(exc)[:120]}), falling back to cpu int8")
    model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=4)


def decode(path):
    """ffmpeg -> 16 kHz mono float32 (bypasses PyAV; av>=19 dropped av.open(metadata_errors=...))."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le",
                          "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def transcribe(path, language=""):
    audio = decode(path) if isinstance(path, str) else path
    segs, _ = model.transcribe(audio, language=(language or None), beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segs).strip()


sample = "/content/jfk.wav"
if not os.path.exists(sample):
    subprocess.run(["curl", "-sL", "-o", sample,
                    "https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav"], check=False)
dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", sample], capture_output=True, text=True).stdout.strip() or 0)
t0 = time.time()
txt = transcribe(sample, "en")
el = time.time() - t0
say(f"[4/6] SPEED {dur:.1f}s audio in {el:.2f}s = {dur/el:.1f}x realtime")

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
import tempfile
import uvicorn

app = FastAPI()


@app.get("/health")
def health():
    return {"ok": True, "device": str(model.model.device)}


@app.post("/v1/audio/transcriptions")
async def tx(file: UploadFile = File(...), model_name: str = Form("", alias="model"),
             language: str = Form("")):
    data = await file.read()
    suffix = os.path.splitext(file.filename or "a.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = fh.name
    try:
        text = transcribe(path, language)
    except Exception as exc:
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return {"text": text}


threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"),
                 daemon=True).start()
time.sleep(5)
requests.get("http://127.0.0.1:8000/health", timeout=15).raise_for_status()
say("[5/6] SERVER_UP on :8000")

say("[6/6] installing tailscale")
subprocess.run("curl -fsSL https://tailscale.com/install.sh | sh", shell=True, check=False)
os.makedirs("/content/ts", exist_ok=True)
os.makedirs("/var/run/tailscale", exist_ok=True)
os.makedirs("/var/lib/tailscale", exist_ok=True)
# Cloud Colab has no systemd, so the daemon must be started by hand. Use the
# DEFAULT socket/state paths: the CLI ignores TS_SOCKET, so a custom --socket
# made every later `tailscale status/up/serve` call fail with
# "dial unix /var/run/tailscale/tailscaled.sock: no such file or directory".
TS_SOCK = "/var/run/tailscale/tailscaled.sock"
TS_STATE = "/var/lib/tailscale/tailscaled.state"
subprocess.run("pkill -f tailscaled 2>/dev/null; sleep 1", shell=True, check=False)
subprocess.Popen(["tailscaled", "--tun=userspace-networking", f"--state={TS_STATE}",
                  f"--socket={TS_SOCK}"],
                 stdout=open("/content/ts/tailscaled.log", "w"), stderr=subprocess.STDOUT)
env = dict(os.environ)
for _ in range(30):
    if os.path.exists(TS_SOCK):
        break
    time.sleep(1)
say(f"tailscaled socket: {'up' if os.path.exists(TS_SOCK) else 'MISSING'}")

AUTHKEY = os.environ.get("TS_AUTHKEY", "").strip()
up_cmd = (["tailscale", "up", f"--authkey={AUTHKEY}", "--hostname=colab-stt", "--accept-dns=false"]
          if AUTHKEY else
          ["tailscale", "up", "--hostname=colab-stt", "--accept-dns=false"])
say("joining tailnet" + (" with authkey" if AUTHKEY else " (interactive: watch for LOGIN_URL)"))
proc = subprocess.Popen(up_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1)
_up_lines = []
threading.Thread(target=lambda: [_up_lines.append(l.rstrip()) for l in proc.stdout],
                 daemon=True).start()

def _drain():
    while _up_lines:
        say(_up_lines.pop(0))

login = ""
t0 = time.time()
while time.time() - t0 < 45:
    time.sleep(2)
    _drain()
    for line in list(_up_lines):
        if "https://login.tailscale.com" in line:
            login = line.strip()
    st = subprocess.run(["tailscale", "status"], env=env, capture_output=True, text=True).stdout
    if st.strip() and "Logged out" not in st:
        break
    if login:
        break
for _ in range(150):
    st = subprocess.run(["tailscale", "status"], env=env, capture_output=True, text=True).stdout
    if st.strip() and "Logged out" not in st:
        say(st)
        say("TAILNET_JOINED")
        break
    time.sleep(4)
else:
    say("TAILNET_TIMEOUT")
    sys.exit(1)

r = subprocess.run(["tailscale", "serve", "--bg", "--http=8080", "http://127.0.0.1:8000"],
                   env=env, capture_output=True, text=True)
say(r.stdout.strip() or "")
say(r.stderr.strip() or "")
say(subprocess.run(["tailscale", "serve", "status"], env=env, capture_output=True, text=True).stdout)
say("SERVE_DONE")

while True:
    time.sleep(3600)
