"""The GPU half of KTVibes on its own machine: vocal separation and lyric alignment over HTTP.

Run `uv run ktvibes-gpu` there, then start KTVibes with KTVIBES_GPU_URL pointing at it (see gpu_client.py).
Work is a job: POST the audio, poll for progress, fetch the result, DELETE the job.
"""
import asyncio
import base64
import binascii
import hmac
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import soundfile as sf
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from . import align, stems

log = logging.getLogger(__name__)
MAX_BYTES = 300 * 1024 * 1024  # far above an hour of audio
KEEP = 3600  # seconds a finished job waits to be collected
jobs: dict[str, dict] = {}
# Each model has its own lock, so one separation and one alignment can run side by side, as they do locally.
pool = ThreadPoolExecutor(2)

def token() -> str:
    return os.environ.get("KTVIBES_GPU_TOKEN", "")

def authorize(request: Request):
    expected = f"Bearer {token()}".encode()
    if token() and not hmac.compare_digest(request.headers.get("authorization", "").encode(), expected):
        raise HTTPException(401, "Wrong or missing token")

def warm_models():
    from . import separate
    for name, load in (("separation", separate.warm), ("alignment", align.warm)):
        try:
            load()
        except Exception:
            log.exception("Could not preload the %s model", name)

@asynccontextmanager
async def lifespan(app):
    warming = asyncio.create_task(asyncio.to_thread(warm_models))  # noqa: F841 (held so the task isn't collected)
    yield

app = FastAPI(title="KTVibes GPU server", lifespan=lifespan, dependencies=[Depends(authorize)])

def device() -> str:
    from .separate import _device
    return _device()

@app.get("/health")
def health():
    return {"service": "ktvibes-gpu", "device": device()}

async def body(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Too large")
    return bytes(data)

def discard(job_id: str):
    if job := jobs.pop(job_id, None):
        shutil.rmtree(job["folder"], ignore_errors=True)

def start(audio: bytes, name: str, work) -> dict:
    """Save the upload in a folder of its own and run work(job, path) on the pool."""
    for job_id, old in list(jobs.items()):
        if old["finished"] and time.monotonic() - old["finished"] > KEEP:
            discard(job_id)
    job_id = uuid.uuid4().hex
    folder = Path(tempfile.mkdtemp(prefix="ktvibes-gpu-"))
    source = folder / name
    source.write_bytes(audio)
    job = jobs[job_id] = {"folder": folder, "status": "running", "progress": 0.0, "result": None, "error": None, "finished": None}

    def run():
        try:
            job["result"] = work(job, source)
            job["status"] = "done"
        except Exception as exc:
            log.exception("Job %s failed", job_id)
            job["error"], job["status"] = str(exc)[-500:] or type(exc).__name__, "error"
        job["finished"] = time.monotonic()
    pool.submit(run)
    return {"id": job_id}

def separate_job(job: dict, source: Path) -> dict:
    from .separate import separate
    seconds, gain = separate(source, job["folder"], lambda fraction: job.update(progress=fraction))
    return {"seconds": seconds, "gain": gain}

@app.post("/jobs/separate", status_code=201)
async def new_separation(request: Request):
    return start(await body(request), "audio", separate_job)

@app.post("/jobs/align", status_code=201)
async def new_alignment(request: Request):
    try:
        payload = json.loads(await body(request))
        lines, audio = payload["lines"], base64.b64decode(payload["vocals"], validate=True)
    except (ValueError, KeyError, TypeError, binascii.Error) as exc:
        raise HTTPException(400, "Expected lyric lines and base64 vocals") from exc

    def work(job, source):
        samples, rate = sf.read(source, dtype="float32")
        aligned = align.align(lines, samples, rate, progress=lambda fraction: job.update(progress=fraction))
        return {"units": {index: lines[index]["units"] for index in aligned}}
    return start(audio, "vocals", work)

def find(job_id: str) -> dict:
    if job := jobs.get(job_id):
        return job
    raise HTTPException(404, "No such job")

@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = find(job_id)
    return {key: job[key] for key in ("status", "progress", "result", "error")}

@app.get("/jobs/{job_id}/{name}")
def job_stem(job_id: str, name: str):
    job = find(job_id)
    if name not in stems.NAMES or job["status"] != "done" or not (path := job["folder"] / f"{name}.opus").is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/ogg")

@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    if find(job_id)["status"] == "running":
        raise HTTPException(409, "Still running")
    discard(job_id)
    return {"deleted": job_id}

def run():
    """`uv run ktvibes-gpu`: one process only, since jobs and models live in memory."""
    import uvicorn
    host = os.environ.get("KTVIBES_GPU_HOST", "0.0.0.0")
    port = int(os.environ.get("KTVIBES_GPU_PORT", 8766))
    if not token() and host not in ("127.0.0.1", "localhost", "::1"):
        sys.exit("Set KTVIBES_GPU_TOKEN to a long random string (and the same one for KTVibes), "
                 "or set KTVIBES_GPU_HOST=127.0.0.1 to accept this machine only.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        sys.exit("ffmpeg not found on PATH. Install it, then run ktvibes-gpu again.")
    print(f"KTVibes GPU server on port {port}, running models on {device()}.", flush=True)
    uvicorn.run(app, host=host, port=port)
