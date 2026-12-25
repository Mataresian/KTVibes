"""Client for a GPU server (gpu_server.py): with KTVIBES_GPU_URL set, separation and alignment run there.

These calls block, so they run in worker threads, like the local models they stand in for.
"""
import base64
import os
import time
from contextlib import contextmanager
from pathlib import Path
import httpx
from . import stems

POLL = 0.5  # seconds between progress checks
RETRIES = 10  # failed checks in a row before a running job is given up

def url() -> str:
    """The GPU server's address, or "" to run the models here."""
    return os.environ.get("KTVIBES_GPU_URL", "").strip().rstrip("/")

@contextmanager
def connect():
    token = os.environ.get("KTVIBES_GPU_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    address = url()
    try:
        with httpx.Client(base_url=address, headers=headers, timeout=httpx.Timeout(120, connect=10)) as client:
            yield client
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            raise RuntimeError("The GPU server refused the token. Set KTVIBES_GPU_TOKEN to the same value on both machines.") from exc
        raise RuntimeError(f"The GPU server at {address} answered {exc.response.status_code}.") from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Can't reach the GPU server at {address}: {exc}") from exc

def check() -> str:
    """The device the server runs its models on; raises if it can't be used."""
    with connect() as client:
        return client.get("/health").raise_for_status().json()["device"]

def wait(client, job_id: str, progress=None) -> dict:
    """Poll a job to its end, riding out short network drops; returns its result."""
    failures = 0
    while True:
        try:
            job = client.get(f"/jobs/{job_id}").raise_for_status().json()
            failures = 0
        except httpx.TransportError:
            failures += 1
            if failures >= RETRIES:
                raise
        else:
            if job["status"] == "error":
                raise RuntimeError(f"GPU server: {job['error']}")
            if progress:
                progress(job["progress"])
            if job["status"] == "done":
                return job["result"]
        time.sleep(POLL)

def forget(client, job_id: str):
    try:
        client.delete(f"/jobs/{job_id}")
    except httpx.HTTPError:
        pass  # the server drops uncollected jobs itself

@contextmanager
def job(client, path: str, **request):
    """Start a job and drop it from the server afterwards, whether or not it worked."""
    job_id = client.post(path, **request).raise_for_status().json()["id"]
    try:
        yield job_id
    finally:
        forget(client, job_id)

def separate(source: Path, destination: Path, progress=None) -> tuple[float, float]:
    """Same contract as separate.separate, with the work done on the GPU server."""
    with connect() as client, job(client, "/jobs/separate", content=source.read_bytes()) as job_id:
        result = wait(client, job_id, progress)
        destination.mkdir(parents=True, exist_ok=True)
        downloaded = []
        for name in stems.NAMES:
            temporary = destination / f"{name}.tmp.opus"
            temporary.write_bytes(client.get(f"/jobs/{job_id}/{name}").raise_for_status().content)
            downloaded.append((temporary, destination / f"{name}.opus"))
        for temporary, final in downloaded:  # only once both have arrived
            temporary.replace(final)
    return result["seconds"], result["gain"]

def align(lines: list[dict], vocals: Path, progress=None) -> set[int]:
    """Same contract as align.align, reading the vocals from their file: sets `units` on the lines
    the server could place and returns their indexes."""
    payload = {"lines": lines, "vocals": base64.b64encode(vocals.read_bytes()).decode()}
    with connect() as client, job(client, "/jobs/align", json=payload) as job_id:
        units = wait(client, job_id, progress)["units"]
    for index, found in units.items():
        lines[int(index)]["units"] = found
    return {int(index) for index in units}
