"""Sequential, resumable, checksum-verified downloads into a destination folder."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_url
from huggingface_hub.utils import build_hf_headers

from . import __version__, ollama
from .hub import RepoFile, Variant

CHUNK = 4 * 1024 * 1024
RETRIES = 3
MANIFEST = "huggingsafe.json"

QUEUED = "queued"
RUNNING = "downloading"
IMPORTING = "importing"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"


class Cancelled(Exception):
    pass


class DownloadError(Exception):
    pass


@dataclass
class Job:
    repo: str
    revision: str
    variant: Variant
    dest_root: Path
    state: str = QUEUED
    done_bytes: int = 0
    current: str = ""
    error: str = ""
    started: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event)
    # Set to add the finished download to an Ollama server as this model name.
    ollama_host: str = ""
    ollama_name: str = ""
    import_done: int = 0

    @property
    def total_bytes(self) -> int:
        return self.variant.size

    @property
    def target_dir(self) -> Path:
        return self.dest_root.expanduser() / self.repo

    @property
    def label(self) -> str:
        return f"{self.repo} · {self.variant.name}"

    def cancel(self) -> None:
        self.cancel_event.set()
        if self.state == QUEUED:
            self.state = CANCELLED


class Manager:
    """Runs one job at a time, so a NAS sees a single steady stream."""

    def __init__(self) -> None:
        self.jobs: list[Job] = []
        self._queue: queue.Queue[Job] = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="downloads").start()

    def add(self, job: Job) -> Job:
        self.jobs.append(job)
        self._queue.put(job)
        return job

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job.state == QUEUED:
                run(job)


def run(job: Job) -> None:
    job.state = RUNNING
    job.started = time.monotonic()
    try:
        _run(job)
        if job.ollama_name:
            job.state = IMPORTING
            job.current = ""
            _import(job)
        job.state = DONE
        job.current = ""
    except Cancelled:
        job.state = CANCELLED
    except Exception as e:  # surfaced in the UI, never raised into the worker thread
        if job.cancel_event.is_set():
            job.state = CANCELLED
            return
        job.state = FAILED
        job.error = _describe(e, job.repo)


def _import(job: Job) -> None:
    def sent(n: int) -> None:
        job.import_done += n

    try:
        ollama.create(job.ollama_host, job.ollama_name, job.target_dir, job.variant, sent, job.cancel_event)
    except ollama.OllamaError as e:
        raise ollama.OllamaError(f"Downloaded, but Ollama import failed: {e}") from e
    except httpx.HTTPError as e:
        raise ollama.OllamaError(f"Downloaded, but couldn't reach Ollama at {job.ollama_host}: {e}") from e


def _describe(e: Exception, repo: str) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        code = e.response.status_code
        if code in (401, 403):
            return f"Access denied ({code}). Accept the license at https://huggingface.co/{repo} and run `hf auth login`."
        return f"HTTP {code} from {e.request.url.host}"
    if isinstance(e, OSError) and e.strerror:
        return f"{e.strerror}: {e.filename or ''}".strip(": ")
    return str(e) or type(e).__name__


def _run(job: Job) -> None:
    target = job.target_dir
    target.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(target)
    verified = manifest.get("files", {})

    pending = [f for f in job.variant.files if not _already_have(target / f.path, f, verified.get(f.path))]
    for f in job.variant.files:
        if f not in pending:
            job.done_bytes += f.size
    _check_space(target, pending)

    headers = build_hf_headers(library_name="huggingsafe", library_version=__version__)
    with httpx.Client(headers=headers, follow_redirects=True, timeout=httpx.Timeout(30, read=120)) as client:
        for f in pending:
            if job.cancel_event.is_set():
                raise Cancelled
            job.current = f.path
            _fetch(client, job, f, target / f.path)
            verified[f.path] = _record(f)
            _write_manifest(target, job, verified)
    _write_manifest(target, job, verified, completed=True)


def _already_have(path: Path, f: RepoFile, record: dict | None) -> bool:
    if not path.is_file() or path.stat().st_size != f.size:
        return False
    return record == _record(f)


def _record(f: RepoFile) -> dict:
    return {"size": f.size, "sha256": f.sha256} if f.sha256 else {"size": f.size, "blob_id": f.blob_id}


def _check_space(target: Path, files: list[RepoFile]) -> None:
    needed = sum(f.size - _part_size(target / f.path) for f in files)
    free = shutil.disk_usage(target).free
    if needed > free:
        raise DownloadError(f"Not enough space at {target}: need {needed / 1e9:.1f} GB, {free / 1e9:.1f} GB free")


def _part_path(path: Path) -> Path:
    return path.with_name(path.name + ".part")


def _part_size(path: Path) -> int:
    part = _part_path(path)
    return part.stat().st_size if part.is_file() else 0


def _hasher(f: RepoFile):
    if f.sha256:
        return hashlib.sha256()
    h = hashlib.sha1()
    h.update(b"blob %d\0" % f.size)  # git's object id for files stored outside LFS
    return h


def _expected(f: RepoFile) -> str | None:
    return f.sha256 or f.blob_id


def _fetch(client: httpx.Client, job: Job, f: RepoFile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = _part_path(path)
    url = hf_hub_url(job.repo, f.path, revision=job.revision)
    base = job.done_bytes

    for attempt in range(1, RETRIES + 1):
        h = _hasher(f)
        have = 0
        if part.is_file() and part.stat().st_size <= f.size:
            with part.open("rb") as fh:
                while chunk := fh.read(CHUNK):
                    _check_cancel(job)
                    h.update(chunk)
                    have += len(chunk)
        else:
            part.unlink(missing_ok=True)
        job.done_bytes = base + have
        try:
            if have < f.size:
                _stream(client, url, job, part, h, have)
            break
        except (httpx.TransportError, httpx.RemoteProtocolError):
            if attempt == RETRIES:
                raise
            time.sleep(2 * attempt)

    size = part.stat().st_size
    if size != f.size:
        problem = f"size {size:,} bytes, expected {f.size:,}"
    elif _expected(f) and h.hexdigest() != _expected(f):
        problem = "checksum mismatch"
    else:
        problem = ""
    if problem:
        part.unlink(missing_ok=True)
        raise DownloadError(f"{f.path}: {problem}. The bad copy was discarded; download again to retry.")
    os.replace(part, path)
    job.done_bytes = base + f.size


def _stream(client: httpx.Client, url: str, job: Job, part: Path, h, have: int) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    with client.stream("GET", url, headers=headers) as r:
        r.raise_for_status()
        if have and r.status_code != 206:
            # Server ignored the range; empty the part file so the retry starts from zero.
            part.write_bytes(b"")
            raise httpx.RemoteProtocolError("range not honoured", request=r.request)
        with part.open("ab") as out:
            for chunk in r.iter_bytes(CHUNK):
                _check_cancel(job)
                out.write(chunk)
                h.update(chunk)
                job.done_bytes += len(chunk)


def _check_cancel(job: Job) -> None:
    if job.cancel_event.is_set():
        raise Cancelled


def _read_manifest(target: Path) -> dict:
    try:
        return json.loads((target / MANIFEST).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_manifest(target: Path, job: Job, verified: dict, completed: bool = False) -> None:
    data = _read_manifest(target)
    data.update(repo=job.repo, revision=job.revision, files=verified)
    if completed:
        variants = data.setdefault("variants", {})
        variants[job.variant.name] = {
            "format": job.variant.format,
            "files": [f.path for f in job.variant.files],
            "completed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
    tmp = target / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(target / MANIFEST)
