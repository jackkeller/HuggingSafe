"""Importing downloaded models into an Ollama server, local or remote."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import httpx

from .hub import GGUF, SAFETENSORS, RepoFile, Variant

DEFAULT_PORT = 11434
CHUNK = 4 * 1024 * 1024
IMPORTABLE = (GGUF, SAFETENSORS)

# Text files Ollama reads from a safetensors folder; repo docs and licences are left out.
_SAFETENSORS_EXTRA = {".json", ".jinja", ".model", ".txt", ".tiktoken"}
_DOCS = {"readme", "license", "licence", "notice", "use_policy"}


class OllamaError(Exception):
    pass


def host_url(raw: str | None = None) -> str:
    """Normalise an OLLAMA_HOST-style value ("0.0.0.0", "gpu-box:11434", "http://…") to a base URL."""
    raw = (raw or os.environ.get("OLLAMA_HOST") or "127.0.0.1").strip().rstrip("/")
    # Same defaults as Ollama's own client: a bare host gets 11434, an explicit scheme its usual port.
    if "://" not in raw:
        raw, default_port = "http://" + raw, DEFAULT_PORT
    else:
        default_port = 443 if raw.startswith("https://") else 80
    parts = urlsplit(raw)
    host = parts.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}:{parts.port or default_port}{parts.path}"


def version(host: str) -> str | None:
    try:
        r = httpx.get(f"{host}/api/version", timeout=2)
        r.raise_for_status()
        return r.json().get("version")
    except (httpx.HTTPError, ValueError):
        return None


def suggested_name(repo_id: str, variant: Variant) -> str:
    base = repo_id.split("/")[-1].lower()
    base = re.sub(r"[-_.]gguf$", "", base)
    tag = variant.name.lower() if variant.format == GGUF else variant.name.lower().replace(", ", "-")
    clean = lambda s: re.sub(r"[^a-z0-9_.-]+", "-", s).strip("-._") or "latest"  # noqa: E731
    return f"{clean(base)}:{clean(tag)}"


_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*(/[a-zA-Z0-9][a-zA-Z0-9_.-]*)?(:[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127})?$")


def valid_name(name: str) -> bool:
    return bool(_NAME.match(name))


def import_files(variant: Variant) -> list[RepoFile]:
    if variant.format == GGUF:
        return list(variant.files)
    picked = []
    for f in variant.files:
        p = PurePosixPath(f.path)
        if p.suffix == ".safetensors" or (p.suffix in _SAFETENSORS_EXTRA and p.stem.lower() not in _DOCS):
            picked.append(f)
    return picked


def import_size(variant: Variant) -> int:
    return sum(f.size for f in import_files(variant))


def create(
    host: str,
    name: str,
    folder: Path,
    variant: Variant,
    on_bytes: Callable[[int], None],
    cancel: threading.Event,
) -> None:
    """Upload the variant's files from `folder` as blobs (skipping ones Ollama has) and create `name`."""
    if variant.format not in IMPORTABLE:
        raise OllamaError(f"Ollama can't import {variant.format} models")
    files: dict[str, str] = {}
    with httpx.Client(base_url=host, timeout=httpx.Timeout(30, read=None)) as client:
        for f in import_files(variant):
            path = folder / f.path
            digest = "sha256:" + (f.sha256 or _sha256(path))
            if client.head(f"/api/blobs/{digest}").status_code != 200:
                r = client.post(f"/api/blobs/{digest}", content=_read(path, on_bytes, cancel))
                if r.status_code >= 400:
                    raise OllamaError(_error(r.text) or f"upload of {f.path} failed (HTTP {r.status_code})")
            else:
                on_bytes(f.size)
            # GGUF parts and projectors keep their file names; a safetensors folder keeps its layout.
            files[PurePosixPath(f.path).name if variant.format == GGUF else f.path] = digest

        with client.stream("POST", "/api/create", json={"model": name, "files": files}) as r:
            for line in r.iter_lines():
                if cancel.is_set():
                    raise OllamaError("cancelled while Ollama was creating the model")
                if err := _error(line):
                    raise OllamaError(err)
            if r.status_code >= 400:
                raise OllamaError(f"create failed (HTTP {r.status_code})")


def _read(path: Path, on_bytes: Callable[[int], None], cancel: threading.Event) -> Iterator[bytes]:
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            if cancel.is_set():
                raise OllamaError("cancelled")
            on_bytes(len(chunk))
            yield chunk


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _error(text: str) -> str | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data.get("error") if isinstance(data, dict) else None
