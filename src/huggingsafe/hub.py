"""Hugging Face Hub search, and grouping a repo's files into downloadable variants."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from huggingface_hub import HfApi

GGUF = "GGUF"
MLX = "MLX"
SAFETENSORS = "Safetensors"
FORMATS = (GGUF, MLX, SAFETENSORS)
FORMAT_TAGS = {GGUF: "gguf", MLX: "mlx", SAFETENSORS: "safetensors"}

_api = HfApi()


@dataclass
class ModelHit:
    id: str
    downloads: int
    likes: int
    formats: list[str]
    gated: bool
    pipeline: str


@dataclass
class RepoFile:
    path: str
    size: int
    sha256: str | None = None  # LFS files
    blob_id: str | None = None  # git blob sha1, for non-LFS files
    aux: bool = False  # extra file shared by variants, e.g. a vision projector


@dataclass
class Variant:
    format: str
    name: str
    files: list[RepoFile] = field(default_factory=list)
    full_precision: bool = False

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def weights_size(self) -> int:
        return sum(f.size for f in self.files if not f.aux)


@dataclass
class RepoDetail:
    id: str
    sha: str
    gated: bool
    license: str
    context_length: int | None
    variants: list[Variant]


def formats_from_tags(tags: list[str], library: str | None) -> list[str]:
    tags = set(tags or [])
    out = []
    if "gguf" in tags or library == "gguf":
        out.append(GGUF)
    if "mlx" in tags or library == "mlx":
        out.append(MLX)
    elif "safetensors" in tags:
        out.append(SAFETENSORS)
    return out


def search(query: str, fmt: str | None = None, limit: int = 50) -> list[ModelHit]:
    hits = _api.list_models(
        search=query or None,
        filter=FORMAT_TAGS[fmt] if fmt else None,
        sort="downloads",
        limit=limit,
        expand=["downloads", "likes", "tags", "library_name", "gated", "pipeline_tag"],
    )
    out = []
    for m in hits:
        formats = formats_from_tags(m.tags, m.library_name)
        if not formats:
            continue
        out.append(ModelHit(m.id, m.downloads or 0, m.likes or 0, formats, bool(m.gated), m.pipeline_tag or ""))
    return out


def fetch(repo_id: str) -> RepoDetail:
    info = _api.model_info(repo_id, files_metadata=True)
    files = [
        RepoFile(s.rfilename, s.size or 0, s.lfs.sha256 if s.lfs else None, s.blob_id)
        for s in info.siblings or []
    ]
    tags = info.tags or []
    is_mlx = "mlx" in tags or info.library_name == "mlx"
    variants = gguf_variants(files)
    if any(f.path.endswith(".safetensors") for f in files):
        dtype = ", ".join(sorted(info.safetensors.parameters)) if info.safetensors else ""
        variants.append(folder_variant(files, repo_id, MLX if is_mlx else SAFETENSORS, dtype))
    card = info.card_data or {}
    gguf = info.gguf or {}
    return RepoDetail(
        id=info.id,
        sha=info.sha,
        gated=bool(info.gated),
        license=str(card.get("license") or ""),
        context_length=gguf.get("context_length"),
        variants=variants,
    )


_SHARD = re.compile(r"-\d{5}-of-\d{5}$")
_QUANT = re.compile(
    r"[-_.]((?:UD-)?(?:I?Q\d[A-Z0-9_]*|B?F16|FP16|F32|MXFP4[A-Z0-9_]*|TQ\d_\d))$", re.IGNORECASE
)
_FULL_PRECISION = {"F16", "BF16", "FP16", "F32"}


def gguf_variants(files: list[RepoFile]) -> list[Variant]:
    groups: dict[str, list[RepoFile]] = {}
    projectors: list[RepoFile] = []
    for f in files:
        p = PurePosixPath(f.path)
        if p.suffix.lower() != ".gguf":
            continue
        base = p.name.lower()
        if base.startswith("mmproj"):
            projectors.append(f)
            continue
        if "imatrix" in base or base.startswith("mtp-"):
            continue
        key = str(p.parent / _SHARD.sub("", p.stem))
        groups.setdefault(key, []).append(f)

    names: dict[str, str] = {}
    for key in groups:
        m = _QUANT.search(PurePosixPath(key).name)
        names[key] = m.group(1).upper() if m else PurePosixPath(key).name
    taken = list(names.values())
    projector = _pick_projector(projectors)

    variants = []
    for key, members in groups.items():
        name = names[key] if taken.count(names[key]) == 1 else key
        quant = names[key].removeprefix("UD-")
        files_ = sorted(members, key=lambda f: f.path)
        if projector:
            files_.append(RepoFile(projector.path, projector.size, projector.sha256, projector.blob_id, aux=True))
        variants.append(Variant(GGUF, name, files_, full_precision=quant in _FULL_PRECISION))
    variants.sort(key=lambda v: v.weights_size)
    return variants


def _pick_projector(projectors: list[RepoFile]) -> RepoFile | None:
    for pref in ("f16", "bf16"):
        for f in projectors:
            if pref in PurePosixPath(f.path).stem.lower().split("-"):
                return f
    return projectors[0] if projectors else None


_SKIP_DIRS = {"original", "onnx", "coreml", "openvino", "metal", "flax_model", "tf_model"}
_SKIP_EXT = {".pth", ".pt", ".bin", ".gguf", ".onnx", ".msgpack", ".h5", ".ckpt", ".ot", ".tflite", ".mlmodel"}
_BITS = re.compile(r"(\d+)[-_]?bit|\b(bf16|fp16|fp8|mxfp4|nvfp4)\b", re.IGNORECASE)


def folder_variant(files: list[RepoFile], repo_id: str, fmt: str, dtype: str) -> Variant:
    """The repo as one download, minus duplicate weights in other formats."""
    sharded = any(re.search(r"model-\d+-of-\d+\.safetensors$", f.path) for f in files)
    picked = []
    for f in files:
        p = PurePosixPath(f.path)
        if p.name == ".gitattributes" or p.suffix.lower() in _SKIP_EXT:
            continue
        if any(part in _SKIP_DIRS or part.startswith(".") for part in p.parts[:-1]):
            continue
        if sharded and p.name.startswith("consolidated"):
            continue
        picked.append(f)

    m = _BITS.search(repo_id.split("/")[-1])
    if m:
        name = f"{m.group(1)}-bit" if m.group(1) else m.group(2).upper()
    else:
        name = dtype or "full"
    full = fmt == SAFETENSORS and not m and dtype.upper() in {"BF16", "F16", "F32"}
    return Variant(fmt, name, sorted(picked, key=lambda f: f.path), full_precision=full)
