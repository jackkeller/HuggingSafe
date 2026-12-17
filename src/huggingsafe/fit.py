"""Will a variant run on a hardware profile?"""

from __future__ import annotations

from dataclasses import dataclass

from .hardware import APPLE, CPU, GB, NVIDIA, Profile
from .hub import GGUF, MLX, SAFETENSORS, Variant

FITS = "fits"
TIGHT = "tight"
OFFLOAD = "offload"
NO = "no"
INCOMPATIBLE = "incompatible"

# Weights plus KV cache for a few thousand tokens of context and runtime buffers.
OVERHEAD_RATIO = 0.08
OVERHEAD_GB = 1.5


@dataclass
class Fit:
    status: str
    need_gb: float
    note: str


def need_gb(v: Variant) -> float:
    return v.size / GB * (1 + OVERHEAD_RATIO) + OVERHEAD_GB


def assess(v: Variant, p: Profile) -> Fit:
    need = need_gb(v)
    room = p.model_memory_gb

    if v.format == MLX and p.kind != APPLE:
        return Fit(INCOMPATIBLE, need, "MLX runs only on Apple Silicon")

    if p.kind == APPLE:
        if need <= room:
            return Fit(FITS, need, "Fits in GPU memory")
        if need <= p.ram_gb * 0.9:
            mb = int(min(need + 2, p.ram_gb * 0.9) * 1024)
            return Fit(TIGHT, need, f"Over the default GPU limit; raise it: sudo sysctl iogpu.wired_limit_mb={mb}")
        return Fit(NO, need, "Needs more memory than this machine has")

    if p.kind == NVIDIA:
        if need <= room:
            return Fit(FITS, need, "Fits in VRAM")
        if v.format == GGUF and need <= room + p.ram_gb * 0.7:
            return Fit(OFFLOAD, need, "Runs with some layers on the CPU (slower)")
        if v.format == SAFETENSORS:
            return Fit(NO, need, "Needs more VRAM than this machine has")
        return Fit(NO, need, "Needs more memory than this machine has")

    if p.kind == CPU:
        if need <= room:
            return Fit(OFFLOAD, need, "Runs on CPU only (slow)")
        return Fit(NO, need, "Needs more RAM than this machine has")

    return Fit(NO, need, "Unknown hardware")


def recommend(variants: list[Variant], p: Profile) -> Variant | None:
    """Largest variant that fits outright, skipping full precision unless nothing quantized fits.

    When nothing fits outright, the common Q4_K_M middle ground, else the smallest that runs at all.
    """
    fitting = [v for v in variants if assess(v, p).status == FITS]
    if fitting:
        pool = [v for v in fitting if not v.full_precision] or fitting
        return max(pool, key=lambda v: v.size)
    runnable = [v for v in variants if assess(v, p).status in (TIGHT, OFFLOAD)]
    for v in runnable:
        if v.name.removeprefix("UD-") == "Q4_K_M":
            return v
    return min(runnable, key=lambda v: v.size) if runnable else None
