"""Hardware profiles: what memory a machine can give a model."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass

GB = 1024**3

APPLE = "apple"
NVIDIA = "nvidia"
CPU = "cpu"
KINDS = (APPLE, NVIDIA, CPU)
KIND_LABELS = {APPLE: "Apple Silicon", NVIDIA: "NVIDIA GPU", CPU: "CPU only"}


@dataclass
class Profile:
    name: str
    kind: str
    ram_gb: float
    # Apple: memory the GPU may wire (0 = macOS default). NVIDIA: total VRAM across GPUs.
    gpu_gb: float = 0.0
    detail: str = ""
    detected: bool = False

    @property
    def model_memory_gb(self) -> float:
        """Memory a fully GPU-resident model may use."""
        if self.kind == APPLE:
            return self.gpu_gb or apple_default_gpu_limit(self.ram_gb)
        if self.kind == NVIDIA:
            return self.gpu_gb
        return self.ram_gb * 0.75

    def summary(self) -> str:
        if self.kind == APPLE:
            mem = f"{self.ram_gb:.0f} GB unified, ~{self.model_memory_gb:.0f} GB usable by GPU"
        elif self.kind == NVIDIA:
            mem = f"{self.gpu_gb:.0f} GB VRAM + {self.ram_gb:.0f} GB RAM"
        else:
            mem = f"{self.ram_gb:.0f} GB RAM, no GPU"
        head = self.detail or KIND_LABELS[self.kind]
        return f"{head} · {mem}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("detected")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Profile:
        return cls(
            name=d["name"],
            kind=d["kind"] if d.get("kind") in KINDS else CPU,
            ram_gb=float(d.get("ram_gb", 0)),
            gpu_gb=float(d.get("gpu_gb", 0)),
            detail=d.get("detail", ""),
        )


def apple_default_gpu_limit(ram_gb: float) -> float:
    # macOS lets Metal wire about 2/3 of memory on <=36 GB machines and 3/4 above.
    return ram_gb * (2 / 3 if ram_gb <= 36 else 0.75)


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _sysctl(key: str) -> str:
    return _run("sysctl", "-n", key)


def _linux_ram_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return 0.0


def _nvidia_gpus() -> list[tuple[str, float]]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
    gpus = []
    for line in out.splitlines():
        name, _, mib = line.rpartition(",")
        try:
            gpus.append((name.strip(), float(mib) / 1024))
        except ValueError:
            continue
    return gpus


def detect() -> Profile:
    system = platform.system()
    if system == "Darwin":
        ram_gb = int(_sysctl("hw.memsize") or 0) / GB
        if platform.machine() == "arm64":
            wired_mb = int(_sysctl("iogpu.wired_limit_mb") or 0)
            chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
            return Profile("This machine", APPLE, round(ram_gb, 1), wired_mb / 1024, chip, detected=True)
        return Profile("This machine", CPU, round(ram_gb, 1), detail="Intel Mac", detected=True)

    ram_gb = _linux_ram_gb() if system == "Linux" else _windows_ram_gb()
    gpus = _nvidia_gpus()
    if gpus:
        names = ", ".join(sorted({n for n, _ in gpus}))
        detail = f"{len(gpus)}× {names}" if len(gpus) > 1 else names
        return Profile("This machine", NVIDIA, round(ram_gb, 1), round(sum(v for _, v in gpus), 1), detail, True)
    return Profile("This machine", CPU, round(ram_gb, 1), detail=platform.processor() or "CPU", detected=True)


def _windows_ram_gb() -> float:
    if os.name != "nt":
        return 0.0
    import ctypes

    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong)
            for n in ("total", "avail", "totalPage", "availPage", "totalVirt", "availVirt", "availExt")
        ]

    st = MemStatus()
    st.dwLength = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.total / GB
