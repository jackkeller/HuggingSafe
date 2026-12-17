"""Hardware profiles: what memory a machine can give a model."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

GB = 1024**3

APPLE = "apple"
GPU = "gpu"
CPU = "cpu"
KINDS = (APPLE, GPU, CPU)
KIND_LABELS = {APPLE: "Apple Silicon", GPU: "Dedicated GPU (NVIDIA, AMD, Intel)", CPU: "CPU only"}
LEGACY_KINDS = {"nvidia": GPU}


@dataclass
class Profile:
    name: str
    kind: str
    ram_gb: float
    # Apple: memory the GPU may wire (0 = macOS default). GPU: total VRAM across GPUs.
    gpu_gb: float = 0.0
    detail: str = ""
    detected: bool = False

    @property
    def model_memory_gb(self) -> float:
        """Memory a fully GPU-resident model may use."""
        if self.kind == APPLE:
            return self.gpu_gb or apple_default_gpu_limit(self.ram_gb)
        if self.kind == GPU:
            return self.gpu_gb
        return self.ram_gb * 0.75

    def summary(self) -> str:
        if self.kind == APPLE:
            mem = f"{self.ram_gb:.0f} GB unified, ~{self.model_memory_gb:.0f} GB usable by GPU"
        elif self.kind == GPU:
            mem = f"{self.gpu_gb:.0f} GB VRAM + {self.ram_gb:.0f} GB RAM"
        else:
            mem = f"{self.ram_gb:.0f} GB RAM, rated as CPU only"
        head = self.detail or KIND_LABELS[self.kind]
        return f"{head} · {mem}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("detected")
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Profile:
        kind = LEGACY_KINDS.get(d.get("kind"), d.get("kind"))
        return cls(
            name=d["name"],
            kind=kind if kind in KINDS else CPU,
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


DRM = Path("/sys/class/drm")
VENDORS = {"0x1002": "AMD", "0x8086": "Intel", "0x10de": "NVIDIA"}
# AMD APUs report their BIOS carve-out as VRAM, usually well under this; such machines are rated as CPU only.
MIN_VRAM_GB = 2.0


@dataclass
class DrmGpu:
    vendor: str
    vram_gb: float | None  # None: the driver doesn't publish it


def _drm_gpus(root: Path = DRM) -> list[DrmGpu]:
    """Graphics cards the Linux kernel lists, read from sysfs so no vendor tools are needed."""
    gpus = []
    for card in sorted(root.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue  # connectors such as card0-HDMI-A-1
        device = card / "device"
        vendor = VENDORS.get(_read(device / "vendor"))
        if vendor == "AMD":
            vram = int(_read(device / "mem_info_vram_total") or 0) / GB
            if vram >= MIN_VRAM_GB:
                gpus.append(DrmGpu(vendor, round(vram, 1)))
        elif vendor == "Intel":
            # Intel's integrated graphics is always PCI device 00:02.0; anything else is a discrete Arc card.
            # Neither the xe nor the i915 driver publishes its VRAM size in sysfs.
            if not device.resolve().name.endswith(":00:02.0"):
                gpus.append(DrmGpu(vendor, None))
        elif vendor == "NVIDIA":
            gpus.append(DrmGpu(vendor, None))  # sized through nvidia-smi instead
    return gpus


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _linux_cpu_name() -> str:
    for line in _read(Path("/proc/cpuinfo")).splitlines():
        if line.startswith("model name"):
            return " ".join(line.partition(":")[2].split())
    return ""


def _linux_profile(ram_gb: float) -> Profile:
    nvidia = _nvidia_gpus()
    if nvidia:
        names = ", ".join(sorted({n for n, _ in nvidia}))
        detail = f"{len(nvidia)}× {names}" if len(nvidia) > 1 else names
        return Profile("This machine", GPU, ram_gb, round(sum(v for _, v in nvidia), 1), detail, True)

    drm = _drm_gpus()
    amd = [g for g in drm if g.vendor == "AMD"]
    if amd:
        detail = f"{len(amd)}× AMD GPU" if len(amd) > 1 else "AMD GPU"
        return Profile("This machine", GPU, ram_gb, round(sum(g.vram_gb for g in amd), 1), detail, True)

    cpu = _linux_cpu_name() or platform.machine() or "CPU"
    unsized = sorted({g.vendor for g in drm})
    if unsized:
        how = "install nvidia-smi" if unsized == ["NVIDIA"] else "add a profile with its VRAM (p)"
        cpu = f"{' and '.join(unsized)} GPU found, but its memory can't be read: {how}. {cpu}"
    return Profile("This machine", CPU, ram_gb, detail=cpu, detected=True)


def detect() -> Profile:
    system = platform.system()
    if system == "Darwin":
        ram_gb = int(_sysctl("hw.memsize") or 0) / GB
        if platform.machine() == "arm64":
            wired_mb = int(_sysctl("iogpu.wired_limit_mb") or 0)
            chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
            return Profile("This machine", APPLE, round(ram_gb, 1), wired_mb / 1024, chip, detected=True)
        return Profile("This machine", CPU, round(ram_gb, 1), detail="Intel Mac", detected=True)

    if system == "Linux":
        return _linux_profile(round(_linux_ram_gb(), 1))

    ram_gb = round(_windows_ram_gb(), 1)
    gpus = _nvidia_gpus()
    if gpus:
        names = ", ".join(sorted({n for n, _ in gpus}))
        detail = f"{len(gpus)}× {names}" if len(gpus) > 1 else names
        return Profile("This machine", GPU, ram_gb, round(sum(v for _, v in gpus), 1), detail, True)
    return Profile("This machine", CPU, ram_gb, detail=platform.processor() or "CPU", detected=True)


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
