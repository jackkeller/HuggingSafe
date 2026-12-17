from functools import partial

import pytest

from huggingsafe import hardware
from huggingsafe.hardware import CPU, GB, GPU, Profile


def card(root, n, vendor, pci, vram_bytes=None, connectors=()):
    """A /sys/class/drm/cardN entry whose `device` links to its PCI device, as the kernel lays it out."""
    dev = root / "devices" / "pci0000:00" / pci
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "vendor").write_text(vendor + "\n")
    if vram_bytes is not None:
        (dev / "mem_info_vram_total").write_text(f"{vram_bytes}\n")
    entry = root / "class" / "drm" / f"card{n}"
    entry.mkdir(parents=True)
    (entry / "device").symlink_to(dev)
    for c in connectors:
        (root / "class" / "drm" / f"card{n}-{c}").mkdir()


@pytest.fixture
def linux(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "_nvidia_gpus", lambda: [])
    monkeypatch.setattr(hardware, "_linux_cpu_name", lambda: "AMD Ryzen 9 7950X")
    monkeypatch.setattr(hardware, "_drm_gpus", partial(hardware._drm_gpus, root=tmp_path / "class" / "drm"))
    (tmp_path / "class" / "drm").mkdir(parents=True)
    return tmp_path


def test_amd_discrete_gpu(linux):
    card(linux, 0, "0x1002", "0000:03:00.0", 24 * GB, connectors=("DP-1", "HDMI-A-1"))
    p = hardware._linux_profile(64)
    assert (p.kind, p.gpu_gb, p.detail) == (GPU, 24.0, "AMD GPU")
    assert p.model_memory_gb == 24


def test_two_amd_gpus_add_up(linux):
    card(linux, 0, "0x1002", "0000:03:00.0", 24 * GB)
    card(linux, 1, "0x1002", "0000:04:00.0", 16 * GB)
    p = hardware._linux_profile(64)
    assert (p.gpu_gb, p.detail) == (40.0, "2× AMD GPU")


def test_amd_apu_small_carve_out_is_cpu_only(linux):
    card(linux, 0, "0x1002", "0000:c4:00.0", 512 * 1024**2)
    p = hardware._linux_profile(32)
    assert (p.kind, p.detail) == (CPU, "AMD Ryzen 9 7950X")


def test_intel_integrated_graphics_ignored(linux):
    card(linux, 0, "0x8086", "0000:00:02.0")
    assert hardware._linux_profile(32).detail == "AMD Ryzen 9 7950X"


def test_intel_arc_found_but_unsized(linux):
    card(linux, 0, "0x8086", "0000:00:02.0")
    card(linux, 1, "0x8086", "0000:03:00.0")
    p = hardware._linux_profile(32)
    assert p.kind == CPU
    assert p.detail.startswith("Intel GPU found, but its memory can't be read: add a profile with its VRAM (p)")


def test_nvidia_without_nvidia_smi(linux):
    card(linux, 0, "0x10de", "0000:01:00.0")
    assert "NVIDIA GPU found, but its memory can't be read: install nvidia-smi" in hardware._linux_profile(32).detail


def test_nvidia_smi_wins(linux, monkeypatch):
    card(linux, 0, "0x1002", "0000:03:00.0", 24 * GB)
    monkeypatch.setattr(hardware, "_nvidia_gpus", lambda: [("NVIDIA RTX 6000", 48.0)])
    p = hardware._linux_profile(128)
    assert (p.kind, p.gpu_gb, p.detail) == (GPU, 48.0, "NVIDIA RTX 6000")


def test_saved_nvidia_profiles_still_load():
    p = Profile.from_dict({"name": "rig", "kind": "nvidia", "ram_gb": 64, "gpu_gb": 24})
    assert p.kind == GPU and p.model_memory_gb == 24


def test_cpu_name_from_proc_cpuinfo(monkeypatch):
    cpuinfo = "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\n"
    monkeypatch.setattr(hardware, "_read", lambda path: cpuinfo)
    assert hardware._linux_cpu_name() == "AMD Ryzen 9 7950X 16-Core Processor"
    monkeypatch.setattr(hardware, "_read", lambda path: "processor\t: 0\nBogoMIPS\t: 48.00\n")  # arm64 has no model name
    assert hardware._linux_cpu_name() == ""
