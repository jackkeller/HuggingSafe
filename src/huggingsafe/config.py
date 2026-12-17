"""Saved hardware profiles and download destinations."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .hardware import Profile


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "huggingsafe" / "config.json"


MOUNT_ROOTS = (Path("/Volumes"), Path("/run/media"), Path("/media"), Path("/mnt"))


@dataclass
class Destination:
    name: str
    path: str

    @property
    def available(self) -> bool:
        path = Path(self.path).expanduser()
        return path.is_dir() and share_mounted(path)


def share_mounted(path: Path) -> bool:
    """False for a folder under a mount root, like /mnt/nas, that sits on the root filesystem.

    Linux keeps a mount point as an empty local folder while the share is unmounted, so existing is not enough.
    """
    path = path.resolve()
    root = next((r for r in MOUNT_ROOTS if path.is_relative_to(r) and path != r), None)
    if root is None:
        return True
    mount = path
    while not os.path.ismount(mount):
        mount = mount.parent
    return mount.is_relative_to(root) and mount != root


@dataclass
class Config:
    profiles: list[Profile] = field(default_factory=list)
    destinations: list[Destination] = field(default_factory=list)
    default_destination: str = ""
    ollama_host: str = ""  # blank: $OLLAMA_HOST, else this machine

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        path = path or config_path()
        try:
            raw = json.loads(path.read_text())
        except FileNotFoundError:
            raw = {}
        cfg = cls(
            profiles=[Profile.from_dict(p) for p in raw.get("profiles", [])],
            destinations=[Destination(d["name"], d["path"]) for d in raw.get("destinations", [])],
            default_destination=raw.get("default_destination", ""),
            ollama_host=raw.get("ollama_host", ""),
        )
        if not cfg.destinations:
            cfg.destinations.append(Destination("Local", str(Path.home() / "Models")))
            cfg.default_destination = "Local"
        return cfg

    def save(self, path: Path | None = None) -> None:
        path = path or config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "profiles": [p.to_dict() for p in self.profiles],
            "destinations": [{"name": d.name, "path": d.path} for d in self.destinations],
            "default_destination": self.default_destination,
            "ollama_host": self.ollama_host,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(path)
