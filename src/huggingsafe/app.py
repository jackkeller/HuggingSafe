"""Full-screen terminal UI."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from huggingface_hub import get_token
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, DataTable, Footer, Header, Input, Select, Static

from . import download, fit, hardware, hub, ollama
from .config import Config, Destination
from .hardware import GB, Profile

ALL = "all"
FIT_STYLE = {
    fit.FITS: ("✓ fits", "green"),
    fit.TIGHT: ("~ tight", "yellow"),
    fit.OFFLOAD: ("◐ partial", "yellow"),
    fit.NO: ("✗ too big", "red"),
    fit.INCOMPATIBLE: ("— n/a", "dim"),
}


def gb(n_bytes: int) -> str:
    for div, unit in ((GB, "GB"), (1024**2, "MB")):
        if n_bytes >= div:
            return f"{n_bytes / div:.1f} {unit}" if unit == "GB" else f"{n_bytes / div:.0f} {unit}"
    return f"{max(n_bytes, 1) / 1024:.0f} KB"


def short_count(n: int) -> str:
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= div:
            return f"{n / div:.1f}{suffix}"
    return str(n)


def in_library(dest: Destination, repo: str) -> set[str]:
    try:
        manifest = json.loads((Path(dest.path).expanduser() / repo / download.MANIFEST).read_text())
    except (OSError, json.JSONDecodeError):
        return set()
    return set(manifest.get("variants", {}))


class ConfirmDownload(ModalScreen[tuple[bool, str]]):
    """Dismisses with (confirmed, Ollama model name or "")."""

    def __init__(
        self,
        repo: hub.RepoDetail,
        variant: hub.Variant,
        verdict: fit.Fit,
        profile: Profile,
        dest: Destination,
        ollama_host: str,
        ollama_version: str | None,
    ):
        super().__init__()
        self.repo, self.variant, self.verdict, self.profile, self.dest = repo, variant, verdict, profile, dest
        self.ollama_host, self.ollama_version = ollama_host, ollama_version

    def compose(self) -> ComposeResult:
        v = self.variant
        label, style = FIT_STYLE[self.verdict.status]
        target = Path(self.dest.path).expanduser() / self.repo.id
        files = Table.grid(padding=(0, 2))
        for f in v.files[:12]:
            files.add_row(Text(f.path + (" (vision projector)" if f.aux else ""), overflow="ellipsis"), gb(f.size))
        if len(v.files) > 12:
            files.add_row(f"… and {len(v.files) - 12} more files", "")

        with Vertical(id="dialog"):
            yield Static(f"[b]Download {self.repo.id}[/b] · {v.format} {v.name}")
            yield Static(files, id="files")
            yield Static(f"Total [b]{gb(v.size)}[/b] into {target}")
            yield Static(Text.assemble((label, style), f"  on {self.profile.name}: {self.verdict.note}"))
            if self.repo.gated and not get_token():
                yield Static("[yellow]Gated model: accept its license on huggingface.co and run `hf auth login` first.[/]")
            if not self.dest.available:
                yield Static(f"[red]{self.dest.path} is not available. Is the NAS mounted?[/]")
            if v.format in ollama.IMPORTABLE:
                yield from self._ollama_fields()
            with Horizontal(id="buttons"):
                yield Button("Download", variant="primary", id="ok", disabled=not self.dest.available)
                yield Button("Cancel", id="cancel")

    def _ollama_fields(self) -> ComposeResult:
        reachable = self.ollama_version is not None
        with Horizontal(id="ollama-row"):
            yield Checkbox("Add to Ollama as", value=reachable, disabled=not reachable, id="to-ollama")
            yield Input(ollama.suggested_name(self.repo.id, self.variant), id="ollama-name", disabled=not reachable)
        if not reachable:
            yield Static(f"[dim]Ollama isn't reachable at {self.ollama_host}. Start it, or set its address with [b]o[/b].[/]")
            return
        note = f"[dim]Ollama {self.ollama_version} at {self.ollama_host} keeps its own copy ({gb(ollama.import_size(self.variant))}) in its model store.[/]"
        if self.variant.format == hub.SAFETENSORS:
            note += "\n[yellow]Ollama runs safetensors models only for some architectures; a GGUF version is the safer choice.[/]"
        yield Static(note)

    @on(Checkbox.Changed, "#to-ollama")
    def _toggle_ollama(self, event: Checkbox.Changed) -> None:
        self.query_one("#ollama-name", Input).disabled = not event.value

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "ok":
            self.dismiss((False, ""))
            return
        name = ""
        boxes = self.query("#to-ollama").results(Checkbox)
        if any(b.value for b in boxes):
            name = self.query_one("#ollama-name", Input).value.strip()
            if not ollama.valid_name(name):
                self.notify("Ollama model names use letters, digits, - _ . and an optional :tag.", severity="error")
                return
        self.dismiss((True, name))

    def key_escape(self) -> None:
        self.dismiss((False, ""))


class ProfilesScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Close"), Binding("delete,backspace", "remove", "Delete")]

    def __init__(self, cfg: Config, detected: Profile):
        super().__init__()
        self.cfg, self.detected = cfg, detected

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("[b]Hardware profiles[/b]  Check models against other machines, e.g. a GPU server that reads from the NAS.")
            yield DataTable(id="list", cursor_type="row")
            with Grid(id="form"):
                yield Input(placeholder="Name, e.g. GPU server", id="name")
                yield Select([(hardware.KIND_LABELS[k], k) for k in hardware.KINDS], value=hardware.NVIDIA, allow_blank=False, id="kind")
                yield Input(placeholder="System RAM (GB)", id="ram", type="number")
                yield Input(placeholder="VRAM, all GPUs (GB)", id="gpu", type="number")
            with Horizontal(id="buttons"):
                yield Button("Add profile", variant="primary", id="add")
                yield Button("Delete selected", id="delete")
                yield Button("Close", id="close")

    def on_mount(self) -> None:
        t = self.query_one("#list", DataTable)
        t.add_columns("Name", "Hardware", "Model memory")
        self._fill()

    def _fill(self) -> None:
        t = self.query_one("#list", DataTable)
        t.clear()
        for p in [self.detected, *self.cfg.profiles]:
            t.add_row(p.name + (" (detected)" if p.detected else ""), p.summary(), f"{p.model_memory_gb:.0f} GB", key=p.name)

    @on(Select.Changed, "#kind")
    def _kind(self, event: Select.Changed) -> None:
        gpu = self.query_one("#gpu", Input)
        gpu.display = event.value != hardware.CPU
        gpu.placeholder = "GPU memory limit (GB, blank = macOS default)" if event.value == hardware.APPLE else "VRAM, all GPUs (GB)"
        self.query_one("#ram", Input).placeholder = "Unified memory (GB)" if event.value == hardware.APPLE else "System RAM (GB)"

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "add":
            self._add()
        elif event.button.id == "delete":
            self.action_remove()
        else:
            self.dismiss()

    def _add(self) -> None:
        name = self.query_one("#name", Input).value.strip()
        kind = self.query_one("#kind", Select).value
        try:
            ram = float(self.query_one("#ram", Input).value or 0)
            gpu = float(self.query_one("#gpu", Input).value or 0) if kind != hardware.CPU else 0.0
        except ValueError:
            ram = gpu = 0
        taken = {p.name for p in self.cfg.profiles} | {self.detected.name}
        if not name or name in taken:
            self.notify("Give the profile a new, unique name.", severity="error")
            return
        if ram <= 0 or (kind == hardware.NVIDIA and gpu <= 0):
            self.notify("Enter the machine's memory in GB.", severity="error")
            return
        self.cfg.profiles.append(Profile(name, kind, ram, gpu))
        self.cfg.save()
        for field_id in ("#name", "#ram", "#gpu"):
            self.query_one(field_id, Input).value = ""
        self._fill()

    def action_remove(self) -> None:
        t = self.query_one("#list", DataTable)
        if not t.row_count:
            return
        key = t.coordinate_to_cell_key(t.cursor_coordinate).row_key.value
        if key == self.detected.name:
            self.notify("The detected machine can't be deleted.", severity="warning")
            return
        self.cfg.profiles = [p for p in self.cfg.profiles if p.name != key]
        self.cfg.save()
        self._fill()


class DestinationsScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape", "dismiss", "Close"), Binding("delete,backspace", "remove", "Delete")]

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("[b]Download destinations[/b]  A NAS share counts once it's mounted, e.g. /Volumes/models.")
            yield DataTable(id="list", cursor_type="row")
            with Horizontal(id="form"):
                yield Input(placeholder="Name, e.g. NAS", id="name")
                yield Input(placeholder="Folder path", id="path")
            with Horizontal(id="buttons"):
                yield Button("Add", variant="primary", id="add")
                yield Button("Make default", id="default")
                yield Button("Delete selected", id="delete")
                yield Button("Close", id="close")
            yield Static(
                "[b]Ollama server[/b]  Where “Add to Ollama” sends models; another machine works too, e.g. gpu-box:11434."
                " Blank uses $OLLAMA_HOST, else this machine.",
                id="ollama-heading",
            )
            with Horizontal(id="ollama-form"):
                yield Input(self.cfg.ollama_host, placeholder=ollama.host_url(), id="ollama-host")
                yield Button("Save", id="save-ollama")

    def on_mount(self) -> None:
        t = self.query_one("#list", DataTable)
        t.add_columns("", "Name", "Path", "Status", "Free")
        self._fill()

    def _fill(self) -> None:
        t = self.query_one("#list", DataTable)
        t.clear()
        for d in self.cfg.destinations:
            status, free = Text("not mounted", "red"), ""
            if d.available:
                status, free = Text("ready", "green"), gb(shutil.disk_usage(Path(d.path).expanduser()).free)
            star = "★" if d.name == self.cfg.default_destination else ""
            t.add_row(star, d.name, d.path, status, free, key=d.name)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        match event.button.id:
            case "add":
                self._add()
            case "default":
                if key := self._selected():
                    self.cfg.default_destination = key
                    self.cfg.save()
                    self._fill()
            case "delete":
                self.action_remove()
            case "save-ollama":
                self.cfg.ollama_host = self.query_one("#ollama-host", Input).value.strip()
                self.cfg.save()
                self.notify(f"Ollama server: {ollama.host_url(self.cfg.ollama_host)}")
            case _:
                self.dismiss()

    def _selected(self) -> str | None:
        t = self.query_one("#list", DataTable)
        return t.coordinate_to_cell_key(t.cursor_coordinate).row_key.value if t.row_count else None

    def _add(self) -> None:
        name = self.query_one("#name", Input).value.strip()
        raw = self.query_one("#path", Input).value.strip()
        if not name or not raw or name in {d.name for d in self.cfg.destinations}:
            self.notify("Give the destination a unique name and a path.", severity="error")
            return
        path = Path(raw).expanduser()
        # Creating a folder directly under a mount root would write to the local disk when the share is down.
        if not path.exists() and path.parent.is_dir() and str(path.parent) not in ("/Volumes", "/mnt", "/media"):
            path.mkdir()
        self.cfg.destinations.append(Destination(name, str(path)))
        if not self.cfg.default_destination:
            self.cfg.default_destination = name
        self.cfg.save()
        self.query_one("#name", Input).value = self.query_one("#path", Input).value = ""
        self._fill()

    def action_remove(self) -> None:
        key = self._selected()
        if key is None or len(self.cfg.destinations) == 1:
            self.notify("Keep at least one destination.", severity="warning")
            return
        self.cfg.destinations = [d for d in self.cfg.destinations if d.name != key]
        if self.cfg.default_destination == key:
            self.cfg.default_destination = self.cfg.destinations[0].name
        self.cfg.save()
        self._fill()


class HuggingSafe(App):
    TITLE = "HuggingSafe"
    SUB_TITLE = "open-weight model downloader"
    CSS_PATH = "app.tcss"
    BINDINGS = [
        Binding("slash", "focus_search", "Search"),
        Binding("p", "profiles", "Profiles"),
        Binding("o", "destinations", "Destinations"),
        Binding("x", "cancel_download", "Cancel download"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, cfg: Config | None = None, detected: Profile | None = None):
        super().__init__()
        self.cfg = cfg or Config.load()
        self.detected = detected or hardware.detect()
        self.manager = download.Manager()
        self.repo: hub.RepoDetail | None = None
        self.variants: list[hub.Variant] = []
        self._announced: set[int] = set()
        self.ollama_version: str | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="bar"):
            yield Input(placeholder="Search models, e.g. qwen, llama 8b, gemma…", id="search")
            yield Select([("All formats", ALL)] + [(f, f) for f in hub.FORMATS], value=ALL, allow_blank=False, id="format")
            yield Select(self._profile_options(), value=self.detected.name, allow_blank=False, id="profile")
            yield Select(self._dest_options(), value=self._default_dest(), allow_blank=False, id="dest")
        yield Static(id="status")
        with Horizontal(id="main"):
            yield DataTable(id="results", cursor_type="row")
            with Vertical(id="detail"):
                yield Static("Search for a model, then pick it to see which versions fit.", id="repo-info")
                yield DataTable(id="variants", cursor_type="row")
                yield Static(id="variant-note")
        yield Static(id="downloads")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#results", DataTable).add_columns("Downloads", "♥", "Formats", "Model")
        self.query_one("#variants", DataTable).add_columns("", "Fit", "Version", "Format", "Size", "Needs")
        self._render_status()
        self._check_ollama()
        self.query_one("#search", Input).focus()
        self.set_interval(0.5, self._render_downloads)

    # -- selectors -------------------------------------------------------------------------------

    def _profiles(self) -> list[Profile]:
        return [self.detected, *self.cfg.profiles]

    @property
    def profile(self) -> Profile:
        name = self.query_one("#profile", Select).value
        return next((p for p in self._profiles() if p.name == name), self.detected)

    @property
    def dest(self) -> Destination:
        name = self.query_one("#dest", Select).value
        return next((d for d in self.cfg.destinations if d.name == name), self.cfg.destinations[0])

    @property
    def fmt(self) -> str | None:
        v = self.query_one("#format", Select).value
        return None if v == ALL else v

    def _profile_options(self) -> list[tuple[str, str]]:
        return [(p.name, p.name) for p in self._profiles()]

    def _dest_options(self) -> list[tuple[str, str]]:
        return [(f"→ {d.name}", d.name) for d in self.cfg.destinations]

    def _default_dest(self) -> str:
        names = [d.name for d in self.cfg.destinations]
        return self.cfg.default_destination if self.cfg.default_destination in names else names[0]

    def _refresh_selects(self) -> None:
        profile_sel = self.query_one("#profile", Select)
        current = profile_sel.value if profile_sel.value in {p.name for p in self._profiles()} else self.detected.name
        profile_sel.set_options(self._profile_options())
        profile_sel.value = current

        dest_sel = self.query_one("#dest", Select)
        current = dest_sel.value if dest_sel.value in {d.name for d in self.cfg.destinations} else self._default_dest()
        dest_sel.set_options(self._dest_options())
        dest_sel.value = current
        self._render_status()

    @property
    def ollama_host(self) -> str:
        return ollama.host_url(self.cfg.ollama_host)

    @work(thread=True, exclusive=True, group="ollama")
    def _check_ollama(self) -> None:
        found = ollama.version(self.ollama_host)
        self.call_from_thread(setattr, self, "ollama_version", found)
        self.call_from_thread(self._render_status)

    def _render_status(self) -> None:
        d = self.dest
        where = Text(d.path, "green" if d.available else "red")
        if not d.available:
            where.append(" (not available)")
        hf = Text("HF: logged in", "green") if get_token() else Text("HF: not logged in", "dim")
        if self.ollama_version:
            olla = Text(f"Ollama {self.ollama_version}", "green")
        else:
            olla = Text("Ollama: not found", "dim")
        self.query_one("#status", Static).update(Text.assemble(self.profile.summary(), "   →  ", where, "   ", hf, "   ", olla))

    @on(Select.Changed, "#profile")
    @on(Select.Changed, "#dest")
    def _selector_changed(self) -> None:
        self._render_status()
        self._render_variants()

    @on(Select.Changed, "#format")
    def _format_changed(self) -> None:
        if self.query_one("#search", Input).value.strip():
            self._search()
        self._render_variants()

    # -- search and detail -----------------------------------------------------------------------

    @on(Input.Submitted, "#search")
    def _search(self) -> None:
        self.query_one("#results", DataTable).loading = True
        self._do_search(self.query_one("#search", Input).value.strip(), self.fmt)

    @work(thread=True, exclusive=True, group="search")
    def _do_search(self, query: str, fmt: str | None) -> None:
        try:
            hits = hub.search(query, fmt)
        except Exception as e:
            self.call_from_thread(self.notify, f"Search failed: {e}", severity="error")
            hits = []
        self.call_from_thread(self._show_results, hits)

    def _show_results(self, hits: list[hub.ModelHit]) -> None:
        t = self.query_one("#results", DataTable)
        t.loading = False
        t.clear()
        for h in hits:
            name = Text(h.id)
            if h.gated:
                name.append(" 🔒")
            t.add_row(short_count(h.downloads), short_count(h.likes), "+".join(h.formats), name, key=h.id)
        if hits:
            t.focus()
        else:
            self.notify("No models found.")

    @on(DataTable.RowHighlighted, "#results")
    def _model_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self.query_one("#variants", DataTable).loading = True
        self._load_repo(event.row_key.value)

    @on(DataTable.RowSelected, "#results")
    def _model_selected(self) -> None:
        self.query_one("#variants", DataTable).focus()

    @work(thread=True, exclusive=True, group="detail")
    def _load_repo(self, repo_id: str) -> None:
        time.sleep(0.25)  # let fast cursor movement settle before hitting the API
        try:
            detail = hub.fetch(repo_id)
        except Exception as e:
            self.call_from_thread(self.notify, f"Couldn't load {repo_id}: {e}", severity="error")
            detail = None
        self.call_from_thread(self._show_repo, detail)

    def _show_repo(self, detail: hub.RepoDetail | None) -> None:
        self.repo = detail
        self.query_one("#variants", DataTable).loading = False
        self._render_variants()

    def _render_variants(self) -> None:
        t = self.query_one("#variants", DataTable)
        info = self.query_one("#repo-info", Static)
        t.clear()
        self.variants = []
        if not self.repo:
            return
        r = self.repo
        bits = [f"[b]{r.id}[/b]"]
        if r.license:
            bits.append(f"license: {r.license}")
        if r.context_length:
            bits.append(f"context: {r.context_length:,}")
        if r.gated:
            bits.append("[yellow]🔒 gated[/]")
        info.update("  ·  ".join(bits))

        p = self.profile
        self.variants = [v for v in r.variants if not self.fmt or v.format == self.fmt]
        best = fit.recommend(self.variants, p)
        have = in_library(self.dest, r.id)
        for i, v in enumerate(self.variants):
            verdict = fit.assess(v, p)
            label, style = FIT_STYLE[verdict.status]
            mark = "★" if v is best else ""
            if v.name in have:
                mark += "✔"
            t.add_row(mark, Text(label, style), v.name, v.format, gb(v.size), f"~{verdict.need_gb:.0f} GB", key=str(i))
        if best:
            t.move_cursor(row=self.variants.index(best))
        if not self.variants:
            self.query_one("#variant-note", Static).update("No downloadable weights in this format.")

    @on(DataTable.RowHighlighted, "#variants")
    def _variant_highlighted(self, event: DataTable.RowHighlighted) -> None:
        v = self.variants[int(event.row_key.value)]
        verdict = fit.assess(v, self.profile)
        label, style = FIT_STYLE[verdict.status]
        note = Text.assemble((label, style), f"  {verdict.note}.  {len(v.files)} file(s), {gb(v.size)}.")
        if v is fit.recommend(self.variants, self.profile):
            note.append("  ★ Recommended for this hardware.", "bold")
        if self.repo and v.name in in_library(self.dest, self.repo.id):
            note.append("  ✔ Already in this destination.", "green")
        note.append("  Press Enter to download.", "dim")
        self.query_one("#variant-note", Static).update(note)

    @on(DataTable.RowSelected, "#variants")
    def _variant_selected(self, event: DataTable.RowSelected) -> None:
        if not self.repo:
            return
        v = self.variants[int(event.row_key.value)]
        repo, profile, dest = self.repo, self.profile, self.dest

        host = self.ollama_host

        def confirmed(result: tuple[bool, str] | None) -> None:
            ok, ollama_name = result or (False, "")
            if ok:
                job = download.Job(repo.id, repo.sha, v, Path(dest.path), ollama_host=host, ollama_name=ollama_name)
                self.manager.add(job)
                self.notify(f"Queued {repo.id} · {v.name}")

        verdict = fit.assess(v, profile)
        self.push_screen(ConfirmDownload(repo, v, verdict, profile, dest, host, self.ollama_version), confirmed)

    # -- downloads -------------------------------------------------------------------------------

    def _render_downloads(self) -> None:
        panel = self.query_one("#downloads", Static)
        jobs = self.manager.jobs[-6:]
        panel.display = bool(jobs)
        if not jobs:
            return
        grid = Table.grid(padding=(0, 2), expand=True)
        grid.add_column(ratio=3, no_wrap=True)
        grid.add_column(width=32)
        grid.add_column(ratio=2, no_wrap=True)
        for j in jobs:
            frac = j.done_bytes / j.total_bytes if j.total_bytes else 0
            if j.state == download.IMPORTING:
                frac = j.import_done / max(ollama.import_size(j.variant), 1)
            filled = int(frac * 24)
            colour = {download.DONE: "green", download.IMPORTING: "magenta"}.get(j.state, "cyan")
            bar = Text("█" * filled + "░" * (24 - filled), colour)
            bar.append(f" {frac:4.0%}")
            if j.state == download.RUNNING:
                elapsed = max(time.monotonic() - j.started, 1e-3)
                detail = Text(f"{gb(j.done_bytes)}/{gb(j.total_bytes)} · {j.done_bytes / elapsed / 1e6:.0f} MB/s · {j.current}")
            elif j.state == download.IMPORTING:
                detail = Text(f"adding to Ollama as {j.ollama_name}", "magenta")
            elif j.state == download.FAILED:
                detail = Text(j.error, "red")
            elif j.state == download.DONE and j.ollama_name:
                detail = Text(f"done · in Ollama as {j.ollama_name}", "green")
            else:
                detail = Text(j.state, "green" if j.state == download.DONE else "dim")
            grid.add_row(j.label, bar, detail)
        panel.update(grid)
        finished = [j for j in jobs if j.state == download.DONE and id(j) not in self._announced]
        for j in finished:
            self._announced.add(id(j))
            self.notify(f"Downloaded {j.label}" + (f" and added to Ollama as {j.ollama_name}" if j.ollama_name else ""))
        if finished:
            self._render_variants()

    def action_cancel_download(self) -> None:
        active = [j for j in self.manager.jobs if j.state in (download.RUNNING, download.QUEUED)]
        if not active:
            self.notify("Nothing downloading.")
            return
        active[0].cancel()
        self.notify(f"Cancelled {active[0].label}. Partial files are kept, so the next download resumes.")

    # -- actions ---------------------------------------------------------------------------------

    def action_focus_search(self) -> None:
        self.query_one("#search", Input).focus()

    def action_profiles(self) -> None:
        self.push_screen(ProfilesScreen(self.cfg, self.detected), lambda _: self._after_settings())

    def action_destinations(self) -> None:
        self.push_screen(DestinationsScreen(self.cfg), lambda _: self._after_settings())

    def _after_settings(self) -> None:
        self._refresh_selects()
        self._check_ollama()
        self._render_variants()
