# HuggingSafe

A terminal app for finding open-weight models on Hugging Face that fit your hardware, then downloading just the right files to a local folder or a NAS.

```sh
uv tool install --editable .   # once: puts `huggingsafe` on your PATH; code edits apply without reinstalling
huggingsafe                    # open the app
huggingsafe --hardware         # print what it detected about this machine
```

## Using it

1. Type a model name (`qwen`, `llama 8b`, `gemma`) and press Enter. Narrow by format with the dropdown.
2. Move through the results; the right-hand panel lists every version of the highlighted model with its size, estimated memory need, and whether it fits the selected hardware profile. ★ marks the recommended version; ✔ marks versions already in the selected destination.
3. Press Enter on a version to see the exact files and destination, then confirm. For GGUF versions, tick **Add to Ollama** to import the model into Ollama as soon as the download finishes.

| Key | Action |
| --- | --- |
| `/` | Search |
| `p` | Hardware profiles: add other machines (e.g. a GPU server that reads models from the NAS) |
| `o` | Destinations: add folders, including mounted NAS shares such as `/Volumes/models`, and set the Ollama server |
| `x` | Cancel the current download (partial files are kept, so the next attempt resumes) |
| `q` | Quit |

Gated models (Llama, some Gemma releases) need you to accept the license on huggingface.co and log in once with `hf auth login`.

## What it downloads

| Format | For | Files picked |
| --- | --- | --- |
| GGUF | Ollama, LM Studio, llama.cpp | One quantization (all its split parts), plus the F16 vision projector if the model has one |
| MLX | MLX / LM Studio on Apple Silicon | The repo's weights and config |
| Safetensors | vLLM, Transformers | The sharded `.safetensors` weights and config, skipping duplicate copies such as `original/`, `.bin` and `consolidated` files |

Files land in `<destination>/<org>/<model>/`, keeping the repo's own layout. Each folder gets a `huggingsafe.json` recording the commit and checksums, so already-verified files are skipped on the next run.

## Adding to Ollama

The confirm dialog offers **Add to Ollama as `<name>`** whenever an Ollama server is reachable; the suggested name is the repo plus the version, e.g. `qwen3.8-27b:ud-q4_k_m`. After the download is verified, each file is uploaded to Ollama (skipped if Ollama already has it) and the model is created; Ollama picks up the chat template from the GGUF. Split GGUFs and vision projectors are imported too.

- **Which server:** set it under `o`. Blank uses `$OLLAMA_HOST`, else this machine; another machine such as a GPU server works too (`gpu-box:11434`).
- **Disk space:** Ollama keeps its own copy of the weights in its model store, so an imported model takes space there as well as in the destination.
- **Safetensors** can be imported as well, but Ollama runs them only for some architectures; prefer a GGUF version.

## How "fits" is decided

Memory needed is estimated as weights × 1.08 + 1.5 GB, which covers the KV cache for a few thousand tokens of context. Long contexts need more.

- **Apple Silicon:** compared against the share of memory macOS lets the GPU use (about 2/3 up to 36 GB, 3/4 above, or `iogpu.wired_limit_mb` if you've raised it). Versions over that limit but within physical memory are marked *tight*, with the `sysctl` command to raise it.
- **Dedicated GPUs:** compared against total VRAM. GGUF versions that only fit with system RAM are marked *partial* (some layers on the CPU, slower).
- **CPU only:** GGUF versions within 75% of RAM are marked *partial*.

The recommendation is the largest quantized version that fits outright (full-precision only if nothing quantized fits); if nothing fits outright, it's Q4_K_M or the smallest version that runs.

## Platforms

Runs on macOS and Linux (x86-64 and arm64). Hardware detection by platform:

| Machine | How memory is found |
| --- | --- |
| Apple Silicon Mac | Unified memory and the GPU wiring limit, via `sysctl` |
| NVIDIA GPU (Linux, Windows) | VRAM per GPU, via `nvidia-smi` |
| AMD GPU (Linux) | VRAM from the amdgpu driver (`/sys/class/drm/card*/device/mem_info_vram_total`), no ROCm tools needed. APUs reporting under 2 GB are rated as CPU only |
| Intel Arc GPU (Linux) | Detected, but neither Intel driver publishes its VRAM size, so add a hardware profile with it (`p`) |
| Anything else | System RAM, rated as CPU only |

Saved profiles work the same everywhere, so you can rate models for any machine from any other.

## Downloads

One download runs at a time, so a NAS sees a single steady stream. Each file is streamed to a `.part` file, checked against the Hub's SHA-256 (or git blob hash for small files) while the bytes arrive, then renamed into place. Interrupted files resume where they stopped, and a file that fails verification is discarded. Before starting, the app checks that the destination has enough free space.

## Development

```sh
uv run pytest
uv run huggingsafe   # run from the checkout without installing
```

Config lives in `~/.config/huggingsafe/config.json` (or `$XDG_CONFIG_HOME/huggingsafe/`).
