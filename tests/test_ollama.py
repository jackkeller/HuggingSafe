from huggingsafe import ollama
from huggingsafe.hub import SAFETENSORS, RepoFile, Variant, folder_variant, gguf_variants


def test_host_url(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert ollama.host_url("") == "http://127.0.0.1:11434"
    assert ollama.host_url("0.0.0.0") == "http://127.0.0.1:11434"
    assert ollama.host_url("gpu-box") == "http://gpu-box:11434"
    assert ollama.host_url("gpu-box:8080") == "http://gpu-box:8080"
    assert ollama.host_url("https://ollama.lan/") == "https://ollama.lan:443"
    assert ollama.host_url("http://nas:11434") == "http://nas:11434"
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:11500")
    assert ollama.host_url("") == "http://127.0.0.1:11500"


def test_suggested_name():
    v = gguf_variants([RepoFile("Qwen3.8-27B-UD-Q4_K_M.gguf", 1)])[0]
    name = ollama.suggested_name("unsloth/Qwen3.8-27B-GGUF", v)
    assert name == "qwen3.8-27b:ud-q4_k_m" and ollama.valid_name(name)
    st = Variant(SAFETENSORS, "BF16")
    assert ollama.suggested_name("meta-llama/Llama-3.1-8B-Instruct", st) == "llama-3.1-8b-instruct:bf16"


def test_valid_name():
    assert ollama.valid_name("smollm2:q4_k_m")
    assert ollama.valid_name("me/smollm2")
    assert not ollama.valid_name("Bad Name!")
    assert not ollama.valid_name(":tag")


def test_import_files_keeps_projector_and_drops_docs():
    gguf = gguf_variants([RepoFile("m-Q8_0.gguf", 1), RepoFile("mmproj-m-f16.gguf", 1)])[0]
    assert [f.path for f in ollama.import_files(gguf)] == ["m-Q8_0.gguf", "mmproj-m-f16.gguf"]

    files = [RepoFile(p, 1) for p in ("LICENSE", "README.md", "config.json", "merges.txt", "model.safetensors", "tokenizer.json")]
    st = folder_variant(files, "Qwen/Qwen3-0.6B", SAFETENSORS, "BF16")
    assert [f.path for f in ollama.import_files(st)] == ["config.json", "merges.txt", "model.safetensors", "tokenizer.json"]
