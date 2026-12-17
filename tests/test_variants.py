from pathlib import Path

from huggingsafe import fit
from huggingsafe.hardware import APPLE, CPU, GB, GPU, Profile
from huggingsafe.hub import GGUF, MLX, SAFETENSORS, RepoFile, folder_variant, gguf_variants


def f(path, gb=0.0, lfs=True):
    return RepoFile(path, int(gb * GB), "0" * 64 if lfs else None, None if lfs else "0" * 40)


QWEN_GGUF = [
    f(".gitattributes", lfs=False),
    f("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", 46.5),
    f("BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf", 4.4),
    f("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1.3),
    f("Qwen3.8-27B-Q4_0.gguf", 15.0),
    f("Qwen3.8-27B-Q8_0.gguf", 27.1),
    f("Qwen3.8-27B-UD-IQ1_M.gguf", 6.3),
    f("Qwen3.8-27B-UD-Q4_K_M.gguf", 15.4),
    f("Qwen3.8-27B-UD-Q8_K_XL.gguf", 29.3),
    f("README.md", lfs=False),
    f("imatrix_unsloth.gguf", 0.01),
    f("mmproj-BF16.gguf", 0.87),
    f("mmproj-F16.gguf", 0.86),
]


def test_gguf_groups_quants_and_shards():
    vs = {v.name: v for v in gguf_variants(QWEN_GGUF)}
    assert set(vs) == {"BF16", "Q4_0", "Q8_0", "UD-IQ1_M", "UD-Q4_K_M", "UD-Q8_K_XL"}
    bf16 = vs["BF16"]
    assert [x.path for x in bf16.files if not x.aux] == [
        "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
        "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
    ]
    assert bf16.full_precision and not vs["UD-Q4_K_M"].full_precision


def test_gguf_adds_one_f16_projector():
    v = next(v for v in gguf_variants(QWEN_GGUF) if v.name == "Q4_0")
    assert [x.path for x in v.files if x.aux] == ["mmproj-F16.gguf"]


def test_gguf_lowercase_names():
    vs = gguf_variants([f("qwen2.5-7b-instruct-q4_k_m.gguf", 4.7), f("qwen2.5-7b-instruct-q8_0.gguf", 8.1)])
    assert sorted(v.name for v in vs) == ["Q4_K_M", "Q8_0"]


def test_folder_variant_skips_duplicate_weights():
    files = [
        f(".gitattributes", lfs=False),
        f("config.json", lfs=False),
        f("model-00001-of-00002.safetensors", 4.9),
        f("model-00002-of-00002.safetensors", 3.0),
        f("model.safetensors.index.json", lfs=False),
        f("original/consolidated.00.pth", 15.0),
        f("original/params.json", lfs=False),
        f("pytorch_model.bin", 15.0),
        f("tokenizer.json", lfs=False),
    ]
    v = folder_variant(files, "meta-llama/Llama-3.1-8B-Instruct", SAFETENSORS, "BF16")
    assert [x.path for x in v.files] == [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
    ]
    assert v.name == "BF16" and v.full_precision


def test_folder_variant_names_mlx_bits():
    v = folder_variant([f("model.safetensors", 15.0)], "mlx-community/Qwen3.8-27B-4bit", MLX, "U32, BF16")
    assert v.name == "4-bit" and not v.full_precision


MAC64 = Profile("mac", APPLE, 64)
MAC16 = Profile("mac16", APPLE, 16)
RTX24 = Profile("rtx", GPU, 64, 24)
CPU32 = Profile("cpu", CPU, 32)


def test_apple_default_limit():
    assert MAC64.model_memory_gb == 48
    assert round(MAC16.model_memory_gb, 1) == 10.7
    assert Profile("m", APPLE, 64, gpu_gb=56).model_memory_gb == 56


def test_assess_statuses():
    vs = {v.name: v for v in gguf_variants(QWEN_GGUF)}
    assert fit.assess(vs["UD-Q4_K_M"], MAC64).status == fit.FITS
    assert fit.assess(vs["BF16"], MAC64).status == fit.TIGHT
    assert fit.assess(vs["UD-Q4_K_M"], MAC16).status == fit.NO
    assert fit.assess(vs["UD-Q8_K_XL"], RTX24).status == fit.OFFLOAD
    assert fit.assess(vs["UD-Q4_K_M"], RTX24).status == fit.FITS
    assert fit.assess(vs["UD-Q4_K_M"], CPU32).status == fit.OFFLOAD
    mlx = folder_variant([f("model.safetensors", 15.0)], "x/y-4bit", MLX, "")
    assert fit.assess(mlx, RTX24).status == fit.INCOMPATIBLE


def test_recommend_largest_quant_that_fits():
    vs = gguf_variants(QWEN_GGUF)
    assert fit.recommend(vs, MAC64).name == "UD-Q8_K_XL"  # BF16 is "tight", never picked over a fitting quant
    assert fit.recommend(vs, RTX24).name == "UD-Q4_K_M"
    assert fit.recommend(vs, CPU32).name == "UD-Q4_K_M"  # nothing fits outright: Q4_K_M middle ground
    assert fit.recommend(vs, Profile("tiny", APPLE, 8)) is None


def test_share_mounted(tmp_path, monkeypatch):
    from huggingsafe import config

    mounts = {Path("/"), Path("/mnt/nas")}
    monkeypatch.setattr(config.os.path, "ismount", lambda p: Path(p) in mounts)
    monkeypatch.setattr(config.Path, "resolve", lambda self: self)
    assert config.share_mounted(Path("/mnt/nas/models"))
    assert config.share_mounted(Path("/mnt/nas"))
    assert not config.share_mounted(Path("/mnt/usb"))  # empty mount point left behind
    assert not config.share_mounted(Path("/mnt/usb/models"))
    assert config.share_mounted(tmp_path)  # outside mount roots, existing is enough
