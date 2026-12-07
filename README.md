# Qwen4-35B-A3B EXL3 4bpw (`mul1`) + DFlash2 / MTP + Vision on Apple Silicon (Metal)

Native Apple Silicon Metal serving recipe for official **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** quantized to **EXL3 4.00 bpw (`mul1` codebook)** ([BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw) @ `d9a86ee1ee4b`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `qwen4-35b-metal-exl3` @ `5626fa4829`) on macOS arm64 (64 GB+ unified memory recommended).

- **Same cross-platform Hessian-calibrated EXL3 checkpoint as CUDA:** EXL3 safetensors (`trellis`, `suh`, `svh`, `mul1`) run zero-copy on Metal with verbatim lossless BF16 backbone, attention, GDN, shared experts, vision tower, `lm_head`, and built-in MTP weights.
- **Full `262,144` BF16 KV context + `--vision` + DFlash2 + `--instruct-sampling card`** out of the box (`--parallel 2` default).
- **Selectable speculative drafter:** defaults to stock **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (`DRAFTER=radixark`), with one-flag switching to cyber-specialized **[Blackfrost-AI/Cyber-Frost-35B-DFlash2](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2)** (`DRAFTER=blackfrost` or `DRAFTER=cyber`), built-in lossless BF16 MTP (`DRAFTER=mtp`), or undrafted (`DRAFTER=none`).
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8` for JSON Schema / regex / tool calling), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) directly into `../lib`.
- **Verified Metal feature parity:** **23/23** vision (PNG, JPEG, WebP, counting, spatial, bar chart, multi-image), tool calling (auto, no-call, required, named, parallel, multi-turn, streaming), structured outputs (`json_schema`, `json_object`, `guided_regex`, `guided_choice`, HTTP 400 on invalid regex), concurrent `--parallel 2`, warm prompt cache, thinking toggle, and Anthropic `/v1/messages` `tool_use`, plus **5/5** presence/frequency penalty and `--instruct-sampling card` checks, all with **100% bit-exact Plain == DFlash2 parity**.

---

## Quality vs Original BF16 Weights

Direct token-by-token WikiText-2 test evaluation (`100 x 2048 = 204,800` tokens) against `Qwen/Qwen4-35B-A3B@849378c8db0d` BF16:

| Metric | Original BF16 (`105.87 GiB`) | EXL3 4bpw + FP8 PLE (`41.91 GiB`) | Delta |
| --- | ---: | ---: | ---: |
| **WikiText-2 Perplexity** | **7.4817** | **7.4741** | **-0.0076 (-0.10%)** |
| **Ground-Truth in Top-1** | 56.50% | **56.52%** | **+0.02 pp** |
| **Ground-Truth in Top-5** | 79.50% | **79.50%** | **0.00 pp** |
| **Greedy Top-1 Agreement** | - | **92.18%** exact match | - |
| **Mean KL `KL(EXL3 \|\| BF16)`** | - | **0.0393** (median **0.0128**, p90 **0.0849**) | - |

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 64 GB+ unified memory recommended (96 GB+ for comfortable multi-stream 256K context + prompt cache)
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`)

### Run
```bash
git clone https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-metal.git
cd qwen4-35b-a3b-exl3-metal

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain how speculative decoding guarantees identical output distributions."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

---

## Selecting a Speculative Drafter

The recipe defaults to **`DRAFTER=radixark`** (`RadixArk/Qwen4-35B-A3B-Dflash2`), and supports switching per invocation via environment variable or persistently in `local.toml`:

| `DRAFTER` value | Drafter used | Extra download | Notes |
| --- | --- | ---: | --- |
| `radixark` (default, alias `dflash2`) | `RadixArk/Qwen4-35B-A3B-Dflash2` | ~754 MiB | General-purpose block-8 DFlash2 drafter |
| `blackfrost` (alias `cyber`) | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` | ~754 MiB | Cyber / security specialized DFlash2 drafter |
| `mtp` | Built-in lossless BF16 MTP head | 0 B | Zero extra download; uses checkpoint's embedded `mtp.*` |
| `none` (or `PROFILE=reference`) | Undrafted (`--no-drafts`) | 0 B | Plain target decode reference |

Examples:
```bash
# Cyber-specialized DFlash2 drafter
DRAFTER=blackfrost python3 -m mac up

# Built-in lossless BF16 MTP head (zero extra download)
DRAFTER=mtp python3 -m mac up

# Text-only, 1 stream, lower prompt cache for 64 GB Macs
VISION=false PARALLEL=1 PROMPT_CACHE_GIB=2 python3 -m mac up
```

---

## Configuration & Background Service

Copy `local.example.toml` to `local.toml` (gitignored) to override defaults for your Mac, or pass any setting as an upper-case environment variable (`PORT`, `HOST`, `CONTEXT`, `PARALLEL`, `DRAFTER`, `VISION`, `THINKING`, `INSTRUCT_SAMPLING`, `PROMPT_CACHE_GIB`, `MODEL_DIR`, `DRAFTER_DIR`, `BINARY`, `LIB_DIR`).

To generate a macOS `launchd` LaunchAgent plist under `tf_cache` (without auto-loading it):
```bash
python3 -m mac launchd --host 127.0.0.1 --port 30000
```

## License

Recipe scripts, tests, and documentation are licensed under the MIT License (`LICENSE`). TensorFold is licensed under Apache License 2.0 (`LICENSES/Apache-2.0.txt`). See `NOTICE` for full upstream model and drafter attributions.
