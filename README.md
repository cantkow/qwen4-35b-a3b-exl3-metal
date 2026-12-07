# Qwen4-35B-A3B EXL3 4bpw (`mul1`) + DFlash2 / MTP + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for official **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** quantized to **EXL3 4.00 bpw (`mul1` codebook)** ([BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw) @ `d9a86ee1ee4b`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `751e3f2f70b0`) on macOS arm64 (64 GB+ unified memory recommended).

- **6 / 6 `recipe-harness` gate PASS on Apple M5 Ultra:** **10/10** logic (thinking off, **101.7 tok/s**, peak **169.5**), **10/10** logic (thinking on, **105.3 tok/s**, peak **190.7**), **6/6** vision (**73.8 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**187.8** vs **106.0 tok/s**, **1.77x**, peak **227.9 tok/s**).
- **Same cross-platform Hessian-calibrated EXL3 checkpoint as CUDA:** EXL3 safetensors (`trellis`, `suh`, `svh`, `mul1`) run zero-copy on Metal 4 NAX with verbatim lossless BF16 backbone, attention, GDN, shared experts, vision tower, `lm_head`, and built-in MTP weights.
- **Essentially lossless vs BF16:** WikiText-2 perplexity **`7.4741`** vs **`7.4817`** BF16 (**`-0.10%`**), **0.0393** mean KL (`0.00028` median KL on high-confidence tokens), **92.18%** exact greedy top-1 agreement across 204,800 tokens.
- **Full `262,144` BF16 KV context + `--vision` + OTF Q8 DFlash2 + `--instruct-sampling card`** out of the box (`--parallel 2` default), with one-line switches for `DRAFTER=blackfrost` (cyber DFlash2), `DRAFTER=mtp` (built-in lossless BF16 MTP, zero extra download), or `DRAFTER=none`.
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8` for JSON Schema / regex / tool calling), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) directly into `../lib`.

**Live `recipe-harness` dashboard:** [Run `20261207-092135-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261207-092135-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/)

---

## Quality vs Original BF16 Weights

### 1. Direct Token-by-Token WikiText-2 Test Comparison (`100 x 2048 = 204,800` tokens)

Evaluated with ExLlamaV3 `eval/model_diff.py` (exact full-vocab logits, applying TensorFold's scalar FP8 PLE `weight_scale = 0.00512695`) directly against `Qwen/Qwen4-35B-A3B@849378c8db0d` BF16:

| Metric | Original BF16 (`105.87 GiB`) | EXL3 4bpw + FP8 PLE (`41.91 GiB`) | Delta |
| --- | ---: | ---: | ---: |
| **WikiText-2 Perplexity** | **7.4817** | **7.4741** | **-0.0076 (-0.10%)** |
| **Ground-Truth in Top-1** | 56.50% | **56.52%** | **+0.02 pp** |
| **Ground-Truth in Top-5** | 79.50% | **79.50%** | **0.00 pp** |
| **Greedy Top-1 Agreement** | - | **92.18%** exact match | - |
| **Mean KL `KL(EXL3 \|\| BF16)`** | - | **0.0393** (median **0.0128**, p90 **0.0849**) | - |
| **Mean KL `KL(BF16 \|\| EXL3)`** | - | **0.0393** | - |

#### KL Divergence by BF16 Reference Confidence

| BF16 Top-Token Prob | Share of Tokens | Mean KL | Median KL |
| --- | ---: | ---: | ---: |
| `[0.95, 1.00]` (confident) | 25.9% | **0.00385** | **0.00028** |
| `[0.75, 0.95)` | 15.2% | 0.03054 | 0.00826 |
| `[0.50, 0.75)` | 19.2% | 0.04906 | 0.01729 |
| `[0.25, 0.50)` | 25.9% | 0.05836 | 0.02606 |
| `[0.00, 0.25)` (uncertain) | 13.8% | 0.06609 | 0.03501 |

### 2. Layer-by-Layer Calibration Fidelity (`250 x 2048` Hessian Calibration)

All 40 transformer layers (`30,720` routed expert matrices) quantized with EXL3 `mul1` 4.00 bpw, leaving all `1,258` non-routed-expert tensors verbatim BF16/F32:

- **Layer cosine similarity vs BF16:** mean **0.999834** (`cos_err = 0.000166`, range `0.000035-0.000305`)
- **Layer SQNR:** mean **50.35 dB** (range `42.25-75.60 dB`)
- **Layer relative Frobenius error (`rfn`):** mean **1.22%** (`0.0044-0.0297`)
- **Per-expert `proxy_err` (`30,720` matrices):** mean **0.00245** (`0.00024-0.00434`)

---

## Verified `recipe-harness` Gate (`20261207-092135-logic`, Metal 4 NAX + `--vision` + OTF Q8 RadixArk DFlash2)

Served on 1x Apple M5 Ultra (macOS arm64, unified memory), `engine_commit = 9149110fa8` (pinned recipe engine `751e3f2f70b0` adds `tokenizer-compat/tokenizer.json` grammar fallback), `drafter = radixark` (`RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b218715`), `context = 65536`, `--vision`:

### 10-Question Logic Gate (`10/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **10/10 (100.0%) - PASS** | **101.7 tok/s** (peak **169.5**) | 4,558 tokens | 44.8 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **105.3 tok/s** (peak **190.7**) | 5,764 tokens | 7,569 reasoning chars | 54.7 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **PASS** (`3`, 98.1 tok/s, 2.79s) | **PASS** (`3`, 81.0 tok/s, 9.30s, 1,744c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 103.2 tok/s, 3.48s) | **PASS** (`C`, 90.1 tok/s, 4.71s, 519c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 80.4 tok/s, 4.85s) | **PASS** (`Bob`, 110.0 tok/s, 5.52s, 956c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 114.1 tok/s, 2.79s) | **PASS** (`Delta`, 73.6 tok/s, 8.01s, 604c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 96.5 tok/s, 5.15s) | **PASS** (`25`, 145.1 tok/s, 2.50s, 115c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 121.5 tok/s, 2.70s) | **PASS** (`23`, 190.7 tok/s, 2.70s, 478c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 117.5 tok/s, 3.25s) | **PASS** (`68`, 152.8 tok/s, 4.21s, 494c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 74.6 tok/s, 11.62s) | **PASS** (`21`, 79.3 tok/s, 9.51s, 1,426c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 169.5 tok/s, 5.33s) | **PASS** (`58`, 169.6 tok/s, 5.05s, 615c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 84.0 tok/s, 2.84s) | **PASS** (`100`, 79.9 tok/s, 3.22s, 618c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/dedup-invariant/) |

### Speculative Decoding (`RadixArk DFlash2 OTF Q8` vs Undrafted)

**187.8 tok/s** drafted vs **106.0 tok/s** undrafted (**1.77x** speedup) | **4/4 EXACT** greedy parity:

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 144.0 | 106.1 | **1.36x** | 0.51 s | **EXACT** (`adb965e43de0`) |
| `code` | 195.9 | 105.9 | **1.85x** | 0.46 s | **EXACT** (`2cb677e4f62d`) |
| `structured` | 227.9 | 105.9 | **2.15x** | 0.49 s | **EXACT** (`be2e99c2bfc6`) |
| `list` | 183.6 | 106.0 | **1.73x** | 0.50 s | **EXACT** (`8549977d34c6`) |

### Built-in Vision (`6/6`, `73.8 tok/s`, `5.0 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)**: `color-shape` (`red circle`, 104.9 tok/s), `ocr-code` (`CODE-4829`, 16.3 tok/s), `object-count` (`5`, 85.1 tok/s), `spatial-layout` (`triangle`, 77.8 tok/s), `multi-image-compare` (`164`, 51.1 tok/s), `chart-bar-max` (`B`, 87.0 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.

### Comparison Across Qwen4-35B-A3B EXL3 Runs on Apple M5 Ultra (`recipe-harness`)

| Target (1x Apple M5 Ultra, Metal 4 NAX + `--vision` + DFlash2) | Logic Off | Logic On | Vision | Speculative (Drafted vs Plain) | Dashboard |
| --- | ---: | ---: | ---: | --- | --- |
| **This recipe: `Qwen4-35B-A3B EXL3 4bpw`** | **10/10** (`101.7 t/s`) | **10/10** (`105.3 t/s`) | **6/6** (`73.8 t/s`) | **187.8** vs 106.0 (**1.77x**, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261207-092135-logic/) |
| Sibling 8bpw: [qwen4-35b-a3b-exl3-8bpw-metal](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-8bpw-metal) | 9/10 (`87.5 t/s`) | **10/10** (`92.9 t/s`) | **6/6** (`56.9 t/s`) | 171.7 vs 99.5 (`1.73x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-8bpw-m5/20261207-091648-logic/) |
| Sibling OBLITERATED 8bpw: [qwen4-35b-obliterated-exl3-8bpw-metal](https://github.com/BobClawblaw/qwen4-35b-obliterated-exl3-8bpw-metal) | 9/10 (`85.7 t/s`) | **10/10** (`96.2 t/s`) | **6/6** (`61.4 t/s`) | 150.0 vs 99.4 (`1.51x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-8bpw-m5/20261207-091909-logic/) |
| Sibling CUDA 4bpw: [1x RTX 5090 32 GB](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-5090) | **10/10** (`367.7 t/s`) | **10/10** (`395.5 t/s`) | **6/6** (`244.4 t/s`) | 292.8 vs 153.2 (`1.91x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-5090/20261207-072937-logic/) |

#### Note for Science: Why 8bpw Scores 9/10 on Logic-Off While 4bpw Scores 10/10

This is **not** a regression or kernel bug in 8bpw: **8bpw is faithful enough to reproduce full unquantized BF16's own 9/10 greedy miss on `river-capacity`, whereas 4bpw's extra quantization perturbation happened to flip an early greedy token onto the passing branch.**

- **Single-question delta with thinking disabled:** Every checkpoint in the table passes **10/10** with thinking on, **6/6** vision, **18/18** structured output, **5/5** tool calling, and **4/4 exact** speculative parity. The only miss across all 10 questions is `#1 river-capacity` (`enable_thinking=false`, greedy `temperature=0`), where the boat carries the farmer plus **2 items** (`want: 3`). Full BF16 `Qwen/Qwen4-35B-A3B` itself scores **9/10** on `logic-off` by missing `river-capacity`, and both [8bpw](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-8bpw-m5/river-capacity/) and [OBLITERATED 8bpw](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-8bpw-m5/river-capacity/) reproduce the exact same `Answer: 1` slip.
- **Exact divergence point in the greedy transcripts:** Without a `<think>` scratchpad, `8bpw` (M5) and `4bpw` (RTX 5090) generate the exact same first **126 characters** (`To find the minimum number of crossings, we can analyze the constraints and the boat's capacity.\n\n**1. Analyze the Constraints`). In section 2, `8bpw` commits prematurely to *"However, in this specific scenario, the boat can carry **two** items. This allows us to transport the items in a single trip."* Even after loading only Fox + Grain and noting *"Left on Start Bank: The Goose remains alone"*, it stays anchored to that earlier claim and concludes *"End State: The Farmer, Fox, Goose, and Grain are all on the far bank... Answer: 1"*. By contrast, [4bpw on RTX 5090](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-5090/river-capacity/) diverges right at that sentence (`This changes the strategy significantly:`) and still nearly trips at the end (*"2 one-way trips (one forward, one return, one forward). Answer: 3"*), while [4bpw on M5](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/river-capacity/) diverges on token 1 (`Looking at this problem...`) and enumerates Crossings 1, 2, and 3 cleanly to `Answer: 3`.
- **Distribution fidelity still strongly favors 8bpw:** On a 4-domain 2,048-token held-out exact-logit eval against full BF16 (`PPL 5.5057`), `8.00 bpw` cuts KL divergence in half relative to `4.00 bpw`:

  | Checkpoint | Overall PPL (vs BF16 `5.5057`) | Mean KL (`P_bf16 \|\| P_q`) | p95 KL | Top-1 Match | Top-5 Match |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | **EXL3 8.00 bpw + FP8 PLE** | **`5.5049`** (`-0.0008`) | **`0.0243`** | **`0.0904`** | **`94.28%`** (`98.43%` code) | **`99.80%`** |
  | **EXL3 4.00 bpw + FP8 PLE** | `5.4242` (`-0.0815`) | `0.0482` | `0.1936` | `91.98%` | `99.56%` |

  On a small `N=10` deterministic (`temperature=0`) suite, ~8% per-token greedy top-1 drift at 4bpw can occasionally steer a knife-edge non-thinking rollout away from BF16's own mistake without meaning 4bpw is higher quality overall. Enabling thinking (`enable_thinking=true`) fixes `river-capacity` cleanly across all checkpoints (**10/10**).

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
| `radixark` (default, alias `dflash2`) | `RadixArk/Qwen4-35B-A3B-Dflash2` | ~754 MiB | General-purpose block-8 DFlash2 drafter (OTF Q8 on Metal) |
| `blackfrost` (alias `cyber`) | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` | ~754 MiB | Cyber / security specialized DFlash2 drafter |
| `mtp` | Built-in lossless BF16 MTP head | 0 B | Zero extra download; uses checkpoint's embedded `mtp.*` |
| `none` (or `PROFILE=reference`) | Undrafted (`--no-drafts`) | 0 B | Plain target decode reference |

Examples:
```bash
# Cyber-specialized DFlash2 drafter
DRAFTER=blackfrost python3 -m mac up

# Full native 1M context (1,048,576 tokens) with vision on 96 GB+ Macs (~24.3 GiB KV/stream)
CONTEXT=1048576 PARALLEL=1 PROMPT_CACHE_GIB=16 python3 -m mac up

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
