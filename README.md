# Qwen4-35B-A3B EXL3 4bpw v2 (`mul1`) + DFlash2 / MTP + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for official **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** quantized to **EXL3 4.00 bpw v2 (`mul1` codebook, Empirical Bayes shrunk-Hessian calibration + L24..L39 BF16 Sponge Healing + verbatim BF16 PLE)** ([BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw-v2](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw-v2) @ `b68f88457585`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `52df8ca5e2`) on macOS arm64 (64 GB+ unified memory recommended).

- **6 / 6 `recipe-harness` gate PASS on Apple M5 Ultra:** **10/10** logic (thinking off, **125.2 tok/s**, peak **176.1**), **10/10** logic (thinking on, **135.7 tok/s**, peak **181.8**), **6/6** vision (**76.0 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**216.7** vs **116.2 tok/s**, **1.86x**, peak **279.0 tok/s** on structured).
- **Up to 7.17x faster Metal 4 NAX prefill with zero decode regression:** 2048-row zero-VRAM-state prefill chunking + Metal 4 NAX BF16 GEMM + fused HC `down+inject` (both NAX prefill and bit-exact decode `ksplit`) + 64-row grouped EXL3 MoE NAX (`p64`, `BK=32` + 4-SG input rotations) + GDN-v3 chunkwise WY parallel Gated DeltaNet (`C=64`, fused `W_c/Qd_c @ Hb`, vectorized `bfloat4`, 4-row norm+gate) + dense and GQA-8 sparse NAX FlashAttention QSA (`52df8ca5e2`) lift uncontended M5 Ultra prefill from **921.0 -> 5,877.4 tok/s** at 8,192 tokens (**6.38x**, `1.39 s`), **6,218.1 tok/s** at 16,384 tokens (**6.75x**, `2.63 s`), and **6,600.8 tok/s steady-state** (**7.17x**, `6,742 tok/s` GPU) with **32/32 bit-identical greedy tokens** vs 16-row prefill, **5,338.7 tok/s** live HTTP end-to-end at **61,918 tokens** (`11.60 s`), and only **+0.20 GiB** scratch VRAM (`19.67 GiB` total).
- **v2 quality upgrade at identical 4.00 bpw NAX speed:** Fixing rank-deficient per-expert `H_down` calibration with Empirical Bayes shrinkage (+1.74 dB 40-layer `down_proj` SQNR, `20.87 -> 22.61 dB`), adding late-layer (`L24..L39`) BF16 Sponge Healing (with `L00..L23`, all routers, and `lm_head` untouched verbatim BF16), and keeping host-mmap'd PLE verbatim BF16 (0 extra GPU VRAM) cuts 4-benchmark held-out KL vs stock BF16 by **-11.2%** (`0.03302 -> 0.02933`), WikiText-2 KL by **-18.4%**, and GSM8K KL by **-22.5%** (`0.01367`, beating shipped 8bpw `0.01566`), with lower held-out perplexity than raw BF16 (`dPPL = -0.0589`).
- **Full `262,144` BF16 KV context + `--vision` + OTF Q8 DFlash2 + built-in BF16 MTP + `--instruct-sampling card`** out of the box (`--parallel 2` default), with one-line switches for `DRAFTER=blackfrost` (cyber DFlash2), `DRAFTER=mtp` (built-in lossless BF16 MTP, zero extra download), or `DRAFTER=none`.
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8` for JSON Schema / regex / tool calling), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) directly into `../lib`.

**Live `recipe-harness` dashboard:** [Run `20261208-083844-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261208-083844-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-a3b-exl3-m5.md)

---

## Quality vs Original BF16 Weights

### 1. 4-Benchmark Held-Out Exact-Logit Eval (`6,144` Tokens, FP64 KL vs Raw BF16)

Evaluated natively on Metal (`tf-qwen4-eval`, exact full-vocab `248,320`-way FP64 KL) across 4 disjoint held-out benchmarks (`multi_2048`, `wiki_2048`, `code_1024`, `gsm8k_1024`; zero 16-gram overlap with calibration/healing corpora):

| Checkpoint | GPU Weights | Disk Size | AvgKL | AvgTop1 | multi_2048 | wiki_2048 | code_1024 | gsm8k_1024 | dPPL vs BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EXL3 4bpw v2 healed + BF16 PLE (this recipe)** | **19.47 GiB** | 61.03 GiB | **0.02933** | **95.04%** | **0.04579** | **0.03879** | 0.01909 | **0.01367** | **-0.0589** |
| EXL3 4bpw v2 shrunk + BF16 PLE (pre-heal) | 19.47 GiB | 61.03 GiB | 0.02956 | 95.07% | 0.04787 | 0.03936 | 0.01909 | 0.01191 | -0.0149 |
| EXL3 4bpw v1 + BF16 PLE | 19.47 GiB | 60.5 GiB | 0.03133 | 95.25% | 0.04798 | 0.04401 | 0.01725 | 0.01607 | +0.0184 |
| EXL3 4bpw v1 + FP8 PLE ([v1 HF repo](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-EXL3-4bpw)) | 19.47 GiB | 41.91 GiB | 0.03302 | 94.67% | 0.05042 | 0.04755 | 0.01645 | 0.01764 | +0.0037 |
| EXL3 8bpw + FP8 PLE ([8bpw recipe](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-8bpw-metal)) | 34.47 GiB | 56.95 GiB | 0.01772 | 96.13% | 0.02677 | 0.01950 | 0.00897 | 0.01566 | +0.0078 |

### 2. What Changed in v2 (`Qwen4-35B-A3B-EXL3-4bpw-v2`)

1. **Empirical Bayes shrunk-Hessian calibration (`H_down` + `H_gu`):** `calib.zig` previously left per-expert `H_down` unshrunk (`K=512`, leaving up to 60/256 experts/layer rank-deficient). Trace-matched Empirical Bayes shrinkage (`lam_mean=0.70, lam_eye=0.20` on `H_down`; `lam_gu_eye=0.10` on `H_gu`) lifted 40-layer `down_proj` SQNR by **+1.74 dB** (`20.87 -> 22.61 dB`) and `gate_up_proj` SQNR by **+0.29 dB** (`22.18 -> 22.47 dB`) at identical 4.00 bpw `mul1` NAX speed.
2. **Chaos-free late-layer (`L24..L39`) BF16 Sponge Healing:** Trains only the untouched BF16 backbone tensors in `L24..L39` (`shared_expert`, `hyper_connection`, `out_proj`/`o_proj`, norms = `324.32M` params) against the BF16 teacher Top-64 distribution with a proximal L2 anchor (`2e-2`), keeping `L00..L23`, all MoE routers, and `lm_head` frozen verbatim BF16 (preserving DFlash2 speculative speed and avoiding early-layer router-flip amplification).
3. **Verbatim host-mmap'd BF16 PLE + embedded verbatim BF16 MTP:** Keeps all 11 PLE shards verbatim BF16 (`0 GiB` extra GPU VRAM, streamed from host mmap) and bundles the full verbatim BF16 MTP experts (`mtp.layers.0.mlp.experts.*`) so both `DRAFTER=radixark` and `DRAFTER=mtp` work out of the box.

---

## Verified `recipe-harness` Gate (`20261208-083844-logic`, Metal 4 NAX + `--vision` + NAX Q6/Q8 RadixArk DFlash2)

Served on 1x Apple M5 Ultra (macOS arm64, unified memory), `drafter = radixark` (`RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b218715`), `context = 65536`, `--vision` (live server gates re-verified on `52df8ca5e2`: `10/10` logic-thinking, `6/6` vision, `18/18` structured `12/12` drafted==plain, `5/5` tools, `4/4` EXACT speculative parity, plus `5,877.4 tok/s` 8K / `6,218.1 tok/s` 16K / `6,600.8 tok/s` steady-state uncontended Metal 4 NAX prefill and `5,338.7 tok/s` at 62K over live HTTP):

### 10-Question Logic Gate (`10/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **10/10 (100.0%)** | **125.2 tok/s** (peak **176.1**) | 5,304 tokens | 42.4 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **135.7 tok/s** (peak **181.8**) | 6,046 tokens | 6,541 reasoning chars | 44.5 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **PASS** (`3`, 147.0 tok/s, 4.13s) | **PASS** (`3`, 101.0 tok/s, 4.85s, 699c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 155.6 tok/s, 3.78s) | **PASS** (`C`, 115.3 tok/s, 4.22s, 523c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 118.6 tok/s, 2.94s) | **PASS** (`Bob`, 116.6 tok/s, 6.79s, 1,277c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 96.6 tok/s, 3.90s) | **PASS** (`Delta`, 157.2 tok/s, 3.27s, 564c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 106.0 tok/s, 2.43s) | **PASS** (`25`, 181.8 tok/s, 2.07s, 188c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 127.6 tok/s, 5.19s) | **PASS** (`23`, 164.0 tok/s, 3.56s, 478c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 170.9 tok/s, 2.80s) | **PASS** (`68`, 163.1 tok/s, 4.65s, 520c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **PASS** (`21`, 85.2 tok/s, 10.11s) | **PASS** (`21`, 109.3 tok/s, 6.16s, 1,133c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 176.1 tok/s, 4.69s) | **PASS** (`58`, 177.6 tok/s, 5.83s, 957c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 123.1 tok/s, 2.40s) | **PASS** (`100`, 107.1 tok/s, 3.15s, 202c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-a3b-exl3-m5/dedup-invariant/) |

### Speculative Decoding (`RadixArk DFlash2 NAX Q6/Q8` vs Undrafted)

**216.7 tok/s** drafted vs **116.2 tok/s** undrafted (**1.86x** speedup) | **4/4 EXACT** greedy parity | **2.93 tok/round**, 38% accepted (`13.54 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 155.8 | 116.0 | **1.34x** | 0.43 s | **EXACT** (`1e1eea222204`) |
| `code` | 210.6 | 116.1 | **1.81x** | 0.38 s | **EXACT** (`7d3e9cfd0053`) |
| `structured` | 279.0 | 116.4 | **2.40x** | 0.41 s | **EXACT** (`297211ba8e9b`) |
| `list` | 221.5 | 116.4 | **1.90x** | 0.42 s | **EXACT** (`70d1c9bf0688`) |

### Built-in Vision (`6/6`, `76.0 tok/s`, `3.8 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)** (`76.0 tok/s` avg, `3.8 s` total): `color-shape` (`red circle`), `ocr-code` (`CODE-4829`), `object-count` (`5`), `spatial-layout` (`triangle`), `multi-image-compare` (`164`), `chart-bar-max` (`B`).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.
### Comparison Across Qwen4-35B-A3B EXL3 Runs on Apple M5 Ultra (`recipe-harness`)

| Target (1x Apple M5 Ultra, Metal 4 NAX + `--vision` + DFlash2) | Logic Off | Logic On | Vision | Speculative (Drafted vs Plain) | Dashboard |
| --- | ---: | ---: | ---: | --- | --- |
| **This recipe: `Qwen4-35B-A3B EXL3 4bpw v2`** | **10/10** (`125.2 t/s`) | **10/10** (`135.7 t/s`) | **6/6** (`76.0 t/s`) | **216.7** vs 116.2 (**1.86x**, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261208-083844-logic/) |
| `Qwen4-35B-A3B EXL3 4bpw v1` (previous) | **10/10** (`105.6 t/s`) | **10/10** (`116.3 t/s`) | **6/6** (`83.3 t/s`) | 188.2 vs 113.8 (`1.65x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261207-150929-logic/) |
| `Qwen4-35B-A3B EXL3 8bpw` | 9/10 (`94.1 t/s`) | **10/10** (`106.9 t/s`) | **6/6** (`64.5 t/s`) | 177.8 vs 108.2 (`1.64x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-8bpw-m5/20261207-151124-logic/) |
| `Qwen4-35B-OBLITERATED EXL3 8bpw` | 9/10 (`108.4 t/s`) | **10/10** (`118.5 t/s`) | **6/6** (`80.5 t/s`) | 217.7 vs 107.3 (`2.03x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-8bpw-m5/20261207-151337-logic/) |
| Sibling CUDA recipe: [1x RTX 5090 32 GB](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-5090) | **10/10** (`367.7 t/s`) | **10/10** (`395.5 t/s`) | **6/6** (`244.4 t/s`) | 292.8 vs 153.2 (`1.91x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-5090/20261207-072937-logic/) |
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
