<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — featuring a <strong>zero-latency hybrid speculative decoder (<code>MTP + CopySuffix K&le;6</code> inside FULL CUDA graphs)</strong> with <strong>bit-exact <code>4/4 EXACT_512</code> parity</strong> (<code>0.000000</code> max logprob diff vs autoregressive decoding), <strong>100% native MXFP4 routed experts</strong>, <strong>276/276 Strands active</strong>, and <strong>Pixtral vision always active</strong>. Under a 2,000 MHz clock cap, <code>v1.4.0</code> hits <strong>3,645 tok/s</strong> cold 100K prefill (3,922 tok/s at 25K), <strong>111.4 tok/s</strong> on code-editing (67.1 med / 72.6 peak prose), <strong>165.6 tok/s</strong> (8 users, peak 168.6), and <strong>60.8 tok/s</strong> decode at 100K context on TP4 — plus <strong>51.0 tok/s</strong> (+2.9%) TP3 2-cable failover decode and <strong>25.6 tok/s</strong> (+10.8% default <code>pread</code>) TP2 NVMe SSD decode with 100K needle recall PASS.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculation">Hybrid Speculation</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start-docker--podman">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on NVIDIA DGX Spark GB10" width="100%">
</p>

---

## Hardware, Clock Cap & Precision Disclosure

> **Every benchmark below was measured well below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all active GB10 nodes vs 3,003 MHz stock boost (**-33.4%**). Uncapped stock GB10 clusters achieve even higher prefill and GEMM throughput.
> - **Weight precision transparency (verified against official checkpoint `params.json`):** All **512 routed MoE experts** (~94% of parameters, 36,440 tensors) remain **100% untouched in native MXFP4**; `lm_head`, token embeddings, routers, indexer, and Pixtral vision stay in **exact native BF16** (bit-exact lossless `BF12+CSR` encoding); the small **dense trunk, GDP, and latent projections** (~6% of parameters, BF16 in the checkpoint) are loaded in **lossless Strands MXFP8 by default** (matching native MXFP4 GB10 peers). Pass `--pure-bf16-trunk` to `launch.sh` to keep dense trunk/GDP/latent weights in strict 100% BF16.
> - **Cluster & verification:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 200 GbE ConnectX-7 RoCEv2), 0 register spills across all 79 compiled `sm_121a` cubins, **0 lazy-prepare warnings**, **Pixtral vision always active** (6/6 smoke + exact 1.000000 scoring), and **bit-exact `4/4 EXACT_512` parity** (`0` token diffs, `0.000000` max logprob diff) verified against true autoregressive decoding (`--mtp 0`) on the exact same container digest.

---

## Zero-Latency Hybrid Speculation (`MTP + CopySuffix K<=6`)

Because Mistral 5 Flash 422B ships with a native Multi-Token Prediction (`MTP`) head and has no public DFlash-2 drafter weights, this engine combines **adaptive-depth MTP drafting** with **zero-latency GPU `CopySuffix K<=6`** directly inside `CUDAGraphMode.FULL` (capturing verification query lengths `q = 5, 6, 7` alongside `q = 3, 4`):

- **Zero switch overhead:** On prose, reasoning, and multi-user traffic, adaptive MTP drafts dynamically (with `[THINK]`/`[/THINK]` boundary hysteresis). The moment a 16-token suffix match appears in code editing, refactors, or structured templates, `CopySuffix` seamlessly promotes up to **6 verified tokens per step** inside the captured FULL CUDA graph without polluting MTP's acceptance EMA.
- **Proven live gain & exact parity:** Reaches **111.4 tok/s** (`5.47` tokens/step) on TP4 code-editing (**+57%** over prose) and **54.5 tok/s** on TP3, while passing **`4/4 EXACT_512` (`0.000000` max logprob diff)** vs autoregressive `--mtp 0` on both TP4 and TP3.

---

## Benchmarks

### All 4 Topologies — Deterministic Fixed-Prompt Qualification (`v1.4.0` · 2,000 MHz Cap)

| Setup | Prompt 100K | Decode (1 user) | Decode (4 / 8 users) | 100K Context |
| :--- | ---: | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **3,645 tok/s** | **67.1 tok/s** (111.4 code) | **134.5 / 165.6 tok/s** | **60.8 tok/s** (4/4 370K) |
| **3× GB10 (2-Cable / Triangle)** | **2,910 tok/s** | **51.0 tok/s** (54.5 code) | **104.2 / 116.5 tok/s** | **50.0 tok/s** (4/4 370K) |
| **2× GB10 (NVMe SSD)** | **1,481 tok/s** | **25.6 tok/s** (`pread`) | **33.1 tok/s** (`uring`, 4u) | **7.9 tok/s** (needle PASS) |
| **1× GB10 (Paged Reference)** | Reference only | Reference only | — | — |

<sub>*Measured 2027-01-01 on the exact `v1.4.0` `sm_121a` image (`0` random nonces, 100% cold KV prefill, `2,000 MHz` cap, `0` preemptions, `6/6` smoke + Pixtral vision PASS on every topology): **TP4** 25K cold 3,922 (peak 3,948), 51K cold 3,855, 100K (96.3K) cold 3,645, C1 prose 67.1 med / 72.6 peak (34.7 ms/step), C1 code-edit 111.4 (`CopySuffix K<=6`, 5.47 tok/step), C4 134.5 med / 143.5 peak, C8 165.6 med / 168.6 peak, 100K C1 60.8 tok/s + needle PASS, 117K needle 45.27 s, 4×92.5K (370K) 4/4 needles at 137.4 tok/s agg, `EXACT_512` **4/4 PASS (`0.000000`)**, vision 0.77 s warm, boot 137 s; **TP3** (2-cable `net-sircl` RDMA, no switch) 25K cold 3,057, 51K cold 3,054, 100K cold 2,910, C1 prose 51.0 med / 51.6 peak (+2.9% vs `v1.3.0`), C1 code-edit 54.5, C4 104.2 med / 106.6 peak, C8 116.5 med / 122.2 peak, 100K C1 50.0 tok/s + needle PASS, 117K needle 59.91 s, 4×92.5K (370K) 4/4 needles at 120.3 tok/s agg, `EXACT_512` **4/4 PASS (`0.000000`)**, vision 1.01 s warm, boot 164 s; **TP2** (320/512 resident experts/rank, 64.5 GiB, +408 MiB saved by release-only Strands): default stock-seccomp `pread` delivers **25.6 med / 27.0 peak** C1 prose (+10.8% vs `v1.3.0` `pread`), 1,951 cold 51K PP, 1,481 cold 100K PP (7.6 tok/s + needle PASS), 28.0 C4, vision 3.85 s, boot 120 s (-10 s); opt-in `ML5_PAGER_IO=uring` (`--security-opt seccomp=unconfined`) delivers 24.9 med / 25.9 peak C1 prose, 20.9 med / 24.9 peak code-gen, 33.1 med / 34.9 peak C4, 1,985 cold 51K PP, 7.9 tok/s 100K decode + needle PASS, vision 3.77 s, boot 124 s. **TP1 note:** 128 GiB UMA vs ~230 GB native weights (50 GiB resident expert ceiling) — provided as a reference mode only.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s UMA)

| Stack | Weights | Prompt | 1 user | 4 / 8 users |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.4.0 (4× GB10)** | **Native MXFP4** | **3,922 tok/s** | **67.1 (111.4 code)** | **134.5 / 165.6 tok/s** |
| **This Engine v1.4.0 (3× GB10)** | **Native MXFP4** | **3,057 tok/s** | **51.0 (54.5 code)** | **104.2 / 116.5 tok/s** |
| **This Engine v1.4.0 (2× GB10)** | **Native MXFP4** | **1,985 tok/s** | **25.6 tok/s** | **33.1 tok/s** (4u) |
| [MiaAI-Lab (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Native MXFP4 | 3,097 tok/s | 62.3 tok/s | 144.9 tok/s (4u) |
| [ericlewis (4×)](https://github.com/ericlewis/spark-nemochonk) | Native BF16 | — | 57.5 tok/s | 116.9 tok/s (4u) |
| [getrefined s8 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Native MXFP4 | 2,826 tok/s | 55.0 tok/s | 122.0 tok/s (4u) |
| [BKF-Gitty vLLM (4×)](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | Native BF16 | 2,641 tok/s | 44.2 tok/s | 126.4 tok/s (4u) |
| [JordiPosthumus (3×)](https://github.com/JordiPosthumus/spark-nemochonk) | Native BF12 | — | 35.4 tok/s | 80.8 tok/s (4u) |
| [doryspark (2×)](https://github.com/doryspark/nemochonk-two-sparks) | Native BF16 | 2,042 tok/s | 34.0 tok/s | 97.0 tok/s (4u) |
| [MiaAI FITQ2 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant 3.5-bit | 6,205 tok/s | 78.0 tok/s | 183.4 tok/s (4u) |
| [getrefined s20 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Quant 6-bit | 3,360 tok/s | 73.0 tok/s | 168.0 tok/s (4u) |

<sub>*Verified 2027-01-01 from each public repository and NVIDIA DGX Spark developer forums on identical GB10 silicon (273 GB/s UMA per node). Native MXFP4 rows keep all 512 routed experts untouched in MXFP4 and load dense trunk projections in MXFP8 (`--pure-bf16-trunk` available here). Even capped at 2,000 MHz, `v1.4.0` leads all published native 4× GB10 stacks on prompt (3,922 tok/s at 25K, 3,645 at 100K) and single-user decode (67.1 prose / 72.6 peak / 111.4 code), leads native 3× GB10 at 51.0 tok/s (54.5 code) over open 2-cable chains without a switch, and adds verified 100K context needle recall across TP4, TP3, and TP2. Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, `TensorFold`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2027-01-01.*</sub>

---

## Key Optimizations

- **Single-Writer Deterministic `tiny_decode` & `4/4 EXACT_512` Parity (`patches/2004`, `patches/2005`):** Eliminates all cross-CTA atomics and per-step `zero_()` memsets across `M=1..8` using FP32 per-route partials reduced in fixed router order (covering TP4, TP3, and TP2-paged `-1` absent routes), paired with 16-split GB10 sparse MQA and `ll_bf16` dotprod router/GDP fallbacks for `0.000000` max logprob diff vs AR on both TP4 and TP3.
- **FULL-Graph `CopySuffix K<=6` & Zero-Cache Greedy Shortlist Drafting (`patches/2001`, `patches/2003`, `ml5_spark/copy_verify.py`):** Captures `q = 5, 6, 7` in `CUDAGraphMode.FULL` (keeping fused GDP decode prep + RoCE + mixer active during `K<=6` bursts) and samples MTP greedy drafts directly from the rescored `BF12+CSR` shortlist without touching the 262K vocab logits buffer — hitting **111.4 tok/s** on code editing.
- **L2-Preserving `ld.global.cs` Strands & `128-bit` Ring Argmax (`csrc/ml5_strands.cu`, `csrc/ml5_ring_kernels.cu`, `ml5_spark/argmax.py`):** Zero-register `ld.global.cs.*` weight streaming cuts Strands decode latency **-7% to -11%** on GB10 while keeping `<= 64` regs and `0` spills across all 79 `sm_121a` cubins; vectorized `uint4` local argmax feeds an `8*T`-byte inline Sparknet RDMA reduction.
- **Zero Lazy-Prepare Warnings (`patches/2002`):** Retains persistent `b12x` `PreparationSession` lifetimes across GDP prefill and RoCE all-reduce and declares MXFP8 plans across the full multimodal model before profiling (`LAZY_WARNS = 0`).
- **Score-Ranked TP2 NVMe Pre-Staging & Switchless TP3 Open Chains (`csrc/prestage.h`, `csrc/ml5_pager.c`, `third_party/sparknet`):** Prioritizes hot absent experts by router score under `O_DIRECT` pre-staging (**+10.8%** default `pread` C1 at 25.6 tok/s, 120 s boot), while `chain3` quad cut-through + `net-sircl` runs 3-node failover on 2 cables with zero switch (**51.0 tok/s** C1, **120.3 tok/s** 370K C4).
- **Complete Verification:** `79/79` spill-free `sm_121a` cubins (`tests/check_sm121a.sh`), `21/21` GPU container self-checks (`tests/image_check.py`), `585` offline unit tests across 48 suites (0 failed, 0 skipped across Linux `io_uring` + host checks) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

---

## Quick Start (Docker & Podman)

Requires 1–4 NVIDIA DGX Spark GB10 nodes (`arm64`, CUDA 13.0+, Docker + NVIDIA Container Toolkit or Podman with CDI, ConnectX-7 RoCEv2 for multi-node) and official [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) safetensors (not included).

### Build & Run Container Directly (Docker or Podman)

```bash
# Preload pinned vLLM arm64 base image, then build the offline SM 12.1a image from root Dockerfile
# --- Docker ---
docker build --network=none --target p8 -t ml5-spark:latest .
docker run --rm --gpus all --network none -v "$PWD:/ml5:ro" \
  --entrypoint python3 ml5-spark:latest /ml5/tests/image_check.py

# Single-node / per-rank container launch (Docker)
docker run -d --name ml5-spark --init --gpus all --network host --ipc host \
  --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 \
  -v /path/to/model:/model:ro -v ml5-spark-cache:/cache \
  ml5-spark:latest /model --served-model-name mistral-5-flash --port 8000

# --- Podman (CDI) ---
podman build --network=none --target p8 -t ml5-spark:latest .
podman run --rm --device nvidia.com/gpu=all --network none -v "$PWD:/ml5:ro" \
  --entrypoint python3 ml5-spark:latest /ml5/tests/image_check.py

# Single-node / per-rank container launch (Podman CDI; add --security-opt seccomp=unconfined for io_uring TP2)
podman run -d --name ml5-spark --init --device nvidia.com/gpu=all --network host --ipc host \
  --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 \
  -v /path/to/model:/model:ro -v ml5-spark-cache:/cache \
  ml5-spark:latest /model --served-model-name mistral-5-flash --port 8000
```

### Multi-Node Switchless Cluster Launcher (`TP1–TP4`)

```bash
# 1. Edit nodes-ring4.example.json (or nodes-triangle3.example.json) with your cluster IPs & SSH user
# 2. Build, GPU self-check (21/21), and distribute layers across nodes
./build_gb10.sh --local

# 3. Launch your chosen topology (add --pure-bf16-trunk for strict 100% BF16 dense trunk)
./launch.sh --local --tp 4 --port 8000                                        # 4× GB10 switchless ring
./launch.sh --local --tp 3 --chain abd --port 8000                            # 3× GB10 2-cable failover chain
./launch.sh --local --tp 3 --triangle nodes-triangle3.example.json --port 8000
./launch.sh --local --tp 2 --pair ab --port 8000                              # 2× GB10 NVMe SSD (stock seccomp pread)
./launch.sh --local --tp 2 --pair ab --env ML5_PAGER_IO=uring --port 8000     # 2× GB10 NVMe SSD (opt-in io_uring)
./launch.sh --local --tp 1 --host spark-node-a --port 8000                    # 1× GB10 reference mode
```

See [`VERIFY_GB10.md`](VERIFY_GB10.md) for creating TP1/TP2 native expert packs (`./launch.sh pack`), smoke checks (`smoke.py`), and fixed-prompt benchmarks (`bench/run_flash_fixed_ab.sh`).

---

## License & Attribution

- **Upstream & Third-Party Components:** Built on `ml5-spark`, `vLLM`, `getrefined/nemochonk-flash-4x-dgx-spark` (`ring-s8` / `b12x`), `NVIDIA/nccl`, `TileLang`, `christopherowen/dgx-spark-networking` (`Sparknet`, extended with `chain3`), `MiaAI-Lab/NemoChonk-Engine` (Apache-2.0), and `tu95/sparking` (MIT). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
