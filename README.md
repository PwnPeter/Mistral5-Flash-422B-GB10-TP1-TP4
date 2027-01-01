<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — combining <strong>row-distributed sparse attention</strong>, a <strong>zero-latency hybrid speculative decoder (<code>MTP + CopySuffix K&le;6</code> inside FULL CUDA graphs)</strong> with <strong>bit-exact <code>4/4 EXACT_512</code> parity</strong> (<code>0.000000</code> max logprob diff vs autoregressive decoding), <strong>100% native MXFP4 routed experts</strong>, <strong>276/276 Strands active</strong>, and <strong>Pixtral vision always active</strong>. Under a 2,000 MHz clock cap, <code>v1.5.0</code> reaches <strong>4,405 tok/s</strong> cold 100K prefill (+20.9%, <strong>4,483 tok/s</strong> at 51K), <strong>112.2 tok/s</strong> code-editing (<strong>72.1 med</strong> / 72.9 peak prose), <strong>148.3 / 162.4 tok/s</strong> (4 / 8 users, peak 168.0), and <strong>67.2 tok/s</strong> decode at 100K context on TP4 — plus <strong>3,296 tok/s</strong> 100K PP / <strong>52.3 tok/s</strong> prose (66.3 code) on switchless 2-cable TP3 and <strong>1,369 tok/s</strong> 100K PP (+54.7% <code>io_uring</code>) on TP2 NVMe SSD.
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
> - **Cluster & verification:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 200 GbE ConnectX-7 RoCEv2), 0 register spills across all 79 compiled `sm_121a` cubins, **0 lazy-prepare warnings**, **Pixtral vision always active** (6/6 smoke + exact 1.000000 scoring), and **bit-exact `4/4 EXACT_512` parity** (`0` token diffs, `0.000000` max logprob diff) verified against true autoregressive decoding (`--mtp 0`) on the exact same container digest on both TP4 and TP3.

---

## Zero-Latency Hybrid Speculation (`MTP + CopySuffix K<=6`)

Because Mistral 5 Flash 422B ships with a native Multi-Token Prediction (`MTP`) head and has no public DFlash-2 drafter weights, this engine combines **adaptive-depth MTP drafting** with **zero-latency GPU `CopySuffix K<=6`** directly inside `CUDAGraphMode.FULL` (capturing verification query lengths `q = 5, 6, 7` alongside `q = 3, 4`):

- **Zero switch overhead & isolated telemetry:** On prose, reasoning, and multi-user traffic, adaptive MTP drafts dynamically (with `[THINK]`/`[/THINK]` boundary hysteresis). The moment a 16-token suffix match appears in code editing, refactors, or structured templates, `CopySuffix` seamlessly promotes up to **6 verified tokens per step** inside the captured FULL CUDA graph while tracking `CopyVerifyTelemetry` separately from MTP's acceptance EMA.
- **Proven live gain & exact parity:** Reaches **112.2 tok/s** (`5.42` tokens/step) on TP4 code-editing (**+56%** over prose) and **66.3 tok/s** on TP3, while passing **`4/4 EXACT_512` (`0.000000` max logprob diff)** vs autoregressive `--mtp 0` on both TP4 and TP3.

---

## Benchmarks

### All 4 Topologies — Deterministic Fixed-Prompt Qualification (`v1.5.0` · 2,000 MHz Cap)

| Setup | Prompt 100K | Decode (1 user) | Decode (4 / 8 users) | 100K Context |
| :--- | ---: | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **4,405 tok/s** | **72.1 tok/s** (112.2 code) | **148.3 / 162.4 tok/s** | **67.2 tok/s** (4/4 370K) |
| **3× GB10 (2-Cable / Triangle)** | **3,296 tok/s** | **52.3 tok/s** (66.3 code) | **109.3 / 119.5 tok/s** | **51.6 tok/s** (4/4 370K) |
| **2× GB10 (NVMe SSD)** | **1,369 tok/s** (`uring`) | **22.6 tok/s** (`pread`, pk 27.6) | **30.6 tok/s** (`uring`, pk 38.2) | **9.1 tok/s** (needle PASS) |
| **1× GB10 (Paged Reference)** | Reference only | Reference only | — | — |

<sub>*Measured 2027-01-01 on the exact `v1.5.0` `sm_121a` image (identical `RootFS.Layers` SHA across all 4 nodes, `0` random nonces, 100% cold KV prefill, `2,000 MHz` cap, `0` preemptions, `6/6` smoke + Pixtral vision PASS on every topology): **TP4** 25K cold 4,439 med / 4,482 peak (+13.2% vs `v1.4.0`), 51K cold 4,483 (+16.3%), 100K (96.3K) cold 4,405 (+20.9%, +17.9% vs same-clock `v1.4.0` control at 3,736), C1 prose 72.1 med / 72.9 peak (34.15 ms/step, +7.4% med), C1 code-gen 66.4, C1 code-edit chat 69.0, C1 code-edit raw 112.2 med / 112.4 peak (`CopySuffix K<=6`, 48.32 ms/step, 5.42 tok/step), C4 148.3 med / 150.3 peak (+12.7% med), C8 162.4 med / 168.0 peak (106.7 ms/step), 100K C1 67.2 tok/s (+10.6%) + needle PASS, 117K needle 46.47 s PASS, 4×92.5K (370K) 4/4 needles at 152.6 tok/s agg (+11.1%, 95.8 s wall -19.8%), `EXACT_512` **4/4 PASS (`0.000000`)**, vision 0.77 s warm, boot 139 s; **TP3** (2-cable `net-sircl` RDMA, no switch) 25K cold 3,368 med / 3,404 peak (+10.1%), 51K cold 3,409 (+11.6%), 100K cold 3,296 (+13.3%, +12.2% vs same-container `VLLM_ML5_ROW_ATTENTION=0` at 2,937), C1 prose 52.3 med / 52.3 peak (+3.4%), C1 code-edit 66.3 raw (55.9 chat), C4 109.3 med / 110.4 peak (+7.2%), C8 119.5 med / 125.9 peak (+2.5%), 100K C1 51.6 tok/s (+3.3%) + needle PASS, 117K needle 55.26 s (-7.8%) PASS, 4×92.5K (370K) 4/4 needles at 122.7 tok/s agg (121.9 s wall -11.0%), `EXACT_512` **4/4 PASS (`0.000000`)**, vision 0.98 s warm, boot 144–153 s (-11 to -20 s); **TP2** (325/512 resident experts/rank, 65.5 GiB): opt-in `ML5_PAGER_IO=uring` (`--security-opt seccomp=unconfined`, `ML5_PAGER_PREFILL_MIB=96` + tiered idle backoff) delivers **1,369 tok/s** cold 100K PP (**+54.7%** vs `v1.4.0` `uring` 885 and **+41.5%** vs same-clock `pread` 967, balanced `[8400, 8521]` across both rings, max 50 in-flight), 1,925 cold 51K PP, 30.6 med / **38.2 peak** C4 (+9.4% peak), 21.3 med / 26.2 peak code-gen, 20.5 med / 26.1 peak C1 prose, 6.8 tok/s 100K decode + needle PASS, vision **3.09 s** (-18.0%); default stock-seccomp `pread` delivers **22.6 med / 27.6 peak** C1 prose, 1,975 cold 51K PP, 30.3 med / 34.6 peak C4, **9.1 tok/s** 100K decode (+21.1%) + needle PASS, vision 3.71 s, warm-cache boot 142 s. **TP1 note:** 128 GiB UMA vs ~230 GB native weights (50 GiB resident expert ceiling) — provided as a reference mode only.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s UMA)

| Stack | Weights | Prompt | 1 user | 4 / 8 users |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.5.0 (4× GB10)** | **Native MXFP4** | **4,483 tok/s** | **72.1 (112.2 code)** | **148.3 / 162.4 tok/s** |
| **This Engine v1.5.0 (3× GB10)** | **Native MXFP4** | **3,409 tok/s** | **52.3 (66.3 code)** | **109.3 / 119.5 tok/s** |
| **This Engine v1.5.0 (2× GB10)** | **Native MXFP4** | **1,975 tok/s** | **22.6 (pk 27.6)** | **30.6 tok/s** (4u, pk 38.2) |
| [MiaAI-Lab (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Native MXFP4 | 3,097 tok/s | 62.3 tok/s | 144.9 / 209.4 tok/s |
| [ericlewis (4×)](https://github.com/ericlewis/spark-nemochonk) | Native BF16 | — | 57.5 tok/s | 116.9 tok/s (4u) |
| [getrefined s8 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Native MXFP4 | 2,826 tok/s | 55.0 tok/s | 122.0 tok/s (4u) |
| [BKF-Gitty vLLM (4×)](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | Native BF16 | 2,641 tok/s | 44.2 tok/s | 126.4 tok/s (4u) |
| [JordiPosthumus (3×)](https://github.com/JordiPosthumus/spark-nemochonk) | Native BF12 | — | 35.4 tok/s | 80.8 tok/s (4u) |
| [doryspark (2×)](https://github.com/doryspark/nemochonk-two-sparks) | Native BF16 | 2,042 tok/s | 34.0 tok/s | 97.0 tok/s (4u) |
| [getrefined s23 (4×, switch)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Quant 6-bit | 4,130 tok/s | 80.0 tok/s | 180.0 tok/s (4u) |
| [MiaAI FITQ2 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant 3.5-bit | 6,205 tok/s | 78.0 tok/s | 183.4 / 263.6 tok/s |

<sub>*Verified 2027-01-01 from each public repository and NVIDIA DGX Spark developer forums on identical GB10 silicon (273 GB/s UMA per node). Native MXFP4 rows keep all 512 routed experts untouched in MXFP4 and load dense trunk projections in MXFP8 (`--pure-bf16-trunk` available here). Even capped at 2,000 MHz on a switchless ring, `v1.5.0` leads all published native 4× GB10 stacks on prompt (4,483 tok/s at 51K, 4,405 at 100K — surpassing even uncapped switched `getrefined s23` at 4,130 @ 46K / 3,790 @ 120K), single-user decode (72.1 prose / 72.9 peak / 112.2 code), and 4-user decode (148.3 vs 144.9), while 3× GB10 over open 2-cable chains hits 3,409 tok/s 51K PP and 52.3 tok/s C1 (66.3 code) with zero switch. Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, `TensorFold`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2027-01-01.*</sub>

---

## Key Optimizations

- **Row-Distributed Sparse Attention (`patches/2101`, `VLLM_ML5_ROW_ATTENTION=1` default on TP4 & TP3 MXFP8):** Each rank processes its local SP-residual token rows across all 64 attention heads (stripping TP3 silent heads in `FullHeads.fill`) with one compact KV/indexer all-gather, exact sliced `causal_lengths` (`query_tail`), and zero output reduce-scatter — boosting cold 100K prefill **+20.9%** on TP4 (**4,405 tok/s**) and **+13.3%** on 2-cable TP3 (**3,296 tok/s**), while cutting 4×92.5K (370K) wall time **-19.8%** on TP4.
- **Bounded `io_uring` Prefill & Tiered Idle Backoff (`csrc/ml5_pager.c`, `ML5_PAGER_PREFILL_MIB=96`):** Caps NVMe prefill in-flight window to 96 MiB with dynamic two-ring work-stealing, deadlock-free large-piece admission, and 20× tiered idle backoff (`20 ms` hot spin → `50 µs` / `250 µs` / `1 ms`) — eliminating TP2 100K `io_uring` queue overflow (**1,369 tok/s** 100K PP, **+54.7%** vs `v1.4.0` `io_uring`, **+41.5%** vs same-clock `pread`, vision **3.09 s** `-18%`).
- **Single-Writer Deterministic `tiny_decode` & `4/4 EXACT_512` Parity (`patches/2004`, `patches/2005`, `patches/2102`):** Eliminates cross-CTA atomics across `M=1..8` on TP4, TP3, and TP2-paged, adds upstream vLLM PR `#74688` empty-residual target-support resampling fallback, and proves **`0.000000` max logprob diff** across all 2,048 tokens vs `--mtp 0` on both TP4 and TP3.
- **FULL-Graph `CopySuffix K<=6`, Isolated Telemetry & Native Down-Projection Contract (`patches/2001`, `patches/2003`, `patches/2103`, `csrc/ml5_native_w2.cuh`):** Captures `q = 5, 6, 7` in `CUDAGraphMode.FULL` (**112.2 tok/s** TP4 / **66.3 tok/s** TP3 code-edit), separates `CopyVerifyTelemetry` from MTP depth EMAs, and formalizes the `4.06M`-coordinate `b12x` native down-projection tile layout.
- **L2-Preserving `ld.global.cs` Strands, Zero Lazy Warnings & Switchless TP3 Open Chains (`csrc/ml5_strands.cu`, `patches/2002`, `third_party/sparknet`):** Zero-register `ld.global.cs.*` weight streaming with `<= 64` regs and `0` spills across all 79 `sm_121a` cubins, persistent `b12x` `PreparationSession` (`LAZY_WARNS = 0`), and `chain3` + `net-sircl` 3-node failover on 2 cables with zero switch.
- **Complete Verification:** `79/79` spill-free `sm_121a` cubins (`tests/check_sm121a.sh`), `21/21` GPU container self-checks (`tests/image_check.py`), `602` offline unit tests across 52 suites (`0` failed, `0` skipped across Linux `io_uring` + Clang ASan/UBSan/TSan host suites) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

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

- **Upstream & Third-Party Components:** Built on `ml5-spark`, `vLLM`, `getrefined/nemochonk-flash-4x-dgx-spark` (`ring-s8` / `b12x`, row-distributed sparse attention, vLLM `#74688`), `NVIDIA/nccl`, `TileLang`, `christopherowen/dgx-spark-networking` (`Sparknet`, extended with `chain3`), `MiaAI-Lab/NemoChonk-Engine` (Apache-2.0), `PlusTen-AI/Mistral-5-Flash-TP2` (Apache-2.0), and `tu95/sparking` (MIT). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
