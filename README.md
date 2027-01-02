<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — combining <strong>row-distributed sparse attention</strong>, a <strong>zero-latency hybrid speculative decoder (<code>MTP + Verbatim &amp; Rename-Aware CopySuffix K&le;6</code> inside FULL CUDA graphs)</strong> with <strong>bit-exact <code>4/4 EXACT_512</code> parity</strong> (<code>0.000000</code> max logprob diff vs autoregressive decoding), <strong>unified speculative KV admission</strong>, <strong>100% native MXFP4 routed experts</strong>, <strong>276/276 Strands active</strong>, and <strong>Pixtral vision always active</strong>. Under a 2,000 MHz clock cap, <code>v1.6.0</code> reaches <strong>4,439 tok/s</strong> cold 100K prefill (<strong>4,492 tok/s</strong> at 51K), <strong>117.2 tok/s</strong> verbatim code-editing, <strong>101.7 tok/s</strong> rename-aware refactoring (<strong>+8.4%</strong> ABBA vs <code>v1.5.0</code>, <strong>2.72×</strong> AR), <strong>74.0 tok/s</strong> prose (peak 75.2), <strong>162.1 tok/s</strong> 8-user decode (4u peak 153.4), and <strong>156.1 tok/s</strong> across 4×92.5K (370K) concurrent contexts on TP4 — plus <strong>3,329 tok/s</strong> 100K PP / <strong>129.3 tok/s</strong> C8 (peak 136.5) on switchless 2-cable TP3 and <strong>1,713 tok/s</strong> 100K PP / <strong>15.7 tok/s</strong> 100K decode on TP2 NVMe SSD <code>io_uring</code>.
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
> - **Cluster & verification:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 200 GbE ConnectX-7 RoCEv2), 0 register spills across all 79 compiled `sm_121a` cubins, **0 lazy-prepare warnings**, **Pixtral vision always active** (6/6 smoke + exact 1.000000 scoring on TP4/TP3/TP2), and **bit-exact `4/4 EXACT_512` parity** (`0` token diffs, `0.000000` max logprob diff across all 2,048 tokens) verified against true autoregressive decoding (`--mtp 0`) on the exact same `v1.6.0` container digest on both TP4 and TP3.

---

## Zero-Latency Hybrid Speculation (`MTP + Verbatim & Rename-Aware CopySuffix K<=6`)

Because Mistral 5 Flash 422B ships with a native Multi-Token Prediction (`MTP`) head and has no public DFlash-2 drafter weights, `v1.6.0` combines **adaptive-depth MTP drafting** with **zero-latency GPU verbatim & lockstep Rename-Aware `CopySuffix`** directly inside `CUDAGraphMode.FULL` (capturing `q = 5, 6, 7` alongside `q = 3, 4` on TP4, and bounded `K = 3` zero-extra-row lockstep streams on TP3/TP2):

- **Lockstep Rename-Aware Refactoring (`VLLM_ML5_COPY_RENAME=1` default ON):** Rank 0 broadcasts rename-substituted token streams (`ml5_copy_streams`, tracking up to 8 concurrent multi-token identifier renames with longest-prefix precedence, lookahead agreement, and bounded reply indexing) in strict lockstep across all TP ranks — zero RoCE/NCCL divergence and isolated `CopyVerifyTelemetry` counters that never perturb MTP acceptance EMAs.
- **Proven live ABBA gains & bit-exact parity:** On deterministic interleaved ABBA refactoring vs `v1.5.0`, `v1.6.0` jumps **93.9 → 101.7 tok/s** (**+8.4%**, `4.71 tok/step`, `-16.0%` GPU steps, **2.72×** AR) and **93.5 → 101.1 tok/s** (**+8.1%**, `4.66 tok/step`, `-17.5%` GPU steps) on TP4, and **64.0 → 65.7 tok/s** (**+2.8%** within `K=3`, **2.37×** AR) on 2-cable TP3 — with **bit-identical SHA-256 outputs** vs true `--mtp 0` autoregressive decoding on every rank. Verbatim code-editing reaches **117.2 tok/s** (`5.83 tok/step`) on TP4 and **66.8 tok/s** on TP3.

---

## Benchmarks

### All 4 Topologies — Deterministic Fixed-Prompt Qualification (`v1.6.0` · 2,000 MHz Cap)

| Setup | Prompt 100K | Decode (1 user) | Decode (4 / 8 users) | 100K Context |
| :--- | ---: | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **4,439 tok/s** | **74.0 tok/s** (117.2 code) | **137.7 / 162.1 tok/s** | **66.2 tok/s** (4/4 370K) |
| **3× GB10 (2-Cable / Triangle)** | **3,329 tok/s** | **52.7 tok/s** (66.8 code) | **103.6 / 129.3 tok/s** | **46.6 tok/s** (4/4 370K) |
| **2× GB10 (NVMe SSD `uring`)** | **1,713 tok/s** | **22.0 tok/s** (pk 28.3) | **31.6 tok/s** (4u, pk 39.4) | **15.7 tok/s** (needle PASS) |
| **1× GB10 (Paged Reference)** | Reference only | Reference only | — | — |

<sub>*Measured 2027-01-02 on the exact `v1.6.0` `sm_121a` image (identical `RootFS.Layers` SHA across all 4 nodes, `0` random nonces, 100% cold KV prefill, `2,000 MHz` cap, `0` preemptions, `6/6` smoke + Pixtral vision PASS on every topology): **TP4** 25K cold 4,421 med / 4,480 peak, 51K cold **4,492** (`4,506` srv), 100K (96.3K) cold **4,439**, C1 prose **74.0 med / 75.2 peak** (`34.45 ms/step`, +2.7% vs `v1.5.0`), C1 code-gen 66.8, C1 code-edit chat 71.2 (+3.2%), C1 code-edit raw **117.2 med / 117.4 peak** (`5.83 tok/step`, +4.5%), Rename-Aware refactor ABBA **101.7 / 101.1 tok/s** (+8.4% / +8.1% vs `v1.5.0`, bit-exact vs AR), C4 137.7 med / **153.4 peak** (`58.80 ms/step`), C8 **162.1 med / 162.5 peak** (`103.24 ms/step`), 100K C1 66.2 tok/s + needle PASS, 117K needle **40.11 s** PASS, 4×92.5K (370K) **4/4 needles** at **156.1 tok/s agg** (`91.09 s` wall, -4.9%), `EXACT_512` **4/4 PASS (`0.000000`)**, vision **0.75 s** warm (`0.88 s` cold), boot 137 s; **TP3** (2-cable `net-sircl` RDMA, zero switch, `0` `pkt_seq_err`) 25K cold 3,395 med / 3,432 peak, 51K cold **3,433**, 100K cold **3,329**, C1 prose **52.7 med / 53.1 peak** (`45.72 ms/step`), C1 code-edit raw **66.8 med / 67.0 peak** (56.3 chat), Rename-Aware lockstep ABBA **65.7 tok/s** (+2.8% on multi-rename order module within `K=3`, 65.4 on shorter breaker module, bit-exact vs AR), C4 103.6 med / 104.1 peak, C8 **129.3 med / 136.5 peak** (+8.2% med vs `v1.5.0`), 100K C1 46.6 tok/s + needle PASS, 117K needle 56.02 s PASS, 4×92.5K (370K) **4/4 needles** (`120.27 s` wall, 122.6 tok/s agg), `EXACT_512` **4/4 PASS (`0.000000`)**, vision **0.97 s** warm, boot 145 s; **TP2** (330/512 resident experts/rank, 66.5 GiB, `ML5_PAGER_IO=uring` with `ML5_PAGER_PREFILL_MIB=96`) cold 100K PP **1,713 tok/s** (+25.2% vs `v1.5.0`), 51K PP **1,998**, 25K PP 1,781 (pk 1,842), C1 prose **22.0 med / 28.3 peak**, C1 code-gen **22.9 med / 25.5 peak**, C4 **31.6 med / 39.4 peak**, 100K C1 **15.7 tok/s** + needle PASS, warm-SLRU rename refactor 26.4–31.2 med / 27.8–33.5 peak (`100` / `83` steps, bit-exact SHA across repeats), vision 3.92 s warm, boot **121 s**. Note: paged NVMe TP2 splits resident-vs-staged MoE accumulation order across SLRU cache states (`2e-6`–`0.03` pre-divergence logprob jitter vs `--mtp 0`) and is validated via `6/6` smoke, exact `1.000000` scoring, and `100K needle PASS`. **TP1 note:** 128 GiB UMA vs ~230 GB native weights (50 GiB ceiling) — reference mode only.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s UMA)

| Stack | Weights | Prompt | 1 user | 4 / 8 users |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.6.0 (4× GB10)** | **Native MXFP4** | **4,492 tok/s** | **74.0 (117.2 code)** | **153.4 pk / 162.1 tok/s** |
| **This Engine v1.6.0 (3× GB10)** | **Native MXFP4** | **3,433 tok/s** | **52.7 (66.8 code)** | **103.6 / 129.3 tok/s** |
| **This Engine v1.6.0 (2× GB10)** | **Native MXFP4** | **1,998 tok/s** | **22.0 (pk 28.3)** | **31.6 tok/s** (4u, pk 39.4) |
| [MiaAI-Lab (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Native MXFP4 | 3,097 tok/s | 62.3 tok/s | 144.9 / 209.4 tok/s |
| [ericlewis (4×)](https://github.com/ericlewis/spark-nemochonk) | Native BF16 | — | 57.5 tok/s | 116.9 tok/s (4u) |
| [getrefined s8 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Native MXFP4 | 2,826 tok/s | 55.0 tok/s | 122.0 tok/s (4u) |
| [BKF-Gitty vLLM (4×)](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | Native BF16 | 2,641 tok/s | 44.2 tok/s | 126.4 tok/s (4u) |
| [JordiPosthumus (3×)](https://github.com/JordiPosthumus/spark-nemochonk) | Native BF12 | — | 35.4 tok/s | 80.8 tok/s (4u) |
| [doryspark (2×)](https://github.com/doryspark/nemochonk-two-sparks) | Native BF16 | 2,042 tok/s | 34.0 tok/s | 97.0 tok/s (4u) |
| [getrefined s25 (4×, switch)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Quant 6-bit | 5,090 tok/s | 81.0 tok/s | 183.0 tok/s (4u) |
| [MiaAI FITQ2 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant 3.5-bit | 6,205 tok/s | 78.0 tok/s | 183.4 / 263.6 tok/s |

<sub>*Verified 2027-01-02 from each public repository and NVIDIA DGX Spark developer forums on identical GB10 silicon (273 GB/s UMA per node). Native MXFP4 rows keep all 512 routed experts untouched in MXFP4 and load dense trunk projections in MXFP8 (`--pure-bf16-trunk` available here). Even capped at 2,000 MHz on a switchless ring, `v1.6.0` leads all published native 4× GB10 stacks on prompt (4,492 tok/s at 51K, 4,439 at 100K), single-user decode (74.0 prose / 75.2 peak / 101.7 rename / 117.2 code), and 4×92.5K long-context throughput (156.1 tok/s, 4/4 needles), while 3× GB10 over open 2-cable chains hits 3,433 tok/s 51K PP, 52.7 tok/s C1 (66.8 code), and 129.3 tok/s C8 (136.5 peak) with zero switch. `getrefined s25` (published 2027-01-02, uncapped 200G switch) uses 6-bit rounded decode weights (+0.55% / +0.26% PPL loss) or optional 15 GB 4/5-bit GPTQ decode codes (90.0 C1, +0.32% decode PPL loss). Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, `TensorFold`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2027-01-02.*</sub>

---

## Key Optimizations

- **Lockstep Rename-Aware `CopySuffix` (`ml5_spark/copy_verify.py`, `patches/2202`, `VLLM_ML5_COPY_RENAME=1`):** Rank-0 broadcasts multi-identifier rename-substituted draft streams (`ml5_copy_streams`) into captured deterministic CUDA graphs across TP4 (`K<=6`), TP3 (`K=3`), and TP2 (`K=3`) with isolated `CopyVerifyTelemetry` — boosting refactoring decode **+8.4%** (`101.7 tok/s`, `2.72×` AR) on TP4 and **+2.8%** (`65.7 tok/s`) on 2-cable TP3 with bit-identical SHA-256 parity.
- **Unified Speculative KV Admission & Terminal-Prefill Relief (`patches/2201`, upstream vLLM `#75724` + `#77406`):** Accounts for full-sequence lookahead, sole-owner recyclable prefix blocks, and hybrid Mamba/attention block boundaries during admission while skipping redundant decode-step reservations on `max_tokens=1` and terminal requests.
- **Opt-In Zero-Overhead Timeline Sync Probe (`ml5_spark/sync_probe.py`, `patches/2203`, `ML5_TRACE_SYNC_GAP=1`):** Default OFF (`0` allocations / `0` CUDA events). Live 60 s micro-traces across 850–900 steps confirmed inter-step GPU gaps of just **0.127 ms p50 / 0.212 ms p95** on TP4 (`0.31%` of step) and **0.114 ms p50 / 0.192 ms p95** on 2-cable TP3 (`0.20%` of step), with `0` dropped events.
- **Row-Distributed Sparse Attention (`patches/2101`, `VLLM_ML5_ROW_ATTENTION=1`):** Local-row full-head DSA prefill eliminating output reduce-scatter (**4,439 tok/s** TP4 and **3,329 tok/s** 2-cable TP3 cold 100K PP; **156.1 tok/s** TP4 `4×92.5K` `4/4` needles).
- **Bounded `io_uring` NVMe Prefill, Deterministic `tiny_decode`, L2-Streaming Strands & Switchless TP3 (`csrc/ml5_pager.c`, `csrc/ml5_strands.cu`, `patches/2001–2103`, `third_party/sparknet`):** `ML5_PAGER_PREFILL_MIB=96` bounded NVMe paging (**1,713 tok/s** TP2 cold 100K PP, **15.7 tok/s** 100K decode), single-writer deterministic `tiny_decode` (`4/4 EXACT_512 0.000000` on TP4 & TP3), `276/276` `<=64`-reg `ld.global.cs` Strands (`0` spills / 79 cubins, `LAZY_WARNS=0`), and 2-cable `net-sircl` TP3 failover.
- **Complete Verification:** `79/79` spill-free `sm_121a` cubins (unchanged `0 B csrc/` diff), `21/21` GPU container self-checks (`tests/image_check.py`), and `647` offline unit tests across 55 suites (`0` failed, `0` skipped across macOS Clang ASan/UBSan/TSan + Linux `io_uring` suites) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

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

- **Upstream & Third-Party Components:** Built on `ml5-spark`, `vLLM` (including `#74688`, `#75724`, `#77406`), `getrefined/nemochonk-flash-4x-dgx-spark` (`ring-s8` / `b12x`, row-distributed sparse attention), `jesdga95/basalt` (MIT `RenameSuffixTracker` adapted in `ml5_spark/copy_verify.py`), `NVIDIA/nccl`, `TileLang`, `christopherowen/dgx-spark-networking` (`Sparknet`, extended with `chain3`), `MiaAI-Lab/NemoChonk-Engine` (Apache-2.0), `PlusTen-AI/Mistral-5-Flash-TP2` (Apache-2.0), and `tu95/sparking` (MIT). Full details and copyright notices in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** (`Copyright (c) 2026-2027 PwnPeter`) and the upstream projects under Apache-2.0 Section 4(c)–(d).
