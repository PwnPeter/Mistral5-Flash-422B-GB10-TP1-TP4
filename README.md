<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native target weights</strong>, <strong>276/276 Strands active</strong>, and <strong>Pixtral vision always active</strong>. In deterministic fixed-prompt benchmarks at a 2,000 MHz clock cap, <code>v1.3.0</code> reaches <strong>3,953 tok/s</strong> cold 25K prefill, <strong>73.9 tok/s</strong> (1 user, <strong>+11.8%</strong> vs <code>v1.2.0</code>, peak 75.5), <strong>139.5 tok/s</strong> (4 users, <strong>+5.1%</strong>, peak 151.6), and <strong>117K needle recall in 44.52 s</strong> on TP4 — plus <strong>108.2 tok/s</strong> (+9.0%) TP3 4-user decode over 2-cable open chains, and <strong>26.1 tok/s</strong> (+13.6%) TP2 single-user decode with predictive pre-staging.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#switchless-tp3-triangle--2-cable-chain">TP3 Failover</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on NVIDIA DGX Spark GB10" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured well below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all 4 GB10 nodes vs 3,003 MHz stock boost (**-33.4%**). Stock uncapped GB10 clusters run even faster on prefill and compute.
> - **Cluster & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 200 GbE ConnectX-7 RoCEv2), 0 register spills across all CUDA libraries, **100% native target weights** (all 512 routed experts untouched in native MXFP4 and target `lm_head` in bit-exact lossless `BF12+CSR`; dense trunk projections loaded in MXFP8 by default with `--pure-bf16-trunk` available for pure BF16), **276/276 Strands active**, and **Pixtral vision always active** (6/6 smoke + exact 1.000000 scoring).
> - **Zero-noise fixed-prompt methodology:** Every `v1.3.0` measurement comes from the deterministic fixed-prompt harness (`2026-12-31`, 0 random nonces, 100% cold KV prefill, `SM_load = 1,989 MHz`, `0 ms` thermal throttle across all active nodes, live container `RootFS.Layers` digest verified).

---

## Switchless TP3 (Triangle & 2-Cable Chain)

This engine runs **TP3 natively on both a 3-cable switchless triangle** (`oneshot-direct`, comparable to [`JordiPosthumus/spark-nemochonk`](https://github.com/JordiPosthumus/spark-nemochonk)) **and any open 2-cable daisy-chain** (`A–B–D`, `C–A–B`, `B–D–C`, `D–C–A`) via our `oneshot-chain3` quad cut-through transport and `net-sircl` ConnectX-7 hardware relay. If one Spark in a switchless 4-node ring goes offline, the remaining 3 nodes keep serving immediately with zero switch and zero recabling at **3,074 tok/s** cold prompt, **49.6 tok/s** (1 user, **+2.5%** vs `v1.2.0`), **108.2 tok/s** (4 users, **+9.0%** vs `v1.2.0`, peak 111.0), and **57.35 s** 117K needle recall.

---

## Benchmarks

### All 4 Topologies — Fixed-Prompt Qualification (`v1.3.0` · 2,000 MHz Cap · 100% Native)

| Setup | Prompt (25K) | Decode (1 user) | Decode (4 users) | 100K Context |
| :--- | ---: | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **3,953 tok/s** | **73.9 tok/s** | **139.5 tok/s** | **44.52 s** |
| **3× GB10 (2-Cable / Triangle)** | **3,074 tok/s** | **49.6 tok/s** | **108.2 tok/s** | **57.35 s** |
| **2× GB10 (SLRU + Pre-Stage)** | **1,880 tok/s** | **26.1 tok/s** | **43.6 tok/s** | — |
| **1× GB10 (Paged Reference)** | Reference only | Reference only | — | — |

<sub>*Measured 2026-12-31 on the exact `v1.3.0` build using deterministic fixed-prompt prose benchmarks (0 random nonces, 100% cold KV prefill, `SM_load = 1,989 MHz`, `0 ms` thermal throttle) vs `v1.2.0`: **TP4** 25K cold prefill 3,953 tok/s (server 3,964, peak 3,985, 6.73 s), C1 73.9 median / 75.5 peak (35.2 ms/step, +11.8% vs 66.1), C4 139.5 median / 151.6 peak (59.1 ms/step, +5.1% vs 132.7), 117K needle PASS in 44.52 s (-0.35 s), boot 137 s (-16 s); **TP3** (2-cable `net-sircl` RDMA) 25K cold 3,074 tok/s (server 3,079), C1 49.6 median / 50.0 peak (54.1 ms/step, +2.5% vs 48.3), C4 108.2 median / 111.0 peak (76.6 ms/step, +9.0% vs 99.3), 117K needle PASS in 57.35 s (-1.53 s), boot 146 s (-17 s); **TP2** (`io_uring` row above) 25K cold 1,880 tok/s (peak 2,032, +5.7%), C1 26.1 median / 28.5 peak (+13.6% vs 23.0), C4 43.6 median / 47.0 peak (+1.8%), boot 122 s (-14 s); **`pread` mode** (`ML5_PAGER_IO=pread`) delivers 44.6 median / 47.5 peak C4 (+4.2% vs 42.8), 23.1 C1, 1,774 PP, 68 GiB resident experts/rank, boot 130 s. **TP1 note:** a single GB10 has 128 GiB UMA for ~230 GB of native weights, so standalone NVMe-paged TP1 is provided as a reference mode only.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Weights | Prompt | 1 user | 4 users |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.3.0 (4× GB10)** | **Native MXFP4** | **3,953 tok/s** | **73.9 tok/s** | **139.5 tok/s** |
| **This Engine v1.3.0 (3× GB10)** | **Native MXFP4** | **3,074 tok/s** | **49.6 tok/s** | **108.2 tok/s** |
| [MiaAI-Lab (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Native MXFP4 | 3,097 tok/s | 62.3 tok/s | 144.9 tok/s |
| [ericlewis (4×)](https://github.com/ericlewis/spark-nemochonk) | Native BF16 | — | 57.5 tok/s | 116.9 tok/s |
| [getrefined s8 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Native MXFP4 | 2,826 tok/s | 55.0 tok/s | 122.0 tok/s |
| [cswenor Flare (4×)](https://github.com/cswenor/mistral5-flash-4x-dgx-spark-flare) | Native MXFP4 | 2,922 tok/s | 44.6 tok/s | 111.4 tok/s |
| [BKF-Gitty vLLM (4×)](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | Native BF16 | 2,641 tok/s | 44.2 tok/s | 126.4 tok/s |
| [JordiPosthumus (3×)](https://github.com/JordiPosthumus/spark-nemochonk) | Native BF12 | — | 35.4 tok/s | 80.8 tok/s |
| [doryspark (2×)](https://github.com/doryspark/nemochonk-two-sparks) | Native BF16 | 2,042 tok/s | 34.0 tok/s | 97.0 tok/s |
| [MiaAI FITQ2 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant 3.5-bit | 6,205 tok/s | 78.0 tok/s | 183.4 tok/s |
| [getrefined s20 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Quant 6-bit | 3,360 tok/s | 73.0 tok/s | 168.0 tok/s |
| [PlusTen-AI (2×)](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) | Quant 3.5-bit | 2,826 tok/s | 47.7 tok/s | 99.6 tok/s |
| [Relay-Engine (1×)](https://github.com/deathbyorderfill/Relay-Engine) | Quant 2-bit | 1,280 tok/s | 46.0 tok/s | — |

<sub>*Verified 2026-12-31 from each public repository and NVIDIA DGX Spark developer forums on identical GB10 silicon (273 GB/s UMA per node). Native MXFP4 rows (This Engine, MiaAI-Lab, getrefined s8, cswenor Flare) keep all 512 routed experts untouched in native MXFP4 and load dense trunk layers in MXFP8 (`--pure-bf16-trunk` available here). Even under a 2,000 MHz clock cap, `v1.3.0` leads all published native 4× GB10 stacks on cold prompt (3,953 tok/s) and single-user decode (73.9 tok/s — even ahead of uncapped 6-bit quantized `getrefined s20` at 73.0 tok/s), and leads 3× GB10 at 49.6 tok/s (1u) / 108.2 tok/s (4u). Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, `TensorFold`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2026-12-31.*</sub>

---

## Key Optimizations

- **64-Register `SM 12.1a` Strands & Fused GDP Decode Prep (`csrc/ml5_strands.cu`, `csrc/dependent_load.cuh`, `ml5_spark/launch.py`):** Restores `<= 64` registers on both `K=5632` and `K=2816` split-K Strands kernels for full 2× warp occupancy with zero spills, enforces PDL-safe coherent `ld.global.ca` loads across all 53 Strands + 10 mixer variants, and enables fused `gdn_decode_prep` across all 40 GDP layers by default.
- **Q2 Draft LM-Head Screening + Exact Native `BF12+CSR` Shortlist Rescoring (`csrc/ml5_sm121.cu`, `ml5_spark/draft.py`):** Extends draft screening to `M=1..16` (covering C1–C16 with zero extra RAM), rescores each shard's top-32 candidates against the exact native `BF12+CSR` target head, and exchanges a compact `256 B × M` Sparknet one-shot packet.
- **Lossless GPU CopySuffix & Thinking-Boundary Depth Control (`csrc/ml5_sm121.cu`, `ml5_spark/sm121.py`, `ml5_spark/depth.py`):** 40-register zero-spill CUDA C++ `ml5_copy_suffix` scans each request's GPU token history in TP lockstep for both greedy and sampled decoding (exact verifier logits), paired with 1.5% depth hysteresis and fast `[THINK]`/`[/THINK]` regime-shift adaptation — lifting TP4 C1 **+11.8%** (73.9 tok/s) and TP4 C4 **+5.1%** (139.5 tok/s, peak 151.6).
- **2-Cable `chain3` Quad Cut-Through & Packed FFN Overlap (`third_party/sparknet`, `ml5_spark/spatial.py`):** Single-doorbell 4-chunk cut-through forwarding (`8 KiB` split / `64 KiB` quad) plus packed MXFP8 FFN all-gather (`-48.4%` wire traffic vs BF16) and doorbell-first shared-expert overlap — lifting TP3 4-user decode **+9.0%** (108.2 tok/s) and cutting 117K needle latency by **1.53 s**.
- **TP2 Next-MoE Predictive `O_DIRECT` Pre-Staging & Release-Only Strands (`csrc/prestage.h`, `csrc/ml5_pager.c`, `ml5_spark/pager.py`):** Runs the next MoE's router inside `ml5_ask_for_experts` and pre-stages likely misses via 4 yielding `O_DIRECT` threads over our 8-way SLRU pager, alongside fused direct-2 RoCE+mixer and release-only Strands (freeing ~300–500 MiB UMA/rank) — lifting TP2 `io_uring` C1 **+13.6%** (26.1 tok/s, peak 28.5), PP **+5.7%** (1,880 tok/s), and `pread` C4 **+4.2%** (44.6 tok/s).
- **Exact Fidelity & Offline Verification:** 6/6 Pixtral vision smoke, exact 1.000000 scoring, 117K needle recall PASS on TP4 and TP3, 21/21 GPU container self-checks PASS, and 537 offline unit tests across 43 suites (0 skipped; Linux with `io_uring`) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

---

## Quick Start

Requires 1–4 NVIDIA DGX Spark GB10 nodes (`arm64`, CUDA 13.0+, Docker + NVIDIA Container Toolkit, ConnectX-7 RoCEv2 for multi-node) and official [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) safetensors (not included).

```bash
# 1. Edit nodes-ring4.example.json (or nodes-triangle3.example.json) with your cluster IPs & SSH user
# 2. Build and GPU-self-check the offline SM 12.1a image (preload the pinned vLLM base image first)
./build_gb10.sh --local

# 3. Launch your chosen topology (4-node ring, 3-node open chain/triangle, 2-node pair, or standalone)
./launch.sh --local --tp 4 --port 8000                          # 4× GB10 switchless ring
./launch.sh --local --tp 3 --chain abd --port 8000              # 3× GB10 2-cable failover chain
./launch.sh --local --tp 3 --triangle nodes-triangle3.example.json --port 8000
./launch.sh --local --tp 2 --pair ab --env ML5_PAGER_IO=uring --port 8000
./launch.sh --local --tp 1 --host spark-node-a --env ML5_PAGER_IO=uring --port 8000
```

See [`VERIFY_GB10.md`](VERIFY_GB10.md) for creating TP1/TP2 native expert packs (`./launch.sh pack`), smoke checks (`smoke.py`), and fixed-prompt benchmarks (`bench/run_flash_fixed_ab.sh`).

---

## License & Attribution

- **Upstream & Third-Party Components:** Built on `ml5-spark`, `vLLM`, `getrefined/nemochonk-flash-4x-dgx-spark` (`ring-s8` / `b12x`), `NVIDIA/nccl`, `TileLang`, and `christopherowen/dgx-spark-networking` (`Sparknet`, extended with `chain3`). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
