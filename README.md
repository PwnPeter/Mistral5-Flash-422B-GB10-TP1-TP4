<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native target weights</strong>, <strong>276/276 Strands active</strong>, and <strong>Pixtral vision always active</strong>. In zero-noise fixed-prompt A/B at a 2,000 MHz cap, <code>v1.2.0</code> delivers <strong>3,922 tok/s</strong> cold 25K prefill, <strong>66.1 tok/s</strong> (1 user, peak 69.0), <strong>132.7 tok/s</strong> (4 users, <strong>+3.2%</strong> vs <code>v1.1.0</code>), and <strong>117K needle recall in 44.87 s</strong> on TP4 — plus <strong>+6.4%</strong> TP3 single-user decode across 2-cable chains and 3-cable triangles, and <strong>+7.8%</strong> TP2 4-user decode via a new 8-way SLRU expert pager.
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
> - **Cluster & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 200 GbE ConnectX-7 RoCEv2), 0 register spills, **100% native target weights** (all 512 routed experts untouched in native MXFP4; dense trunk projections loaded in MXFP8 by default with `--pure-bf16-trunk` available for pure BF16), **276/276 Strands active**, and **Pixtral vision always active** (6/6 smoke + exact 1.000000 scoring).
> - **Zero-noise fixed-prompt methodology:** All `v1.2.0` vs `v1.1.0` numbers come from the same-night (`2026-12-30`) deterministic fixed-prompt A/B harness (0 random nonces, 100% cold KV prefill, thermal-gated across all nodes, live container digest verified) — never mixed with earlier random-nonce runs.

---

## Switchless TP3 (Triangle & 2-Cable Chain)

This engine runs **TP3 natively on both a 3-cable switchless triangle** (`oneshot-direct`, comparable to [`JordiPosthumus/spark-nemochonk`](https://github.com/JordiPosthumus/spark-nemochonk)) **and any open 2-cable daisy-chain** (`A–B–D`, `C–A–B`, `B–D–C`, `D–C–A`) via our `oneshot-chain3` Sparknet transport and `net-sircl` ConnectX-7 hardware relay. If one Spark in a switchless 4-node ring goes offline, the remaining 3 nodes keep serving immediately with zero switch and zero recabling at **3,099 tok/s** prompt speed, **48.3 tok/s** (1 user, **+6.4%** vs `v1.1.0`), **99.3 tok/s** (4 users), and **58.88 s** 117K needle recall.

---

## Benchmarks

### All 4 Topologies — Fixed-Prompt A/B (`v1.2.0` · 2,000 MHz Cap · 100% Native)

| Setup | Prompt (25K) | Decode (1 user) | Decode (4 users) | 100K Context |
| :--- | ---: | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **3,922 tok/s** | **66.1 tok/s** | **132.7 tok/s** | **44.87 s** |
| **3× GB10 (2-Cable / Triangle)** | **3,099 tok/s** | **48.3 tok/s** | **99.3 tok/s** | **58.88 s** |
| **2× GB10 (8-Way SLRU Paged)** | **1,779 tok/s** | **23.0 tok/s** | **42.8 tok/s** | — |
| **1× GB10 (Paged Reference)** | Reference only | Reference only | — | — |

<sub>*Measured 2026-12-30 on the exact `v1.2.0` commit using deterministic fixed-prompt prose benchmarks (0 random nonces, 100% cold KV prefill) against same-night `v1.1.0`: **TP4** 25K cold prefill 3,922 tok/s (server 3,934 tok/s, 6.79 s vs 3,905 in `v1.1.0`), C1 66.1 median / 69.0 peak (37.6 ms/step), C4 132.7 median / 142.3 peak (63.5 ms/step, +3.2% vs 128.7), 117K needle PASS in 44.87 s (~2,609 tok/s effective E2E, -0.85 s vs 45.72 s); **TP3** 25K cold 3,099 tok/s (server 3,105), C1 48.3 median (56.0 ms/step, +6.4% vs 45.4), C4 99.3 median (81.7 ms/step vs 82.6), 117K needle PASS in 58.88 s (-2.18 s vs 61.06 s); **TP2** 25K cold 1,779 tok/s (server 1,781 vs 1,772), C1 23.0 median (77.9 ms/step, +4.9% vs 21.9), C4 42.8 median (146.7 ms/step, -16.9% step latency, +7.8% vs 39.7). **TP1 note:** a single GB10 has 128 GiB UMA for ~230 GB of native weights, so standalone NVMe-paged TP1 is provided as a reference mode only; TP2, TP3, or TP4 is recommended for serving.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Weights | Prompt | 1 user | 4 users |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.2.0 (4× GB10)** | **Native MXFP4** | **3,922 tok/s** | **66.1 tok/s** | **132.7 tok/s** |
| **This Engine v1.2.0 (3× GB10)** | **Native MXFP4** | **3,099 tok/s** | **48.3 tok/s** | **99.3 tok/s** |
| [MiaAI-Lab (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Native MXFP4 | 3,097 tok/s | 62.3 tok/s | 144.9 tok/s |
| [ericlewis (4×)](https://github.com/ericlewis/spark-nemochonk) | Native BF16 | — | 57.5 tok/s | 116.9 tok/s |
| [getrefined s8 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Native MXFP4 | 2,826 tok/s | 55.0 tok/s | 122.0 tok/s |
| [cswenor Flare (4×)](https://github.com/cswenor/mistral5-flash-4x-dgx-spark-flare) | Native MXFP4 | 2,922 tok/s | 44.6 tok/s | 111.4 tok/s |
| [BKF-Gitty vLLM (4×)](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | Native BF16 | 2,641 tok/s | 44.2 tok/s | 126.4 tok/s |
| [JordiPosthumus (3×)](https://github.com/JordiPosthumus/spark-nemochonk) | Native BF12 | — | 35.4 tok/s | 80.8 tok/s |
| [doryspark (2×)](https://github.com/doryspark/nemochonk-two-sparks) | Native BF16 | 2,042 tok/s | 34.0 tok/s | 97.0 tok/s |
| [MiaAI FITQ2 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant 3.5-bit | 6,205 tok/s | 78.0 tok/s | 183.4 tok/s |
| [getrefined s20 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Quant 6-bit | 3,060 tok/s | 70.0 tok/s | 155.0 tok/s |
| [PlusTen-AI (2×)](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) | Quant 3.5-bit | 2,826 tok/s | 47.7 tok/s | 99.6 tok/s |
| [Relay-Engine (1×)](https://github.com/deathbyorderfill/Relay-Engine) | Quant 2-bit | 1,280 tok/s | 46.0 tok/s | — |

<sub>*Verified 2026-12-30 from each public repository and NVIDIA DGX Spark developer forums on identical GB10 silicon (273 GB/s UMA per node). Native MXFP4 rows (This Engine, MiaAI-Lab, getrefined s8, cswenor Flare) keep all 512 routed experts untouched in native MXFP4 and load dense trunk layers in MXFP8 (`--pure-bf16-trunk` available here). Even under a 2,000 MHz cap, `v1.2.0` leads all published native 4× GB10 stacks on cold prompt (3,922 tok/s) and single-user decode (66.1 tok/s), and leads 3× GB10 at 48.3 tok/s (1u) / 99.3 tok/s (4u). Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, `TensorFold`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2026-12-30.*</sub>

---

## Key Optimizations

- **8-Way Set-Associative SLRU Expert Pager (`csrc/ml5_pager.c`, `csrc/tp2_reader.patch`, `ml5_spark/pager.py`):** 2-segment scan-resistant eviction (2 probationary + 6 protected ways, enabled by default) shields hot decode experts across 25K/100K cold prefill sweeps — delivering **-16.9% C4 step latency**, **+7.8% TP2 4-user decode** (42.8 tok/s), and **+4.9% TP2 1-user decode** (23.0 tok/s).
- **Full `276/276` Strands Matrix Activation & `SM 12.1a` Tiling (`csrc/ml5_strands.cu`, `csrc/ml5_sm121.cu`, `csrc/wide_roce.cuh`):** Verified `ml5_strands_abi_v2` dispatch across all 276 Strands matrices, freed 16 live registers on `M=9..16` verify kernels with zero-bank-conflict coalesced epilogues, native `add.rn.bf16x2` wide-residual pre-add, and `M=5..16` L2 stream prefetching (0 register spills).
- **Doorbell-First 2-Hop RoCE Overlap & Verify-to-Draft Handoff (`patches/1801-*`, `third_party/sparknet`):** Starts 2-hop collectives ahead of MoE projection saturation on 4-node rings and 3-node open chains, and removes redundant per-step draft-gather and tail-fill launches — lifting TP4 4-user decode **+3.2%** (132.7 tok/s), TP3 1-user decode **+6.4%** (48.3 tok/s), and 117K needle turnaround (44.87 s TP4, 58.88 s TP3).
- **Zero-Noise Fixed-Prompt A/B & Smart Thermal Calibration (`bench/run_flash_fixed_ab.sh`):** Deterministic fixed-salt benchmarking with cold-KV verification, live container `RootFS.Layers` digest provenance checks, and steady-state thermal plateau gating (`dT/dt <= 0`, `dSwTh == 0`).
- **Exact Fidelity & Offline Verification:** 6/6 Pixtral vision smoke, exact 1.000000 scoring, 117K needle recall PASS on TP4 and TP3, and 420/420 offline unit tests PASS on macOS (508 across 41 suites on Linux with `io_uring`, 0 skipped) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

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
./launch.sh --local --tp 2 --pair ab --env ML5_PAGER_IO=pread --port 8000
./launch.sh --local --tp 1 --host spark-node-a --env ML5_PAGER_IO=uring --port 8000
```

See [`VERIFY_GB10.md`](VERIFY_GB10.md) for creating TP1/TP2 native expert packs (`./launch.sh pack`), smoke checks (`smoke.py`), and fixed-prompt benchmarks (`bench/run_flash_fixed_ab.sh`).

---

## License & Attribution

- **Upstream & Third-Party Components:** Built on `ml5-spark`, `vLLM`, `getrefined/nemochonk-flash-4x-dgx-spark` (`ring-s8` / `b12x`), `NVIDIA/nccl`, `TileLang`, and `christopherowen/dgx-spark-networking` (`Sparknet`, extended with `chain3`). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
