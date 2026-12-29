<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native target weights</strong> and <strong>Pixtral vision always active</strong>, delivering <strong>3,879 tok/s</strong> cold 25K prefill, <strong>69.5 tok/s</strong> single-user decode (<strong>+13.7%</strong> vs prior control), and <strong>100K needle recall in 45.2 s</strong> on TP4, plus resilient TP3 failover across both 3-cable triangles and 2-cable open chains.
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
> - **Cluster & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB LPDDR5X / 273 GB/s UMA per node, switchless 200 GbE ConnectX-7 RoCEv2), 0 spills across 77/77 kernels, **100% native target weights** (all 512 routed experts untouched in native MXFP4; dense trunk projections loaded in MXFP8 by default with `--pure-bf16-trunk` available for pure BF16), **Pixtral vision always active** (6/6 smoke + exact 1.000000 scoring across all 4 topologies).

---

## Switchless TP3 (Triangle & 2-Cable Chain)

This engine runs **TP3 natively on both a 3-cable switchless triangle** (`oneshot-direct`, comparable to [`JordiPosthumus/spark-nemochonk`](https://github.com/JordiPosthumus/spark-nemochonk)) **and any open 2-cable daisy-chain** (`A–B–D`, `C–A–B`, `B–D–C`, `D–C–A`) via our `oneshot-chain3` Sparknet transport and `net-sircl` ConnectX-7 hardware relay. If one Spark in a switchless 4-node ring goes offline, the remaining 3 nodes keep serving immediately with zero switch and zero recabling at **3,110 tok/s** prompt speed, **45.3 tok/s** (1 user), **102.5 tok/s** (4 users), and **60.8 s** 100K needle recall.

---

## Benchmarks

### All 4 Topologies — Fixed-Prompt A/B (2,000 MHz Cap · 100% Native)

| Setup | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **3,879 tok/s** | **69.5 tok/s** | **124.9 tok/s** |
| **3× GB10 (Chain / Triangle)** | **3,110 tok/s** | **45.3 tok/s** | **102.5 tok/s** |
| **2× GB10 (NVMe Paged)** | **1,659 tok/s** | **22.0 tok/s** | **38.6 tok/s** |
| **1× GB10 (Standalone)** | **430 tok/s** | **6.6 tok/s** | — |

<sub>*Measured 2026-12-29 with deterministic fixed-prompt prose benchmarks (0 random nonces, 100% cold KV prefill at 25K tokens; 6K on 1× GB10). 100K context needle recall: PASS in 45.2 s (TP4) and 60.8 s (TP3). TP4 decode runs 39.78 ms/step @ 2.76 tok/step (+13.7% vs prior 60.8 fixed-prompt control). TP2 reaches 22.7 tok/s (1 user, peak 24.5) with io_uring and 42.6 tok/s peak (4 users); TP1 peaks at 7.1 tok/s. Cold boot: 140 s (TP4), 150 s (TP3), 126 s (TP2), 109 s (TP1). All 4 setups pass 6/6 Pixtral vision and exact 1.000000 scoring.*</sub>

### Same-Silicon Community Stacks (NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Weights | Prompt | 1 user | 4 users |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (4× GB10)** | **Native MXFP4** | **3,879 tok/s** | **69.5 tok/s** | **124.9 tok/s** |
| **This Engine (3× GB10)** | **Native MXFP4** | **3,110 tok/s** | **45.3 tok/s** | **102.5 tok/s** |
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

<sub>*Verified 2026-12-29 from each public repository on NVIDIA DGX Spark GB10 (273 GB/s UMA). Native MXFP4 rows (This Engine, MiaAI-Lab, getrefined s8, cswenor Flare) keep all 512 routed experts untouched in native MXFP4 and convert dense trunk layers to MXFP8 at load time (zero extra downloads; `--pure-bf16-trunk` available here). Native BF16/BF12 rows keep dense layers at 16-bit precision. At 2,000 MHz cap, this engine leads all published native 4× GB10 stacks on cold prompt (3,879 tok/s) and single-user decode (69.5 tok/s), and leads 3× GB10 at 45.3 tok/s (1u) / 102.5 tok/s (4u). Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2026-12-29.*</sub>

---

## Key Optimizations

- **Spill-Free `SM 12.1a` Strands & Occupancy-Restored Prefetch (`csrc/ml5_strands.cu`):** Gated pre-PDL L2 weight prefetch to multi-warp long-run CTAs, restoring 64-register full SM 12.1a occupancy on split `K=5632` and eliminating short-row regressions across all 276/276 Strands matrices (0 spills across 77/77 kernels on CUDA 13.0 and 13.3).
- **Switchless TP3 Triangle & 2-Cable Chain Collectives (`third_party/sparknet`):** Runs native TP3 on both 3-cable triangles (`oneshot-direct`) and 2-cable open chains (`oneshot-chain3` + `net-sircl`), plus 4-node switchless rings (`oneshot-ring4`).
- **Isolated TP2/TP1 Native NVMe Paging (`ml5_spark/pager.py`, `csrc/ml5_pager.c`, `csrc/tp2_recency.h`):** Sync-free `index_add_`, pinned host count/table pools, fused final BF16 `torch.add`, and isolated TP2 recency eviction (`libml5_pager_tp2.so`) with `pread` and `io_uring` backends.
- **Deterministic Fixed-Prompt A/B Harness (`bench/run_flash_fixed_ab.sh`):** Zero-nonce reproducible benchmarking with cold KV verification, per-step Prometheus telemetry, 4-node thermal gating, and `RootFS.Layers` image provenance checks.
- **Exact Fidelity & Tests:** 6/6 Pixtral vision smoke, exact 1.000000 scoring, 100K needle recall PASS, 496/496 offline tests + 21/21 container tests PASS (0 skipped) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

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
