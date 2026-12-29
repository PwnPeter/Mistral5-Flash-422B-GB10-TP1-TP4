<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native · Vision">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong>Mistral 5 Flash 422B A24B</strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native MXFP4 weights</strong> and <strong>Pixtral vision active</strong>, delivering <strong>205.2 tok/s</strong> (4 users) on TP4 and <strong>161.9 tok/s</strong> on a switchless 2-cable TP3 failover chain with zero recabling.
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#switchless-tp3-failover">TP3 Failover</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="4-User Decode Throughput on NVIDIA DGX Spark GB10" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured well below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) on all GB10 nodes vs 3,003 MHz stock boost (**-33.4%**). Uncapped clusters will score even higher.
> - **Cluster & fidelity:** 1×–4× NVIDIA DGX Spark GB10 (`SM 12.1a`, 128 GiB UMA / 273 GB/s per node, switchless 200 GbE ConnectX-7 RoCEv2 direct cables), CUDA 13.0 / 13.3 (138/138 spill-free `sm_121a` cubins, 0 PTX), **100% native MXFP4 weights**, **Pixtral vision active** (6/6 smoke + exact 1.000000 scoring across all 4 topologies).

---

## Switchless TP3 Failover

In a switchless 4-node GB10 ring (`A–B–D–C`), losing any node breaks the 4-node loop. This engine runs **TP3 natively on both a 3-cable triangle and any open 2-cable daisy-chain** (`A–B–D`, `C–A–B`, `B–D–C`, `D–C–A`) via our `chain3` Sparknet transport and `net-sircl` ConnectX-7 hardware relay — giving instant crash failover at **161.9 tok/s** (4 users) and **3,138 tok/s** prompt speed without touching a single cable.

---

## Benchmarks

### All 4 Topologies on Identical Cluster (2,000 MHz Cap · 100% Native)

| Setup | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | ---: | ---: | ---: |
| **4× GB10 (Ring)** | **3,933 tok/s** | **69.3 tok/s** | **205.2 tok/s** |
| **3× GB10 (2-Cable Chain)** | **3,138 tok/s** | **45.7 tok/s** | **161.9 tok/s** |
| **2× GB10 (NVMe Paged)** | **2,033 tok/s** | **25.9 tok/s** | **37.3 tok/s** |
| **1× GB10 (Standalone)** | **464 tok/s** | **7.7 tok/s** | — |

<sub>*Prompt depth: 25K tokens (6K on 1× GB10). Cold boot: 140 s (TP4), 166 s (TP3), 111 s (TP2), 104 s (TP1). Step time: 35.2 ms (TP4), 50.3 ms (TP3), 259 ms (TP1). All 4 setups pass 6/6 Pixtral vision and exact 1.000000 scoring.*</sub>

### Same-Cluster Community Stacks (NVIDIA DGX Spark GB10)

| Stack | Weights | Prompt | Decode (1 user) | Decode (4 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (4× GB10)** | **100% Native** | **3,933 tok/s** | **69.3 tok/s** | **205.2 tok/s** |
| **This Engine (3× GB10)** | **100% Native** | **3,138 tok/s** | **45.7 tok/s** | **161.9 tok/s** |
| [BKF-Gitty vLLM (4×)](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) | 100% Native | 2,641 tok/s | 44.2 tok/s | 126.4 tok/s |
| [getrefined Tuned (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | 100% Native | 2,132 tok/s | 35.3 tok/s | 98.0 tok/s |
| [MiaAI FITQ2 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant 3.5-bit | 6,205 tok/s | 78.0 tok/s | 183.4 tok/s |
| [getrefined s19 (4×)](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) | Quant 6-bit | 2,986 tok/s | 73.0 tok/s | 157.0 tok/s |
| [MiaAI MXFP8 (4×)](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Quant MXFP8 | 3,097 tok/s | 62.3 tok/s | 144.9 tok/s |
| [PlusTen-AI (2×)](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) | Quant 3.5-bit | 2,826 tok/s | 47.7 tok/s | 99.6 tok/s |
| [Relay-Engine (1×)](https://github.com/deathbyorderfill/Relay-Engine) | Quant 2-bit | 1,280 tok/s | 46.0 tok/s | — |

<sub>*Verified 2026-12-29 on NVIDIA DGX Spark GB10. At 4 users, this 100%-native engine (205.2 tok/s at 2,000 MHz cap) outperforms every published 4× GB10 stack — native and quantized alike. Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2026-12-29.*</sub>

---

## Key Optimizations

- **Spill-Free `SM 12.1a` Strands & Wide-Residual Kernels (`csrc/ml5_sm121.cu`):** Native MXFP8/Strands MMA readers across all 276/276 Strands matrices on TP4 & TP3, projection-first issue order, and L1 prefetch (138/138 spill-free cubin reports on CUDA 13.0 and 13.3).
- **Switchless TP3 Open-Chain & Triangle Collectives (`third_party/sparknet`):** `oneshot-chain3` and `net-sircl` ConnectX-7 hardware relays run full-speed TP3 over 2 cables with zero switch and zero recabling.
- **Native NVMe Expert Paging (`ml5_spark/pager.py`, `csrc/ml5_pager.c`):** Lock-free `io_uring` (with `pread` fallback) native MXFP4 rank packs power TP2 (**2,033 tok/s** prompt) and standalone TP1 (**7.7 tok/s** on one 128 GiB GB10).
- **Overlapped Partitioned Prefill & Side-Stream Gathers:** Overlaps Strands restoration, shared-expert FFN gathers, and attention all-gathers across 85/85 zero-fuzz patches on pinned vLLM + `b12x`.
- **Exact Fidelity & Tests:** 6/6 Pixtral vision smoke, exact 1.000000 scoring, AArch64 acquire/release ordering, and 478/478 passing offline tests (0 skipped) ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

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

See [`VERIFY_GB10.md`](VERIFY_GB10.md) for creating TP1/TP2 native expert packs (`./launch.sh pack`), smoke checks (`smoke.py`), and throughput benchmarks (`gb10_mistral5_tg_bench.py`).

---

## License & Attribution

- **Upstream & Third-Party Components:** Built on `ml5-spark`, `vLLM`, `getrefined/nemochonk-flash-4x-dgx-spark` (`ring-s8` / `b12x`), `NVIDIA/nccl`, `TileLang`, and `christopherowen/dgx-spark-networking` (`Sparknet`, extended with `chain3`). Full details in [`NOTICE`](NOTICE).
- **Model Weights (not included):** Download official weights separately from [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
- **License & Mandatory Attribution:** **Apache License 2.0** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting **PwnPeter** and the upstream projects under Apache-2.0 Section 4(c)–(d).
