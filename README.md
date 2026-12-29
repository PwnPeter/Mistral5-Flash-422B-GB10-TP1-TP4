<h1 align="center">Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (<code>TP1–TP4</code>) — 100% Native MXFP4</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 1x-4x · Mistral 5 Flash 422B · 100% Native SM 12.1a Vision" width="760">
</p>

<p align="center">
  Switchless RoCEv2 &amp; NVMe-paged <code>SM 12.1a</code> inference engine for <strong><code>mistralai/NemoChonk-Flash-422B-A24B-Preview</code></strong> across <strong>1×, 2×, 3×, and 4× NVIDIA DGX Spark GB10</strong> — keeping <strong>100% native MXFP4 weights</strong> and <strong>Pixtral vision active</strong>, delivering <strong>205.2 tok/s C4</strong> on TP4 and <strong>161.9 tok/s C4 on a switchless 2-cable TP3 chain</strong> (automatic zero-recabling failover!).
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#switchless-tp3-failover">Switchless TP3 Failover</a> ·
  <a href="#whats-optimized">What's Optimized</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Flash 422B on NVIDIA DGX Spark GB10 (TP1-TP4) — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Mistral 5 Flash 422B on NVIDIA DGX Spark GB10: 100% Native Engine vs Community Stacks" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured well below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** `0–2,000 MHz` (`nvidia-smi -lgc 0,2000`) on all GB10 nodes vs `3,003 MHz` stock max boost (**`-33.4%`**). Uncapped GB10 clusters will score even higher on prefill and compute-heavy steps.
> - **Cluster & Runtime:** `1×–4×` NVIDIA DGX Spark GB10 (`SM 12.1a`, `128 GiB` UMA/node, 200 GbE ConnectX-7 RoCEv2 direct cables, **no switch**), CUDA `13.0` / `13.3` (`138/138` spill-free `sm_121a` cubin reports, `0` PTX), **100% native MXFP4 routed experts**, **Pixtral vision active** (`6/6` smoke + exact `1.000000` scoring across all 4 topologies).

---

## Switchless TP3 Failover

In a switchless 4-node GB10 ring (`A–B–D–C`), losing any single host breaks the 4-node loop. This engine runs **`TP3` natively on BOTH a closed 3-cable triangle AND any open 2-cable daisy-chain (`A–B–D`, `C–A–B`, `B–D–C`, `D–C–A`)** via our `chain3` Sparknet transport and `net-sircl` ConnectX-7 hardware relay — delivering **instant, zero-recabling crash failover** at **`161.87 tok/s` C4** and **`3,137.9 tok/s` Cold PP** (outperforming even 4-node quantized `getrefined s19` at `152–157 tok/s`!).

---

## Real-Silicon Benchmarks

### All 4 Topologies Measured on Identical Cluster (`2,000 MHz` cap, 100% Native MXFP4 + Pixtral)

| Topology | Cold PP (tok/s) | Decode C1 (tok/s) | Decode C4 (tok/s) | Step & Boot |
| :--- | ---: | ---: | ---: | ---: |
| **TP4 (4× GB10 Ring)** | **3,932.5** *(25K)* | **69.25** | **205.21** *(4.99 s)* | **35.18 ms** · 140 s |
| **TP3 (3× GB10 2-Cable Chain)** | **3,137.9** *(25K)* | **45.67** | **161.87** | **50.25 ms** · 166 s |
| **TP2 (2× GB10 Direct CX7)** | **2,032.7** *(25K)* | **25.89** | **37.33** | io_uring · 111 s |
| **TP1 (1× GB10 Standalone)** | **464.4** *(6K)* | **7.72** | — | **259.0 ms** · 104 s |

*All 4 topologies pass `6/6` Pixtral vision smoke and exact `1.000000` label-order scoring. TP2 `pread` fallback: 22.01 C1 · 37.11 C4 · 1,900.8 PP (25K).*

### Community Stacks on DGX Spark GB10 (`Native` vs `Quantized`, verified 2026-12-29)

| Stack | Precision | Cold PP (tok/s) | C1 / C4 (tok/s) | Notes & Source |
| :--- | :--- | ---: | ---: | :--- |
| **This Engine (TP4)** | **Native** MXFP4 | **3,932.5** *(25K)* | **69.3 / 205.2** | 2 GHz cap · Vision · 35.2 ms |
| **This Engine (TP3)** | **Native** MXFP4 | **3,137.9** *(25K)* | **45.7 / 161.9** | Only live TP3 bench · 2-cable |
| JordiPosthumus (TP3/4) | **Native** BF12+MXFP4 | *No bench* | *No bench* | [GitHub](https://github.com/JordiPosthumus/spark-nemochonk) · Recipe only |
| BKF-Gitty vLLM (TP4) | **Native** BF16+MXFP4 | 2,641 *(37K)* | 44.2 / 126.4 | [GitHub](https://github.com/BKF-Gitty/mistral5-flash-4x-dgx-spark-vllm) · 8 patches |
| getrefined Tuned (TP4) | **Native** BF16+MXFP4 | 2,132 *(120K)* | 35.3 / 98.0 | [GitHub](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) · 2.2 GHz cap |
| getrefined s19 (TP4) | Quant 6-bit dense | 2,986 *(46K)* | 73.0 / 157.0 | [GitHub](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark) · Uncapped switch |
| MiaAI MXFP8 (TP4) | Quant MXFP8 dense | 3,097 *(32K)* | 62.3 / 144.9 | [GitHub](https://github.com/MiaAI-Lab/NemoChonk-Engine) · Uncapped RoCE |
| MiaAI FITQ2 (TP4/TP2) | Quant 3.5 bpw | 6,205 / 2,877 | 78.0 / 183.4 | [GitHub](https://github.com/MiaAI-Lab/NemoChonk-Engine) · TP2 50.2 C1 |
| PlusTen-AI (TP2) | Quant FITQ2 3.5b | 2,826 *(32K)* | 47.7 / 99.6 | [GitHub](https://github.com/PlusTen-AI/Mistral-5-Flash-TP2) · Direct CX7 |
| Relay-Engine (TP1) | Quant 2-bit (88 GiB) | ~1,280 | 46.0 / — | [GitHub](https://github.com/deathbyorderfill/Relay-Engine) · 1× GB10 |

*Upstream `vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`, and `Strata` have no verified public GB10 Flash 422B benchmarks as of 2026-12-29.*

---

## What's Optimized

- **Custom `SM 12.1a` Strands & Wide-Residual Kernels (`csrc/ml5_sm121.cu`):** Spill-free native MXFP8/Strands MMA readers (`276/276` Strands matrices on TP4 & TP3), projection-first issue order, wider split reductions for 5–16 rows, and L1 prefetch (`138/138` spill-free compiler reports across CUDA 13.0 and 13.3).
- **Switchless TP3 Open-Chain & Triangle Collectives (`third_party/sparknet`):** Extends Sparknet with `oneshot-chain3` and `net-sircl` CX7 hardware relays so any 3 surviving GB10 nodes run full-speed TP3 over 2 cables without a switch or manual recabling.
- **Native NVMe Expert Paging (`ml5_spark/pager.py` & `csrc/ml5_pager.c`):** Lock-free `io_uring` (with `pread` fallback) native MXFP4 v1 rank packs enable `TP2` (**`2,032.7 tok/s`** cold prefill — first `>2K` native!) and `TP1` (**`7.72 tok/s`** standalone on a single 128 GiB GB10) with byte-sized issuer shares and reuse-protected decode caches.
- **Overlapped Partitioned Prefill & Side-Stream Gathers:** Overlaps Strands restoration, shared-expert FFN gathers, and GDP/attention all-gathers across `85/85` zero-fuzz patches on pinned vLLM + `b12x`.
- **Exact Fidelity & Verification Gates:** Enforces `6/6` Pixtral vision smoke, exact `1.000000` permutation-safe scoring, AArch64 acquire/release publication ordering, and **`478/478` passing offline tests (`0` skipped)** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`VERIFY_GB10.md`](VERIFY_GB10.md)).

---

## Quick Start

Requires 1–4 NVIDIA DGX Spark GB10 nodes (`arm64`, CUDA `13.0+`, Docker + NVIDIA Container Toolkit, ConnectX-7 RoCEv2 for multi-node) and official [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) safetensors (not included).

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
