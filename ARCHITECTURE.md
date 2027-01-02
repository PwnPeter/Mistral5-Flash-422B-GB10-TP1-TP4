# Mistral 5 Flash 422B on one to four DGX Sparks

**Wave 15** builds on [Astra Wave 13](docs/waves/WAVE_13_ARCHITECTURE.md) (`9f119d2`). The [Wave 15 architecture](docs/waves/WAVE_15_ARCHITECTURE.md) describes Strands, single-request calibration and the TP2 reader. The [qualification report](docs/waves/WAVE_15_FINAL_SUMMARY.md) separates offline evidence from outstanding GB10 measurements. The standard engine retains Pixtral and the native MXFP4 routed experts in all four layouts.

The sections below retain historical resident targets. The patch inventory includes Wave 13. The fixed memory table uses the [Wave 3 plan](docs/waves/WAVE_3_ARCHITECTURE.md) before optional Strands allocations. Earlier Track F designs and results are archived for [Wave 1](docs/waves/WAVE_1_ARCHITECTURE.md), [its tests](docs/waves/WAVE_1_FINAL_SUMMARY.md), [Wave 2](docs/waves/WAVE_2_ARCHITECTURE.md) and [its tests](docs/waves/WAVE_2_FINAL_SUMMARY.md).

## 1. cluster coordinator profiles

| Profile | Rank order | Maximum context | Requests | Where the routed experts live |
|---|---|---:|---:|---|
| **TP4** | `abdc` | 1,048,576 | 16 | Resident on four ranks |
| **TP3** | `abd`, `cab`, `bdc`, `dca` | 262,144 | 8 | Resident on three ranks |
| **TP2** | `ab`, `bd`, `dc`, `ca`, `ac` | 131,072 | 4 | Native expert packs on NVMe or read-only NFS |
| **TP1** | `a`, `b` | 131,072 | 4 | Native expert packs on local NVMe |

A closed TP3 triangle uses `--tp 3 --triangle FILE` with a separate [three-link inventory](nodes-triangle3.example.json) in rank order. The four named TP3 selections above use the original open chains.

cluster coordinator invokes `launch.sh --local` once on each selected host. Rank zero binds the API on the selected fabric address. The remaining ranks run headless. A local launch returns after starting the container. Readiness is an HTTP health check. Every rank runs in `llmcluster.slice` with the checkpoint mounted read-only. Preflight checks link state, RoCEv2 GID 3, routes, free memory, GPU use, image availability and egress isolation. It leaves network configuration and running services alone.

## 2. What runs

The build recipe retains `ml5-spark:latest` as its compatibility tag. It applies 99 patches with zero fuzz, including 68 local patches. The pinned ring-s8 sources supply the trunk and expert kernels. Patches 0701, 0702, 0703 and 0705 retain warmup, ordered scoring, long prompt admission and paged prefill. Wave 10 adds 1301–1303 to the Wave 9 series.

| Patch | Responsibility |
|---|---|
| 0801 | Opus 0318 residual partitioning and local routing on SM121, including the shared-expert side stream |
| 0802 | b12x consumption of gathered activations, calibration before graph capture and dispatch for installed Strands weights |
| 0803 | Rank-local conversion of aligned ring-s8 blocks during cold load |
| 0901 | Per-M dispatch and matching prefetch addresses |
| 0902 | GDP activation and decay/beta all-gather, probe and worker setup |
| 0903 | Idle burst admission and measured draft pricing |
| 0904 | Router-order accumulation for short prefills and the 102,400-key DSA trial |
| 1001 | Stream-local lifetime for large b12x quantization inputs |
| 1002 | Per-request draft pricing and variable target lengths |
| 1003 | Overlap unpacking the shared FFN with the latent gather on SM121 |
| 1101 | Respect the selected minimum in the scheduler, including packed verification |
| 1102 | Explicit compact b12x plans, sparse QKV packet, all-rank veto and overlapping weight reads |
| 1103 | Route the local BF16 expert sum to the existing Sparknet send slot |
| 1104 | Bounded lossless BF12+CSR packing with a single inverse table per matrix |
| 1201 | Shared w1 beside the latent gather and BF16 projections beside value gathers |
| 1202 | Representative fixed-KV profile, full expert plans and phase logging |
| 1203 | Mixer reduction inside the wide residual read beside router and latent projections |
| 1204 | Long C4 cost and token budgets for the adaptive scheduler |
| 1301 | Extend the bounded router-order reduction through 2,047 rows |
| 1302 | Latent beside residual, FFN planes beside routed experts, adapted from Opus W9 0335 |
| 1303 | Concurrent import from Opus W9 0336 and the first large scheduler step |
| 1401 | Route paged prompts before the mixer and fork shared experts before routed work |
| 1501 | Give only the optional TP3 pager whole native expert tiles |
| 1502 | Exercise sparse metadata, scoring and the GDP checkpoint exporter before graph capture |
| 1503 | Check TP2 allocator pressure before a long eager forward |
| 1601 | Reuse singleton sparse prefill indices and causal lengths |
| 1602 | Select mixer overlap by fabric and measured chain row count |
| 1603 | Declare target and draft MXFP8 plans before profiling and warmup |
| 1701 | Start router and latent projections first on resident verify batches of 5–16 rows |
| 1801 | Doorbell-first RoCE overlap on 2-hop fabrics (ring4/chain3) and verify-to-draft handoff cuts |
| 1901 | TP2 next-MoE predictive `O_DIRECT` pre-staging, `chain3` packed shared-expert overlap, doorbell-first shared-expert overlap, Q2 draft `BF12+CSR` shortlist rescoring, and thinking-boundary depth adaptation |
| 1902 | Per-request GPU CopySuffix (40-register zero-spill CUDA C++, greedy & sampled with exact verifier logits) |
| 2001 | K<=6 fused multi-lane copy-verify + GDP conv ring, context-aware depth scaling, and 8*T-byte inline RDMA argmax |
| 2002 | Persistent b12x `PreparationSession` lifetime for GDP prefill and RoCE all-reduce plus full-model MXFP8 declaration (`LAZY_WARNS=0`) |
| 2003 | Unlock TP4 `K<=6` copy-verify (incl. `B==1`, graph-capped, stale-copy safe, non-polluting depth EMA), deterministic shortlist draft sampling skipping 262K vocab cache on greedy `temp=0`, and deterministic `depth.py` lane trim tie-breaks |
| 2004 | Batch-invariant `M=1..8` decode parity: ordered MoE (`deterministic_output`), 16-split GB10 sparse MQA through `M=8`, `ll_bf16` dotprod router/GDP fallbacks through `M=8` (including TP3 `N=48`), and TP1 GDP Strands split guard |
| 2005 | Single-writer deterministic `tiny_decode` (`fc1_ktg=1`, `fc2_ktg=1`, FP32 per-route partials in `micro_intermediate` tail reduced in fixed router order) across `M=1..8` on TP4, TP3, and TP2-paged (including `-1` absent routes) |
| 2101 | Row-distributed sparse attention (`VLLM_ML5_ROW_ATTENTION=1`) for SP-residual pure long-context prefill across all heads with full KV/index cache updates, exact sliced causal bounds (`query_tail`), and zero output reduce-scatter |
| 2102 | Empty-residual target-support fallback in speculative rejection resampling (upstream vLLM PR #74688) |
| 2103 | Separate aggregate-only CopySuffix vs MTP verification telemetry without altering adaptive depth EMAs |

Device code lives in `csrc/ml5_strands.cu`, `csrc/wide_roce.cuh` and `csrc/ml5_sm121.cu`. The selectors, activation buffers and checkpoint readers live in `ml5_spark`.

## 3. Precision and memory traffic

- Routed experts retain MXFP4 values and the original scale planes. Tensor parallelism shards neurons. TP3 pads incomplete tiles with silent lanes and preserves every neuron. The expert store discovers layer numbers from the checkpoint and validates them against the hybrid pattern.
- The target output head uses lossless BF12+CSR after the drafter has taken its own heads. The original target head is released. Only the drafter uses its small low-bit heads. The target checks every proposal.
- On resident profiles, `ml5_spark/projections.py` prepares BF16 router and DSA indexer matrices when the packed payload saves bytes. Short batches through 16 rows use the packed GEMV with a runtime exponent table. The gate returns FP32. Larger batches keep the wide dense GEMM. Padding to 16 output channels is trimmed before the next operator.
- The GDP decay/beta projection keeps the fused convolution. Its GEMV reads sign and mantissa bytes plus two exponent codes per byte. Code 15 reads the original BF16 exception. The other codes add an exponent base chosen from the tensor histogram. The reconstructed 16 bits enter the original multiply and accumulation order.

The smaller dense projections stay available for prompt GEMMs. Their companions cost about 0.4 GiB per rank. The BF16 codec tests cover all 65,536 bit patterns including signed zeros and NaN payloads. The GDP kernel keeps `HAS_PLANES: tl.constexpr` so the two layouts compile independently.

### Precision and numerical control

**Pourquoi** — [M] The W9 BF16 control kept every scored position within one nat but increased the decode step and storage. The speed profile restores the owner-approved MXFP8 tier.

**Comment** — The launcher sets `VLLM_ML5_TRUNK=mxfp8`, `VLLM_ML5_GDP=mxfp8` and `VLLM_ML5_LATENT=mxfp8`. All 512 routed experts retain native MXFP4 values and scales. There is no pruning or expert requantization. Conversion of dense BF16 weights to E4M3 with one UE8M0 scale per 32 values rounds the input. Strands preserves the resulting bytes exactly. `--pure-bf16-trunk` keeps the standard scheduler and expert backend. `--reference` uses BF16 and Humming without speculation on TP4/3.

**Garde-fous** — In the fused wide reader, scale byte zero represents 2⁻¹²⁷. The previous zero multiplier erased a nonzero group near underflow. The corrected inverse is 2¹²⁷. The local BF16 sum is rounded before transport, consumed from the send slot and reduced in FP32 in rank order. Patch 1301 keeps router order for 65–2,047 row prefills in lots of at most 512. The 2,030 PPL positions span several requests. A score alone cannot identify kernel dispatch. Require five cold repeats, no outliers and paired runs with one change at a time. The effect on live PPL remains unknown.

**Transférabilité** — Retain the same FP32 and token-level comparisons on Strix Halo gfx1151 and RTX PRO 4000 SM120a. Revalidate each backend’s subnormal, accumulation and final rounding behavior.

The 13 checkpoint headers have no native dense `qscale_weight`. Snapshot identity covers trunk, GDP, latent, both directional overrides and the ordered patch revision. A BF16 snapshot cannot serve as converted dense weights. The test model checks both policies over every rank with meta tensors and separately loads first and last expert IDs.

The numerical test uses 16 output rows, K = 5,632 and 3, 12 and 16 input rows. Signed E4M3 integers up to 64 and BF16 integers up to 4 span scales 114–117. The absolute sum in units of the smallest scale is bounded by 5,632 × 64 × 4 × 8, below 2²⁴. Two rows deliberately land on opposite BF16 ties with a contribution from the final K64. This isolates conversions from cancellation. Random full-range tests separately reproduce b12x’s warp and split reductions. Direct E4M3 conversion on SM121a still needs the in-image replay.

The fused fixture stages arrived peers on both slot parities and includes a locally rounded half-ULP followed by cancellation on another rank. It checks the transmitted bytes, states, normalized outputs, swizzle and padding against a separate FP32 sum. For the tiny group, a norm weight of 2⁻¹²⁴ produces a nonzero result even though the scale byte is zero. In `wide_roce.cuh::quantize8` the reciprocal for e = 0 is 2¹²⁷ and for e = 254 it is 2⁻¹²⁷. The tests do not emulate the real DMA arrival order.

### Strands and wide reader build gates

**Pourquoi** — [M] W8 installed 276/276 on each transport. A candidate may have deep, ordinary, split or b12x rows. The rank logs report `saved_bytes` of −114,305,280 on TP4 and +252,974,464 on TP3 (about 241 MiB saved). The W8 leaderboard rounds the latter as 253 MiB. The TP3 minimum of 14.32 GiB leaves 0.02 GiB above the target. Register spills also compete for UMA bandwidth. The two kernels need separate compiler evidence.

**Comment** — The Dockerfile builds `csrc/ml5_strands.cu` and `csrc/ml5_sm121.cu` separately with `-gencode=arch=compute_121a,code=sm_121a` and `-Xptxas=-v,-warn-spills`. Require the packed conversion probe on toolkits newer than 13.0, the qualified NCCL source checksum, successful pipelines and explicit zero spill counters for both libraries and the native pager. `strands._kernel` checks the ABI of `libml5_strands.so` before profiling. Keep `VLLM_ML5_STRANDS=1`, the per-row replay and exact all-rank veto. An absent library is a build error. A valid but slower specialization can lose a row to b12x. No forced deep selection.

**Transférabilité** — Require per-kernel compiler resource reports and real product equality on SM120a. Rebuild the ISA probe for that target. On gfx1151 inspect VGPR counts, scratch and occupancy for the native wave size.

### Lossless MXFP8 decode reads

The W8 MXFP8 configuration exposes 268 target and eight drafter MXFP8 linears per rank. They include the 263 trunk candidates and 13 indexer projections. TP4 has 11 distinct matrix shapes, TP3 has 12, and their union has 20. The planner test constructs the real model on the meta device and checks every shape against b12x for all 16 decode row counts.

Wave 5 adapts the warp layout, read-ahead and replay calibration of Opus 0322 to Astra's sparse exponent plane. A warp consumes a 16 × 64 record in b12x operand order. Each lane holds eight words. The encoder moves exponent bit 6 of each byte into a separate 32-bit plane. It uses the vacated positions in the first seven words to store the remaining bits of the eighth. An all-ones plane costs no literal. The mask and cumulative end offset locate exceptions by population count. The encoder and compactor retain signed zeros, subnormals and NaN payloads. The UE8M0 bytes are permuted into pairs for the two MMA rows and checked by the inverse permutation.

A 1,024-byte value record costs 896 bytes plus an 8-byte header and four bytes per exceptional lane. The original MMA scale tensor stays resident. Only an overlapped GDP gate that wins all 16 row counts may release its plain copy on TP3 and TP4. The following savings bound assumes every original can be released. The new compact scale plane costs exactly as much as the old one. The 3.449 GiB of TP4 values or 4.611 GiB of TP3 values per rank could therefore save at most **0.404 or 0.540 GiB per rank** with this layout. Literal exceptions, allocator rounding and losing shapes reduce that amount. This codec cannot save 2–4 GiB per rank. Trials use one shape at a time and the startup budget assumes no savings.

The reader issues vector loads into alternating register records and reads headers two records ahead. For K = 5,632, each of the five K128 pairs per warp interleaves its last three words per lane. One 128-bit and one 64-bit load fetch both trailers. The reader keeps the second in registers. This reduces six literal loads per pair to four without increasing stored bytes. The paired loop also reuses UE8M0 scales across both halves. Each shared-memory reduction vector has one 32-bit value per lane. The wide split CTA now reserves four warp slots. The K = 5,632 specialization uses two logical splits, four warps per split and eleven records per warp. The last K64 group follows the pinned odd-tail layout. BF16 operands feed `mma.sync.m16n8k16` with FP32 accumulators. CUDA 13.0 widens finite E4M3 exactly through FP16 to BF16. Newer toolkits must pass the direct conversion probe. Integer operations form the UE8M0 factors. The logical split and warp sums match the b12x plan. A CTA can finish in shared memory or send separate splits to different SMs and reduce the partials in fixed order. The K = 2,048 plan always uses separate CTAs.

### A deeper pipeline for N = 5,632

**Pourquoi** — GB10 shares roughly 273 GB/s of UMA bandwidth across 48 SMs and has about 24 MB of L2. A 5,632 × 7,552 matrix alone exceeds that cache. Short K gives each warp fewer independent loads to hide latency. W7's 34.731 / 48.248 ms best steps still left the following 94 TP3 matrices without a deep trial. The installed counts include any winning schedule. They come from W7's rank log.

| K | Matrices | W7 installed | Splits × warps per split | K64 records per warp |
|---:|---:|---:|---:|---:|
| 896 | 40 | 0 | 1 × 2 | 7 |
| 2,432 | 37 | 8 | 2 × 1 | 19 |
| 2,816 | 13 | 13 | 2 × 2 | 11 |
| 7,552 | 4 | 0 | 2 × 1 | 59 |

**Comment** — `ml5_spark/strands.py::_modes` admits deep when each warp sees at least five records in a single CTA with at most eight warps. `deep_kernel<K,S,W>` in `csrc/ml5_strands.cu` checks the pinned split geometry. K = 640, 1,792, 3,840 and 5,632 also qualify. `gemv` alternates two records with paired 128-bit and 64-bit trailer loads. Each pair stays inside its logical warp, including an odd final record. Prime records 0 and 1, prefetch 2 through min(5, last), scales and aligned exceptions into L2. On even refills request another pair four records ahead, limiting the last request to the actual tail. Stage immutable weights before the PDL wait, then overlap activation reads and expansion. `cvt.rn.bf16x2.e4m3x2`, BF16 scale multiplication and FP32 MMA preserve the pinned reduction tree for M = 1…8 and 9…16.

The Dockerfile compiles NCCL, the conversion probe, the reader and the pager with `-gencode=arch=compute_121a,code=sm_121a`. Where the direct path is selected, a failed conversion probe stops the build. `-Xptxas=-v,-warn-spills` reports spill loads and stores for the SM121 library. The build rejects missing statistics or nonzero counts. A passing host syntax check cannot establish a spill count.

**Transférabilité** — Recompile the vector loads and conversion for SM120a, audit spills for each M as in RTX PRO 4000 W4 and remeasure occupancy. Port the register pipeline to gfx1151 wave32 and WMMA fragments, keeping the odd-tail test and the exact reduction order. PDL and CUDA cache instructions are device specific.

### Admission and fallback

After b12x warmup, `ml5_spark/strands.py::_rotation` uses distinct matrices or clones until the seven-word plane alone spans ≥ 48 MiB. On a private stream, `_trial` warms and captures each option, then `_time` interleaves five event pairs per option with a different starting point each round. Each of three windows produces a median cost per option. The median of the three ratios to the native graph in the same window sets the local price. The replayed output supplies the BF16 bits. The replay grid includes native b12x, CTA, split and deep where legal.

For each M from 1 through 16 the CPU process group takes the worst rank’s ratio for each schedule. A schedule needs identical product bits on the probe and a ratio ≤ 0.98 on every rank. Each actual matrix must also pass the value and scale round trip. A vote at the end of each rotation limits installation to a common prefix when one rank runs short on space or rejects a later matrix. This bounds temporary storage even for the 40 largest matrices. The log mask uses D for deep, C for CTA, S for separate splits and a dash for b12x. No winner is required.

Mixed schedules retain the native matrix for losing rows and prefill. The read-ahead path resolves the same choice at call time. An all-M winner keeps its plain matrix unless the GDP gather can hide restoration. Only those gates reconstruct temporary matrices from the exact codes. Reload clears the installed representation. Set `VLLM_ML5_STRANDS=0` to skip calibration and installation.

### Bounding UMA use

**Pourquoi** — [M] W7 reached minima of 24.16 GiB on TP4 and 13.72 GiB on TP3. That leaves only 0.16 and 0.02 GiB above the W8 targets. Unified memory makes both persistent duplicate planes and the peak set of simultaneously live quantizers relevant.

**Comment** — After charging extra KV, the launcher funds copies above 114 GiB on TP3 and 112 GiB on TP4, up to 5,632 MiB. TP4 also retains its original allowance of up to 128 MiB above 108 GiB. The operator can lower this cap with `ML5_STRANDS_MIB`. The higher thresholds account for the difference between the entrypoint watchdog and the admission guard plus 2 GiB for graph variation.

`prepare` first considers all-M winners that can release their original. Every mixed mask and every class needing a plain copy competes for the remaining budget, in descending order of summed fractional gains on the worst rank for M = 1, 2, 3, 4, 6, 8, 9, 12 and 16. TP3 protects 200 MiB before this pass. `_commit` charges actual packed bytes, credits only storage released and requires a common prefix on every rank. A one-byte shortfall rejects a candidate. The signed `saved_bytes`, measured CUDA `allocated_delta` and minimum host MemAvailable are separate quantities.

In patch 1001, `_keep_bases` and `_owned_bytes` stop retaining quantization inputs per large owned bucket. `_PackedExecutionState._mxfp8_rows` allocates E4M3, compact scales and tiled scales for the actual M on its execution stream. The allocator can recycle them after the GEMM. Concurrent streams and captured graphs keep their own lifetimes. Buckets below 2,048 rows keep existing bases. `ML5_PREFILL_SCRATCH=0` restores the old policy. For all power-of-two buckets from 2,048 through the chunk maximum, summing M × K × 34/32 over the candidate shapes gives about 1,291 / 753 MiB of potential retained bases. A single largest call takes 93.5 / 62.69 MiB. Prequantized inputs, cache reuse, graph pools and actual bucketing change both figures. Keep the conservative launch table in §10.

**Transférabilité** — The same accounting applies on Strix Halo UMA. On SM120a and gfx1151 credit only allocations that really disappear when a representation is replaced. On a 24 GiB RTX PRO 4000, measure allocated and reserved VRAM separately, including the graph pool, and retune the scratch threshold under load.

## 4. Prefill

TP4 and TP3 default to `--no-enable-dbo`, `VLLM_ML5_SP_RESIDUAL=2048` and `VLLM_ML5_SP_MXFP8_AG=1`. The SM121 path uses ordinary TP reduce-scatter and all-gather, leaving the SM100 fused GEMM-RS checks intact. The residual stays partitioned through the block. The latent sum stays complete for the sharded up-projection. The local shortcut computes gate and latent inputs beside the mixer scatter. Each of the 36 MoE layers gathers route IDs and weights, with masking for padded tokens. DBO, incompatible projection layouts or a disabled SP threshold keep the ordinary residual path.

The four dense and 36 shared FFN inputs have one MXFP8 reader each. On eligible BF16 steps the pinned b12x CuTe quantizer writes E4M3 values and compact scales directly into one rank-local send buffer. The four dense readers gather the packet as one unit. Eligible shared FFNs gather the two planes separately in the same rank order. Removal of padded rows precedes global scale swizzling. The b12x prequantized entry point consumes the pair directly. Patch 0802 reuses the ordinary SM121 prefill planner for these compact-scale inputs so the row hint, tile choice and reduction policy stay aligned. At width 5,632 this carries **5,808 bytes per padded row** in place of 11,264, a 48.44% reduction for those 40 gathers. The indexer keeps the original BF16 source as detailed below. Set `VLLM_ML5_SP_MXFP8_AG=0` to retain local routing with BF16 gathers or `VLLM_ML5_SP_RESIDUAL=0` for the Wave 4 residual path.

### GDP inputs

**Pourquoi** — W6 TP4 reached 3,916.2 PP with 40/40 GDP gathers. TP3 stayed at 3,056.6 with 0/40. A 56-column native projection and a 168-column combined projection can choose different cuBLASLt reduction tiles. Changing M can also change the sum. A one-ULP difference occurred even in the TP4 image check at rank 0 and 2,048 rows. Each veto restores full BF16 traffic, including relayed traffic on the open chain.

**Comment** — Patch 0902 requests `torch.backends.cuda.preferred_blas_library("cublaslt")` before setting `allow_bf16_reduced_precision_reduction = (False, False)` for GDP or ordered prefill. Replicate the BF16 shards once as [layer, destination, N, K]. For each destination, `ml5_spark/spatial.py::_gdp_packet` calls `torch.mm` with M = ceil(tokens / TP), K = 5,632 and N = 40 or 56, using a separately allocated, aligned GEMM output even for odd M. Stack these into a contiguous [destination, M, N] tail. The wide reader takes the E4M3 and UE8M0 planes. Each gathered plane stays source-major. `_gdp_result` selects this destination, concatenates the source rows and trims TP padding. There is no K split across ranks. Decode retains the original fused path.

| Profile | Wide input | BF16 logits | Total per padded row | Reduction from 11,264 B |
|---|---:|---:|---:|---:|
| TP4 | 5,808 B | 4 × 40 × 2 B | 6,128 B | 45.6% |
| TP3 | 5,808 B | 3 × 56 × 2 B | 6,144 B | 45.5% |

Before Strands calibration, `prepare_gdp` compares gathered bytes, wide outputs and BF16 logits at 2,051 rows against an independent local shard evaluated on the same padded row blocks. This pins both GEMM dimensions. The comparison is bitwise, with no ULP allowance. A CPU minimum vote publishes a layer only on unanimous success. The image test also checks 2,048 and full chunks plus independent FP64 seam rows. This establishes equivalence to the partitioned reader on tested inputs. Whole-prompt BF16 GEMM tiles may differ. Measure paired PPL and 4/4 retrieval separately. `VLLM_ML5_SP_MXFP8_GDP_AG=0` disables compact GDP gathers independently.

**Transférabilité** — Match shard shape, strides and precision policy on SM120a cuBLASLt and gfx1151 hipBLASLt. Check product bits and reduction settings again on each platform. Single-device inference only benefits from the local reuse and numerical checks.

TP4 budgets 16,384 tokens. TP3 budgets 8,192, of which 7,744 fit eleven 704-token pages. Both profiles process 6,500 tokens whole. With `-- --enable-dbo` the thresholds are 12,288 and 7,744. TP2 keeps its pager policy.

The index trial compares b12x with DeepGEMM at 102,400, 65,536, 49,152, 24,576, 16,384 and 8,192 keys in descending order. The intermediate trials resolve the crossover inside the old 16K–64K gap. Every accepted length must win and select valid, distinct keys with scores at least as good within the existing tolerance. A loss or failure preserves previously verified longer lengths.

For one to four requests the Triton gather reads page IDs directly, using the table pitch and physical page stride. Multiple prompts use the workspace starts to locate each row in the same launch. Invalid rows zero-fill. More requests, unsupported strides and other backends retain explicit row mapping.

### QKV and the two BF16 indexer results

**Pourquoi** — After W7 enabled 40/40 GDP gathers on both fabrics, 12 attention layers still carried 11,264 B per row. Reconstructing the indexer's input from E4M3 could change sparse key selection. A second BF16 gather would erase the byte saving.

**Comment** — Patch 1102 marks `qkv_proj` in `sp_residual.py` when the shared MXFP8 switch and `VLLM_ML5_SP_MXFP8_QKV_AG=1` are enabled, the reader accepts compact scales, and there is no LoRA. In `indexer.py::project_rows` the two replicated projections consume the original BF16 rows with the existing query normalization. `ml5_spark/spatial.py::_qkv_packet` pads a small local index projection to 2,048 rows to retain the prefill kernel, then discards those extra results. Only true TP padding goes on the wire.

| Per-rank plane for M padded local rows | Bytes per row |
|---|---:|
| E4M3 for QKV | 5,632 |
| Compact UE8M0 | 176 |
| BF16 index query, 8 × 128 | 2,048 |
| BF16 key and 8 head weights | 272 |
| **Total bytes on the wire** | **8,128** |

`_qkv_result` restores each plane in rank order, trims TP padding and feeds `QuantizedActivation` to QKV. `sparse_mqa.py` passes the two original BF16 products to the indexer before its usual rotary, key normalization, cache write and top-k. The saving is 3,136 B per row per layer, 27.84%. At 6,500 unpadded rows across 12 layers this removes 244,608,000 logical bytes before the collective's topology factor. Measure projection and packing costs separately.

`prepare_qkv` checks rank agreement on candidate counts, then simulates every padded shard locally using seed 808. Probe 2,048, 2,051, 6,500 and, on TP4, 16,384 rows. Each rank compares every E4M3 byte and scale, both BF16 projected tensors and the local QKV product against whole-input calls. A single mismatched bit vetoes the layer via CPU-group MIN. A handled probe exception clears the rank's mask. The ordinary BF16 gather remains available. These finite probes do not prove equality on every prompt. Check the real collective and PPL independently.

**Transférabilité** — For a replicated side reader, compare the cost of sending its smaller results against shipping its entire source. On gfx1151 and SM120a, repeat the shape-dependent GEMM tests and compare the selected keys. The wire saving applies only to distributed inference.

### Partitioned prefill

**Pourquoi** — [M] W9 Opus reached 4,004.95 tokens/s at 25.6K on TP4. The shared FFN can wait for its input while the routed experts compute.

**Comment** — Patch 1302 adapts Opus 0335. Mode 2 sends the latent beside residual work. The local router posts top-k first, then starts the FFN gather on the shared stream. Astra’s `spatial.gather_ffn` writes values and scales into their final planes, saving a 90.75 MiB intermediate copy per full 16,384-row layer. `_projected` still computes the BF16 GDP and QKV tails beside the wide value transfer.

**Garde-fous** — Restrict the optimization to eager partitioned steps with local routing, sharded up-projection, both overlap settings and no DBO. Join before each consumer. Clear the one-shot callback on success and exception. Mode 1 keeps early shared w1, mode 0 keeps the serial gather. Require unanimous GDP and QKV votes, zero index differences and a dense comparison at uneven TP3/4 lengths.

**Transférabilité** — A single gfx1151 can overlap an independent local reader with useful work. On SM120a measure whether PCIe traffic benefits from a second stream. Neither backend inherits GB10 fabric timings.

The shared stream depends on the main stream only after the router has submitted its packed IDs and weights. The latent stream first waits for the mixer scatter. Main launches the residual write and FFN read and joins the latent before using it. `LocalRouting.then` enqueues the two FFN transfers exactly once. The shared stream waits for the routed experts before w1 and w2. Main reduces the latent and joins before consuming shared output. The live caller retains the input rows across that join. A missed hook raises an error. All ranks submit the same collective sequence.

### Project the BF16 readers during the value gather

**Pourquoi** — Astra W8 passed 12/12 QKV probes yet lost 49.0 / 34.9 tokens/s at 6.5K versus W7. Serial local projection held up transmission of the large E4M3 plane. The 40 GDP layers also have a small BF16 side output. With just one prefill chunk at 6.5K, this delay repeats at every layer.

**Comment** — `spatial._projected` uses one local buffer. After `side.wait_stream(main)`, the side stream writes only the BF16 tail using `indexer.project_rows` or the per-destination decay GEMMs and records an event. Main quantizes the original shard into the disjoint prefix and starts the 5,632 B/row value all-gather. `strands.unpacked_beside` can reconstruct a released weight on the same side stream after the event. Main waits on the event before sending the remaining scales and BF16 results together, then joins restoration. All ranks issue both collectives on main in the same order. `_projected_planes` views the received data in place and compacts just the smaller fields. Buffers survive the join even on exceptions. Without the side stream or during capture the single-packet function remains available.

Keep both bitwise MIN votes, original BF16 operands, precision policy and padding rules above. GDP carries 496 / 512 B per row in the second message and QKV carries 2,496 B. Those totals include the 176 scale bytes. `VLLM_ML5_OVERLAP_GATHER=0` serializes the packet path. The probe checks arithmetic and layout locally. The real two-message protocol needs a distributed trace and a paired key/logit comparison.

**Transférabilité** — Apply independent projection and a producer event to other multi-reader activations on SM120a and gfx1151. Recheck GEMM bits under the platform BLAS, allocation lifetime and actual overlap. Single-device gains would come from avoiding format copies and hiding a local operation.

### Scheduling long bursts

On an idle resident profile, two to four uncompleted text prompts of at least 32,768 tokens can share a final prefill step. The scheduler checks remaining blocks against vLLM's KV planner and watermark before admitting the burst. It gives each newcomer a page, then spends full chunks in arrival order, retaining the last aligned suffix for each request. When all suffixes fit with draft headroom, one step releases them. No timer waits for future traffic. A lone request, existing decode, short or one-token job, preemption, insufficient capacity or incompatible scheduling mode takes the normal path. A request that has already started decoding stays independent. The tradeoff is later first output for the earliest long request. Measure the first-token spread, aggregate PP and aggregate TG together.

## 5. Decode

### Strands, fused decode and C4

**Pourquoi** — [M] W9 Opus retained plain weights for 40 matrices on TP3. W9 Astra’s BF16 mode could not use the MXFP8 GEMV path. W10 combines Astra’s per-row selection with the mixer overlap.

**Comment** — Keep the split and deep schedules, including K = 1,792 and 896. `FUSE_ROCE=1`, `FUSE_MIXER=1` and `OVERLAP_SHORTCUT=1` let `prefetch.project_beside` overlap router and latent projections with the wide read at 36 more sites, up to 92 on the ring. On a TP3 chain, Wave 11 also requires the row count in `VLLM_ML5_CHAIN_MIXER_ROWS`. The triangle uses the ordinary mixer path. Four prompts of at least 32,768 tokens activate `_long_c4`. `DepthController.plan` weighs aggregate progress and the slowest remaining lane. Each lane counts only drafts that fit its remaining output budget after the guaranteed target token. Separate long-step prices start at 10% and 10.5%. TP4 short packed verification can drop two weak third drafts after a timed baseline. TP3 stays uniform.

**Garde-fous** — Reject nonfinite or bit-different Strands replays. The shape and timing vote includes every rank. Test K = 5,632 against FP32 with dyadic inputs and BF16 ties. Require zero BF16 ULP against the rounded reference and relative error at most 1/256 on this fixture. Compare packed verification on/off at equal prompts and graph sizes. A fallback is valid for correctness and counts as a missed installation target.

**Transférabilité** — On gfx1151 measure wave occupancy and traffic through shared memory. On SM120a recompile and time each graph bucket on the smaller device. Keep the last completion time and all four retrievals in the score.

### Four long requests

**Pourquoi** — In the archived TP3 `100k.json` runs, the per-user rates sum to 106.18 for Astra versus 106.39 for Opus. Yet 4,096 tokens divided by wall time after the last first token yields 98.99 versus 104.71. Generation took 37.969, 41.378, 37.363 and 37.696 s on Astra versus 38.098, 37.920, 39.117 and 38.736 s on Opus. The gap is concentrated in the last completion. Opus W7 scored 110.26. Both W8 engines used uniform TP3 proposals with a floor of two. Opus aged stale third-draft evidence toward the prior at 1/256 per observation, Astra at 1/64 globally. Their timing filters differ too. The archive lacks per-step long-context draft counts, and the retrieval keys differ. A higher third-draft acceptance rate remains a hypothesis.

**Comment** — Patch 1204 uses `Scheduler._long_c4` only for four prompts of at least 32,768 tokens each. `DepthController.plan` in `ml5_spark/depth.py` sees remaining budgets Rᵢ = max(1, max_tokens − num_output_tokens), never future proposals. For k = 2 use Yᵢ = 1 + p₁ + p₁p₂. At k = 3 add p₁p₂p₃. Completed valid observations update per-request probabilities at 1/12 and global history at 1/32. A third counts only if both predecessors survived. The initial p₁ = 0.72, p₂ = p₃ = 0.56 imply a 10.63% marginal yield.

Cap the usable depth of lane i at min(k, Rᵢ − 1) before computing Yᵢ. For each allowed k form A(k) = ΣYᵢ and S(k) = min(Yᵢ/Rᵢ). Maximize [A(k)/A(2) + S(k)/S(2)] divided by relative elapsed time. This gives equal initial weight to aggregate progress and the predicted last finisher. Long steps stay rectangular. `VLLM_ML5_LONG_DEPTH_COST` starts at 0.10 on TP4 and 0.105 on TP3. Set it to 0 for the ordinary price. The priors permit early k = 3 sampling. `finished` times consecutive steady steps of the same class and shape, caps a sample at twice its moving estimate and updates with weight 1/32. `long_seconds` stays separate from short runs. Bound the observed premium between half the long prior and 1.5 times the short prior. A new batch clears acceptance history. Machine timings for uniform steps survive.

**Transférabilité** — Measure the marginal draft cost anew on gfx1151 and SM120a, especially at long KV lengths. Comparing predicted finish times is useful when a batch is scored on its last response. An early EOS makes a token budget an imperfect duration estimate.

### Short verification and CUDA graph sizes

**Pourquoi** — Uniform k = 2/3 reached 159.58 raw code, 114.34 raw prose and 104.09 chat prose on TP3. TP4 raw code fell from 198.69 to 194.7. Dropping three target rows out of 16 can leave 13 real rows in a 14-row graph. The third reduction then sacrifices expected output without shrinking the graph.

**Comment** — Retain `VLLM_ML5_MIN_DEPTH=2`. TP3 keeps `VLLM_ML5_LANE_DEPTH=0`, `VLLM_ML5_PACKED_VERIFY=0` and 14% pricing. TP4 enables both with a 12% prior. For short C3/C4 and a floor of two, require a timed uniform baseline. Trim only the two lanes with lowest expected third yield below the configured price, breaking ties by request ID. This targets 10/12 or 14/16 rows. Require a strict yield-per-time win, initially crediting half the marginal price for the removed fraction. A separately timed packed shape can veto it. The drafter stays rectangular. The target verifies the original prefixes. EOS, grammar, budget, asynchronous stale output rejection and explicit schedules retain priority. Use fixed `--mtp 2` and `--mtp 3` controls.

**Transférabilité** — Use the active graph buckets for each backend. SM120a's packed verification experience motivates checking actual replay shapes. On gfx1151 include expert fan-out and KV traffic in the step price.

## 6. Reductions

Four ranks form a ring and three form a chain. Sparknet uses both rails and relays the missing link on TP3. Large TP3 transfers use net-sircl when every rank has the correct relays. The ranks agree on TCP over the fabric before NCCL initialization if any rank lacks them. The small Sparknet channel stays available.

### Mixer reductions and work during peer transit

**Pourquoi** — [M] W8 measured 33.958 / 47.743 ms best and 35.02 / 47.948 ms median. The 52 decoder blocks expose 92 trunk reductions. Only 56 could feed the fused reader in W8. The 36 shortcut mixers still materialized a reduction before the residual read. A CUDA graph keeps that store, reload and launch. At width 5,632 this costs 22,528 B per row per site. The proxy also waits for a doorbell before it can move data on the ring or chain.

**Comment** — With `VLLM_ML5_FUSE_ROCE=1`, `VLLM_ML5_FUSE_MIXER=1` and `VLLM_ML5_OVERLAP_SHORTCUT=1`, patch 1203 calls `prefetch.project_beside` from `model.py`. The side stream projects router and latent inputs. The main stream passes the unreduced mixer to `connection.write_and_read` with its reduction window. This removes a separate reduction at up to 36 additional sites. Suppress the duplicate FFN prefetch, wait in `finally` and record both side outputs on main. Limit the fork to 1–16 rows outside compilation, piecewise execution and DBO. Full graph capture keeps the fork and join together. The existing `sm121.can_fuse` gate and unfused fallback remain authoritative.

In `csrc/ml5_sm121.cu::wide_write_read_rms_norm`, wait for producer dependencies and post `wide_roce.cuh::stage_update` before the invariant coefficients and norm weight loads. Use the transit interval to compute these and clear four UE8M0 padding bytes per aligned store. Word i covers row ((i >> 2) & 31) + 32 × (i & 3). Skip live rows, including those owned by other CTAs. `await_update` checks the same epoch and peers before the first receive. Retain the single doorbell, system ordering, arrivals, timeout, BF16 boundary, rank order and FP32 accumulation. Keep W8's local expert add in the send slot. Verify rendezvous progress on both real topologies.

**Transférabilité** — Combine local residual, normalization and quantization with their producer on gfx1151, respecting wave geometry and the original rounding point. On SM120a, overlap invariant work with data movement and check register use. The proxy counters and doorbell require Sparknet.

`csrc/sparknet_header.py` generates the seven peer-wait variants from the bundled device source. The launcher selects a compile-time three- or four-source reduction with one or two consumers. The fused path uses Sparknet's lock, stream ordering, registered double buffer, counter classes and timeout. Each CTA stages one row. The last staging CTA rings the doorbell. The first CTA checks peer flags, then releases the others. Each row accumulates sources in rank order in FP32, rounds to BF16 at the original collective boundary and updates the three residual streams. One or two RMSNorm consumers can emit BF16 and swizzled E4M3/UE8M0 in the same launch.

Eligibility requires the supported two-rail layout, a single-slot contiguous BF16 update, width 5,632, 1–16 rows and no active transport trace. Other cases use the normal reduction and residual path. A failure after publication ends the operation. Retrying a published epoch could desynchronize the ranks. `-e VLLM_ML5_FUSE_ROCE=0` restores the separate path for comparison.

### Local expert sum in the send slot

**Pourquoi** — A captured GPU graph still executes the operations inside it. Each sharded shortcut MoE used a separate BF16 addition before the reduction. That writes and rereads 2 × 5,632 × 2 = 22,528 B per row at up to 36 sites. The 34.731 / 48.248 ms W7 minima motivate removing a launch and this traffic where possible.

**Comment** — Patch 1103 defers the local sum in `MistralLatentMoE.forward` only for sharded up-projection, 1…16 rows, a prefetch window, a following wide read, `VLLM_ML5_FUSE_ROCE=1` and no internal combined reduction. `wide_residual.py` threads `pre_add` through the custom op and its fake signature. `ml5_spark/sm121.py::reduce_wide` passes the second contiguous input in `RoceArgs.addend`. In `csrc/wide_roce.cuh::stage_update` each 128-bit pair goes through `local_sum` in `csrc/ml5_sm121.cu`. Add in FP32, round once to BF16 and publish the same pack to all peers. The local rank reads that slot too. Keep rank order, counters, timeout, doorbell and residual/RMSNorm/quantization epilogue. Failed eligibility restores the BF16 addition before the ordinary collective. The pre-existing post-reduction add remains separate.

**Transférabilité** — Strix W7 reached 49.89 ms/pass with vectorized loads and fused state updates. Fold an elementwise producer into the next consumer while preserving rounding on gfx1151. Audit register pressure on SM120a like RTX W4. The Sparknet protocol belongs to the GB10 fabric.

## 7. Boot

### Cold start and first request

**Pourquoi** — [M] Opus W9 TP4 rose from 3,576 to 4,109.6 tokens/s between the first two 6.5K requests. The first request belongs in the qualification results.

**Comment** — Keep the 16-reader striped embedding and output head, disjoint expert reads and `SHORT_PROFILE=1`. Patch 1303 imports the scheduler’s model module between worker creation and the ready wait, following Opus 0336. After kernel warmup a mixed 6,500-token step exercises real scheduler metadata and the side streams with the representative five-layer prefix. Only the original profile embeds an image.

**Garde-fous** — Use fixed KV, mode 2, no DBO and enough batched-token capacity. Restore the original layer boundary and final reads in `finally`. Count warmup time in cold boot and inspect the first real request for additional JIT. Resident MXFP8 reduces final storage. Source BF16 bytes still have to be read.

**Transférabilité** — On gfx1151 stripe reads only while UMA bandwidth permits. On SM120a include host-to-device copies, pinned staging and VRAM peak. Refit the representative layer set if the model changes.

### Profile the five representative layers

**Pourquoi** — Astra W8 reached health in 153 / 152 s versus Opus at 143 / 145 s. The archived `w8_checks.log` files show rank-zero weight times of 82.41 / 96.82 s versus 80.13 / 99.92 s, with graph capture at 6 / 5 versus 6 / 4 s. Opus's first b12x signature log follows weight loading by about 9 / 7 s. The filtered log omits its detailed phase dump. These observations cannot isolate a saving from any one phase. Opus also logged no active Strands or QKV votes. Keep the cost of both in this comparison.

**Comment** — Adapt Opus 0333 in patch 1202 with `VLLM_ML5_SHORT_PROFILE=1` on resident ranks. In the fixed-KV branch only, `gpu_worker._short_profile` finds the shortest prefix covering all layer specifications after removing the layer index. It covers five layers here. Temporarily use the final layer's outgoing wide reads. If encoder profiling is enabled, exercise one image of side 16 × patch size × spatial merge size (448 pixels here). Restore the full depth, final reads and encoder policy even on error. Keep the original token limit. `b12x_warmup._plan_longest_step` requests per-layer expert workspace shapes for the full trunk including omitted layers. Keep all normal post-KV warmups, captured buckets and numerical gates. Rank zero logs the phase list including `ML5 longest step`. Check first-use JIT, large images and memory peaks with the full profile as control.

**Transférabilité** — Deduplicate runtime-equivalent layer types on SM120a or gfx1151 only for externally sized KV. Keep the full maximum allocation path for dynamic sizing and explicit per-layer preparation wherever plans belong to layer objects.

### Parallel reads of the two vocabulary matrices

**Pourquoi** — Over half of each W8 cold start went into loading weights. Each logical [262144, 5632] BF16 table is 2.75 GiB, larger than the reader's 2 GiB lookahead budget. Each drains the queue and can leave one worker reading its selected rows while the rest sit idle. NFS and the RoCE relay share finite GB10 memory bandwidth.

**Comment** — In `ml5_spark/experts.py::Checkpoint.weights`, after resident `ML5_LOAD_EXCHANGE=1` agreement and queue drain, use the existing 16-worker pool for oversized `output.weight` and `tok_embeddings.weight`. `Checkpoint.read` partitions only the selected destination slices into disjoint row ranges and calls `_fill` with exact byte offsets derived from storage offsets. Check every future before publishing the tensor. No concatenation, copy, new tensor format or larger read-ahead budget. Preserve short-read handling, expert exchange order, snapshots and TP1/2 direct paths.

**Transférabilité** — On gfx1151 and SM120a, measure storage queue depth against the actual local NVMe or NFS server. Disjoint reads into final buffers avoid an extra host pass. Keep the single-reader control where latency or memory contention dominates.

### Explicit preparation and bounded conversion

**Pourquoi** — W7 reached health after 151 / 154 s. The brief reports 63.4 s for weights. Preparation, profiling, conversions and capture occupy part of the remainder. TP3 reported first-use `FixedBlockscaledQuery` misses at M = 2,048 / 4,096 / 8,192 with K = 5,632 and N = 7,552 / 2,432 / 10,752. Calibration alone took about 2.17 / 2.55 s. Optimizing only that phase could not account for an 11–19 s improvement.

**Comment** — Patch 1102 deduplicates MXFP8 capacities in `B12xMxfp8LinearKernel.get_b12x_warmup_unit`. Real target and draft providers supply their shapes. For every eligible gathered shape, `spatial.prepare_gathered` makes an E4M3 matrix and compact M × K/32 scales, requests the pinned `_fixed_plan` with the serving hint, calls `prepare_default` on an unprepared handle and follows with a real b12x GEMM. Plain inputs are warmed separately. The key includes the input form. `heuristic_plan` rounds up to the next power of two. At K = 5,632 the compact widths include 1,792 / 2,560 / 5,632 / 7,680 on TP4 and 2,432 / 3,328 / 7,552 / 10,752 on TP3. TP4 warms through 16,384, TP3 through 8,192. The pager's special 100-row expert warmup remains independent.

For an isolated prompt with no KV page constraints, the remainders below illustrate why warming the largest shape alone is insufficient. Real page alignment, scheduling and batching can change the last M. SP applies from 2,048. Smaller steps retain their existing reader.

| Prompt | TP4 remainder at 16,384 | TP3 remainder at 8,192 |
|---:|---:|---:|
| 6,500 | 6,500 | 6,500 |
| 25,600 | 9,216 | 1,024 |
| 51,200 | 2,048 | 2,048 |
| 96,690 | 14,770 | 6,578 |

Patch 1104 in `gemm/bf12_csr_gemv/_weight.py` keeps the 1,024-row bound and stable top-15 histogram. It computes the inverse table once per matrix. Extract exponent and sign/mantissa through signed 16-bit views with masks. Use INT32 row sums of the escape bitmap in place of a data-dependent second histogram. Clear dense exceptions and preserve every nonzero escape's 16 original bits and column. The target head still waits for the drafter to take its own weights. `tests/test_quantization.py` compares packed output to the pinned source and exercises all BF16 patterns.

The GDP and QKV probes combine independent bit comparisons on device and transfer a single flag array per family to the CPU before the vote. `strands._trial` batches replay correctness flags per M outside timed events. Keep all rotations, all per-weight checks, the 98% test and the all-rank veto. The default two-draft floor also removes unused one-draft uniform graphs. The fixed-KV encoder sample is smaller. All numerical verification remains enabled.

**Transférabilité** — Prepare compact and ordinary inputs separately with the local backend's capacity rules. The integer codec, device flag reduction and bounded peak storage carry over to SM120a and gfx1151. Measure the effect on cold boot and high-water memory on each.

### Retained cold reader

**Pourquoi** — W6 Astra needed 182 / 175 s. Opus's disjoint reader reached 151 / 155 s. The W1 rows are already local, but each rank once read every routed W2 column. The shared NFS path is slower than the 200 GbE interconnect. Preserve contiguous reads and redistribute narrow columns in memory.

**Comment** — For a snapshot miss on resident TP3/TP4, `ml5_spark/snapshot.py` agrees the ordered key, shape, dtype, TP and batch plan on the CPU group. `ML5_LOAD_EXCHANGE=0` or disagreement keeps independent reads. `ml5_spark/experts.py::Checkpoint._units` batches native U8 W2 weights and scales at 256 MiB with 2 GiB logical lookahead. Sixteen workers issue positional reads, with random-access advice where available. For H rows, rank r reads [floor(rH/P), floor((r+1)H/P)). Slice by the W1 share rounded to 128 neurons, two neurons per value byte and 32 per scale byte. Clamp the last rank to real columns.

`_read_together` packs destination-major buffers. One wire thread votes on read failures then calls variable-size `Swap` using Gloo `all_to_all_single` on the fabric CPU group. This uses host sockets over the 200 GbE fabric. Sparknet's RoCEv2 device path remains separate. A failed round stops the exchange. `_with_columns` stacks source rows in order and exposes the logical global shape with a compact stride. Only the local shard may be read. TP2/TP1 expert stores bypass this code. Header replay in `tests/test_split.py` counts 73,467,936,342 bytes per TP4 rank and 94,922,063,446 / 94,922,063,446 / 92,709,830,230 bytes on TP3. Those are logical requests. Record physical NFS reads, swap time, cache state and slowest rank at health.

**Transférabilité** — Reuse the bounded reader and all-rank agreement wherever a shared drive limits startup. A single Strix or RTX device should use direct local slices. Retest any peer exchange against actual storage and link bandwidth.

After padding, 0803 computes the original ring-s8 scales and values on each aligned local slice. It returns full logical shapes for vLLM's normal shard loader. A split crossing a 32-value group takes the full conversion. Optional snapshots are keyed by checkpoint identity, rank count, precision settings and revision. Missing snapshot sets fall back together. Invalid payloads fail validation.

The compiler volume is `ml5-spark-cache:/cache`, shared with the Opus Wave 3 runs on that host. Image and container names remain distinct. The loader keys rank snapshots on the patch revision. A checkpoint read, a populated compiler cache and a snapshot restore are separate conditions in a boot report.

Resident ranks request compile sizes 100 and powers of two from 16 to 8,192, plus direct b12x bucket warmup. Prefill and mixed capture uses 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 14 and 16 tokens. The actual ratio-one packed-page mapper runs at startup with the backend block size. Pointer alignment no longer creates extra variants. The sparse warmup exercises single and grouped page reads. After model loading, BF12 warmup launches 3, 12, 24, 48 and 96 rows for the five head capacities and 3 and 12 for each projection shape with a runtime LUT. Check traces under `/cache/startup` and post-ready JIT logs to verify coverage.

## 8. Streaming

### Admission, builds and qualification

**Pourquoi** — W9’s redactor hid the pager’s token limit. A wrong graph size can exceed the available expert slots, especially on TP1.

**Comment** — `print` and `--print` expose numeric `*_STEP_TOKENS` while still masking secret prefixes. The pager limits are 12 on TP2 and 8 on TP1. cluster coordinator uses one `--local` launch per host, port 8010 for benchmarks and 8000 for service. Test TP4 `abdc`, TP3 `abd`, `cab`, `bdc`, `dca`, TP2 `ab` and TP1 `a`. The two smaller profiles retain all expert IDs on NVMe.

**Garde-fous** — Admission minima are 108 / 108 / 75 / 103 GiB for the standard profiles. The independent watchdogs remain 16 / 10 / 12 / 12 GiB. Require successful SM121a compilation and explicit zero spills for Strands, the wide reader and pager. Keep the image unqualified until GPU checks, route isolation, smoke and recall all pass.

**Transférabilité** — On gfx1151 inspect VGPR pressure and scratch with ROCm tools. For SM120a use its own architecture flag, spill gate and capacities. Recompute the safe pager depth from expert record sizes on both.

With `experts.json` in the model directory, TP1 and TP2 use Astra V2. The common checkpoint contains the resident MTP weights. Target experts come from one rank file, four native planes per expert. The manifest binds the schema, Flash parameters, expert layers and rank geometry. Validation checks file lengths. The offline verifier compares packed bytes to the source.

The V2 shortcut router starts reads before the mixer. The cache normally retains 96 slots per layer on one rank or 320 on two. A low-memory start selects 84 or 284 slots locally. All 512 expert IDs remain available through the shared overflow table. The eager profile uses an 8,192-token chunk, 2 GiB KV and serialized forwards. The Track F pager uses a standard checkpoint and a separate matching pack directory. Its graph limits are eight tokens on TP1 and twelve on TP2. Neither reader writes back weights.

## 9. Reciprocal scores

The scoring API canonicalizes label IDs, disables prefix reads for these one-token queries and normalizes in stable order. For two labels the larger probability is the complement of the smaller one. Responses preserve the requested order. Without softmax the API returns the original model probabilities.

Patch 0702 adapts Opus 0317. The handler tags each one-token label read. The scheduler isolates it, the worker bypasses captured graphs and microbatching, and only its eager forward sets the ordered MoE context. A `finally` block restores the previous context. b12x caches and warms separate fixed-order plans and uses up to 512 rows per ordered call. Ordinary prompt logprobs and teacher-forced PPL follow the serving path.

With `VLLM_ML5_ORDER_PREFILL=1`, TP4 and TP3 use the same fixed router order for ordinary batches of 65–2,047 rows in 512-row lots. The worker also disables split-K and reduced-precision reduction in BF16 cuBLAS matmuls to limit changes when GDP partitions a batch. All decode graphs through 64 rows keep their usual MoE plans. This controls numerical variability. The effect on reference PPL requires measurement.

The existing 60-second, 16,384-value worker cache coalesces identical requests. Its digest covers authorization, model, data-parallel rank, salt, tokenized inputs and label set. LoRA, oversized requests and nonfinite results bypass reuse. The smoke gate sends fresh salts for the two label orders, forcing independent forwards. Bitwise repeatability across the entire GPU stack remains a hardware check.

## 10. Memory

[E] The table estimates GiB per rank for the full checkpoint and optional pager. **Minimum admission is 108 / 108 / 75 / 103 GiB for TP4 / TP3 / TP2 / TP1.** The 116 GiB entry for TP2 and the 115 GiB entry for TP1 apply when the pager takes its maximum cache allocation. Wave 3 caps the automatic TP1 expert budget at 50 GiB (`EXPERT_CAP_GIB`). It shrinks automatically with available memory. The base estimate includes 0.4 GiB of BF12 companions and 0.5 / 0.25 GiB for transient Strands work. Allow up to 0.08 GiB for replicated GDP weights. Subtract the measured net cost of all retained Strands copies from the free-memory estimate. The last row rounds a 116 GiB example and depends on graph pools and the driver.

The startup reserve is an admission estimate. The independent runtime watchdog still stops the service at less than 16 / 10 / 12 / 12 GiB available. The TP4 `--reference` control uses 11 GiB of KV and reserves 12 GiB for non-expert parameters including headroom. It needs 108 GiB at admission. Larger user-selected KV budgets are charged in full.

| | TP4 | TP3 | TP2 | TP1 |
|---|---:|---:|---:|---:|
| All weights but the experts | 7 | 11 | 12 | 23 |
| Experts | 52 | 72 | 68 | 50 |
| Key/value cache | 16 | 4 | 4 | 2 |
| CUDA, its graphs, buffers, Python | 19 | 15 | 18 | 21 |
| Temporary load allowance | 0 | 0 | 0 | 7 |
| Temporary prefill allowance | 0 | 0 | 2 | 0 |
| **What the container may use** | **94** | **102** | **104** | **103** |
| Startup reserve | 14 | 6 | 12 | 12 |
| **Needed to start** | **108** | **108** | **116** | **115** |
| Loaded: weights and experts | 57.8 | 82.0 | 79.6 | 72.4 |
| BF16 control | 61.1 | 86.5 | 80.9 | 74.6 |
| In use beside them, as computed | 18.9 | 14.9 | 17.1 | 20.9 |
| **So free, of 116** | **23** | **15** | **15** | **21** |

| `vllm serve` gets | TP4 | TP3 | TP2 | TP1 |
|---|---:|---:|---:|---:|
| Longest context | 1M | 256K | 128K | 128K |
| Users at a time | 16 | 8 | 4 | 4 |
| Prompt tokens in a step | 16,384 | 8,192 | 16,384 | 16,384 |
| Tokens in a block of the cache | 512 | 704 | 1,024 | 1,984 |
| Prompts of 97K tokens in the cache at once | 18 | 4 | 4 | 1 |
| Key/value cache, tokens | 1.98M | 0.47M | 0.42M | 0.18M |

The pager shrinks with available memory, down to 75 GiB in all on two and 103 on one. On an idle 116 GiB host it budgets 68 or 50 GiB for experts. At the maximum cache budgets it holds 330 or 116 slots per layer. The TP2 prefill allowance reserves 2 GiB for changes of prompt shape. The TP1 load allowance covers temporary vocabulary and allocator peaks. The free row subtracts the maximum steady budget, excluding the temporary allowances. The separate V2 plan including the 12 GiB watchdog is 114.6 GiB on TP2 and 112.4 GiB on TP1 with normal caches. Compact caches bring these to 107.57 and 107.70 GiB. Runtime free-memory targets are higher than watchdog thresholds.

With prefix caching, a long prompt advances by at most 16,384, 7,744, 16,384 and 15,872 of its tokens per full aligned chunk for the four standard profiles. Cache capacity is independent of the number of admitted requests and the maximum per-request context.

## 11. Disk, and where the weights come from

[E] The following planning figures use the pinned image inventory and the disk fixture. Live available space must be checked locally. Model data and pack creation stay on A or B. Ranks on C and D read those directories via read-only NFSv4.2. The pack row covers the standard Track F native format. A V2 directory also carries the common checkpoint.

| | TP4 | TP3 | TP2 | TP1 |
|---|---:|---:|---:|---:|
| Packs of experts, all ranks | – | – | 2 × 104 GiB | 1 × 207 GiB |
| Snapshots, all ranks | 236 GiB | 249 GiB | 24 GiB | 23 GiB |

| Spark | Free before | After the image | Room for |
|---|---:|---:|---|
| `spark-node-a` | 916 GiB | 902 GiB | all packs, 415 GiB, and the snapshots for four Sparks or for three |
| `spark-node-b` | 1.3 TiB | 1,317 GiB | a copy of the checkpoint and all packs |
| `spark-node-d` | 108 GiB | 94 GiB | the image |
| `spark-node-c` | 95 GiB | 81 GiB | the image |

### The image, layer by layer

| Layer | Size | On disk before | Peak | Free after |
|---|---:|---:|---:|---:|
| p1 system, Python | 5.006 | 0.000 | 10.013 | 89.994 |
| p2 NVIDIA libraries | 3.716 | 5.006 | 12.438 | 86.278 |
| p3 CUDA 13.2 | 1.528 | 8.722 | 11.779 | 84.750 |
| p4 torch | 0.972 | 10.250 | 12.194 | 83.778 |
| p5 Triton | 0.794 | 11.222 | 12.810 | 82.984 |
| p6 FlashInfer | 0.909 | 12.016 | 13.833 | 82.075 |
| p7 vLLM | 0.581 | 12.925 | 14.086 | 81.494 |
| p8 ours | 0.031 | 13.506 | 13.568 | 81.463 |

The staged transfer estimate is 14.1 GiB at the peak and 13.5 GiB in the end on a classic unpacking store. The build host needs substantially more scratch space. A store that retains compressed layers also needs their bytes.

## 12. Qualification

### Live baselines [M]

Source is historical cluster baselines, including its W8 comparison. Each pair is TP4 / TP3. W9 Astra used the BF16 trunk and W9 Opus installed 236 of 276 Strands matrices. The comparison changes more than one variable.

| Metric [M] | Astra W9 `199dcbf` | Opus W9 `7d1c43e` |
|---|---:|---:|
| Cold start in seconds | 138 / 137 | 146 / 147 |
| Rank-zero load in seconds | 77.70 / 89.97 | 80.37 / 99.79 |
| Decode step in ms | 54.461 / 68.835 | 35.360 / 49.038 |
| PPL change | −0.0120% / +0.0867% | +0.3485% / +0.2908% |
| Above one nat | 0.00% / 0.00% | 0.20% / 0.15% |
| 6.5K PP in tokens/s | 3,313.86 / 2,692.04 | 3,842.97 / 3,250.66 |
| 25.6K PP in tokens/s | 3,400.88 / 2,575.85 | 4,004.95 / 3,079.40 |
| 51.2K PP in tokens/s | 3,276.01 / 2,549.75 | 3,879.92 / 3,066.52 |
| 100K C1 PP in tokens/s | 3,129.4 / 2,430.6 | 3,688.1 / 2,881.3 |
| Raw C4 code in tokens/s | 165.20 / 127.72 | 189.47 / 162.47 |
| 100K C4 generation in tokens/s | 101.87 / 84.94 | 127.51 / 99.43 |
| 100K C4 retrieval | 3/4 · 3/4 | 4/4 · 3/4 |
| Minimum free GiB | 23.33 / 11.27 | 22.97 / 13.62 |

[M] Astra W8 reached 33.958 / 47.743 ms best with 276/276 Strands and +0.2858% / +0.4256% PPL. Opus W8 reached +0.0207% / +0.1141% with MXFP8 and no Strands. These observations motivate separate ablations. The historical runs cannot identify the first divergent kernel.

### Acceptance targets

All W10 entries are **[E] qualification targets** for `ml5-spark:latest` with the reusable `ml5-spark-cache:/cache` volume. The engine has only been checked offline on macOS. W9 observations **[M]** come from historical cluster baselines. Time includes weight conversion, calibration, warmup and graph capture.

| Metric | TP4 ring [E] | TP3 chain [E] |
|---|---:|---:|
| Cold start to healthy | ≤ 132 s | ≤ 132 s |
| Decode step with 2 drafts | ≤ 33.4 ms | ≤ 47.0 ms |
| Raw C4 code, tokens/s | ≥ 205 | ≥ 165 |
| PP 6.5K, including first repeat | ≥ 4,120 | ≥ 3,280 |
| PP 25.6K | ≥ 4,060 | ≥ 3,120 |
| PP 51.2K | ≥ 3,920 | ≥ 3,100 |
| PP 100K | ≥ 3,720 | ≥ 2,920 |
| 100K C4 generation, tokens/s | ≥ 135 | ≥ 112 |
| C4 needles | 4/4 | 4/4 |
| PPL change against paired BF16 and 1.09078 | ≤ +0.08% | ≤ +0.15% |
| Absolute log-probability change above one nat | 0.00% | 0.00% |
| Eligible Strands / GDP / QKV | 276/276 · 40/40 · 12/12 | 276/276 · 40/40 · 12/12 |
| Minimum free RAM on every rank | ≥ 24.4 GiB | ≥ 14.3 GiB |
| Admission budget | ≤ 108 GiB | ≤ 108 GiB |

Record all repeats and the first request separately. Require 6/6 smoke, no index differences, no skipped image checks, no spills, no route leaks and no preemptions. Any fallback must appear in the report. Check minimum memory throughout the run. Admission alone cannot establish the free RAM target.

## Wave 1 → Wave 10

The shared W1–W9 leaderboards and the Astra commit history document the progression. The W10 row describes the implementation submitted for qualification.

| Wave | What changed | Consequence for W10 |
|---|---|---|
| 1 | Multi-TP Sparknet and native expert streaming | Size the capture pool against the tightest rank, especially TP3. |
| 2 | Four topology profiles, direct NVMe reads, BF16 reference | Preserve the V2 banks, paired score and per-host admission. |
| 3 | Wide residual kernels, reduced startup work and adaptive speculation | Keep a serial reference and count completed proposals. |
| 4 | Strands, fused ring/chain reductions, conditional third draft | Match the weight bytes and reduction order before timing. |
| 5 | Partitioned residuals, 40 FFN gathers, 16 partial readers | Move local rows once and avoid fetching other ranks’ slices. |
| 6 | Strands masks by row count, GDP gathers, ordered short prompts | Separate numerical eligibility from speed and capacity. |
| 7 | Deep K pipeline, stable GDP padding, disjoint expert reads | Keep register checks and a collective veto. |
| 8 | Compact QKV, side-stream restoration, resident draft floor | Retain BF16 index inputs and verify final key selection. |
| 9 | BF16 trunk control, striped vocabulary, mixer fusion, long C4 pricing | Keep the control selectable and reuse the reader and scheduler. |
| 10 | MXFP8 trunk by default, overlapping gathers and import, prefill warmup, strict PPL tail | Measure the combined path on each eligible layout. |
