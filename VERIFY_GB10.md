# Verify Wave 11 on GB10

Use an idle, authorized GB10 allocation. The following cluster procedures use cluster coordinator and its Docker backend. On a server restricted to rootless Podman, use the local owner’s isolation and digest rules instead. Never run the model directly on the host.

Read the [Wave 11 report](docs/waves/WAVE_11_FINAL_SUMMARY.md) for current targets. Earlier targets below remain regression controls. Preserve the existing resident controls below. For an isolated build and container name, set `ML5_TEST_NAME=ml5-spark-custom` consistently for the builder and every launcher invocation. The compatibility default is `ml5-spark`. When overriding the name, use that same repository in all image checks below.

## Build and identity

On a Linux arm64 builder with an idle GB10, an installed NVIDIA container runtime and roughly 70 GiB of scratch space, preload the vLLM image pinned in the Dockerfile. Build on A or B. Supply the complete repository including `third_party` and `tests`. No model is needed for this step.

```sh
docker image inspect vllm/vllm-openai@sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46 --format '{{.Id}}'
./build_gb10.sh --local
docker image inspect ml5-spark:latest --format '{{.Size}} {{json .RootFS.Layers}}'
```

An absent base stops the build. The eight `--network=none` stages use the checked-in archives and compile for SM121a. Retain the ptxas output and verify zero spill loads and stores in NCCL, Strands, the wide reader and the pager. Missing counters or a failed SM121a build must abort before tagging. The p8 self-check runs in a networkless GPU container before the final tag is assigned. It exercises vLLM, the NCCL build, Sparknet, the fused reader with synthetic arrived slots, BF12 matrix products, the SM121 Strands MMA reader, repeatability of a native 10-route ordered MoE product, GDP reconstruction with both exponent layouts, ratio-one slot mapping and single- and multi-prompt FP8 page gathering. It cannot certify actual traffic between hosts.

The GPU checks include `encode`, `compact`, `unpack`, the single-CTA and cross-CTA GEMV variants, the deep K = 5,632 CTA, the four-vector reader and the FP32 split reduction. They compare every M from 1 through 16 against real b12x on all 20 distinct TP3 and TP4 shapes. They also check mixed M dispatch without restoration and full-mask restoration. GDP tests compare both projection outputs at 2,048, 2,051 and the full TP3/TP4 chunk size against ordinary b12x and the BF16 local shard on identical padded M blocks. Verify exact BF16 bits and the independent FP64 sample at rank boundaries. Inspect ptxas spill output. Check the exact widening through FP16 for CUDA 13.0 or the direct packed conversion on newer toolkits. This single-GPU test simulates the gather with local tensors. A mismatch fails the build. Retain the failing shape and M in the report.

Use the same tested image on each rank through the cluster's image distribution mechanism. Compare ordered root filesystem layers on every host and record the actual size. The image size estimate is 13.5 GiB [E]. Keep checkpoints and heavy artifacts off C and D.

## cluster coordinator launch

For three physical links use `--tp 3 --triangle FILE` on all ranks. Supply a validated [triangle map](nodes-triangle3.example.json) with reciprocal cables. Verify `oneshot-direct` and the TP3 triangle profile. For an open path verify `oneshot-chain3` and net-sircl on all ranks. Reject any TCP fallback from the net-sircl comparison. Compare each `VLLM_ML5_CHAIN_MIXER_ROWS` candidate with the empty default before enabling it.

Run each command in the project directory on **each selected host** through cluster coordinator. Use a single choice from the table. The first letter is rank zero. Set `MODEL_DIR` to the absolute read-only model path on each host. Supply `VLLM_API_KEY` through the normal protected service environment if required. Test traffic uses port 8010. Production uses port 8000 after qualification.

| | Options of `./launch.sh` | Ranks 0, 1, … | The API |
|---|---|---|---|
| **TP4** | `--tp 4`, or none | A, B, D, C | `198.18.180.1:8010` |
| **TP3** | `--tp 3 --chain abd` | A, B, D | `198.18.180.1:8010` |
| | `--tp 3 --chain cab` | C, A, B | `198.18.186.4:8010` |
| | `--tp 3 --chain bdc` | B, D, C | `198.18.182.2:8010` |
| | `--tp 3 --chain dca` | D, C, A | `198.18.184.3:8010` |
| **TP2** | `--tp 2 --pair ab` | A, B | `198.18.180.1:8010` |
| | `--tp 2 --pair bd` | B, D | `198.18.182.2:8010` |
| | `--tp 2 --pair dc` | D, C | `198.18.184.3:8010` |
| | `--tp 2 --pair ca` | C, A | `198.18.186.4:8010` |
| | `--tp 2 --pair ac` | A, C | `198.18.186.1:8010` |
| **TP1** | `--tp 1 --host spark-node-a` | A | `198.18.180.1:8010` |
| | `--tp 1 --host spark-node-b` | B | `198.18.182.2:8010` |

On a standalone node with no active CX7 port or no assigned address, use loopback for the API and rendezvous. The following example is for TP4. Start all ranks together. The local start returns before the server is ready. Keep the port and profile identical across ranks.

```sh
./launch.sh check --local --tp 4 --port 8010
./launch.sh --local --tp 4 --port 8010
./launch.sh status --local --tp 4 --port 8010
```

Check expects 13 consolidated shards, `params.json` and `tekken.json` for a standard checkpoint. It refuses a busy GPU, wrong route, missing image or incorrect GID. Do not change NICs, GIDs, relays, host timers or hairpin services to get past preflight. Compare all rank logs if one worker exits. When the current test is finished, stop its own local container on every participating rank before the next start.

```sh
./launch.sh stop --local --tp 4 --port 8010
```

For the production form, cluster coordinator uses `./launch.sh --local --tp 4 --port 8000`. The following are separate examples for alternative allocations. Start only one profile at a time. Repeat TP3 with `--chain cab`, `--chain bdc` and `--chain dca`. Each uses only the two links in its open chain. Test `bdc` with B serving the model and no dependency on A.

```sh
./launch.sh --local --tp 3 --chain abd --port 8010
```

```sh
./launch.sh --local --tp 2 --pair ab --port 8010
```

```sh
./launch.sh --local --tp 1 --host spark-node-a --port 8010
```

TP3 should report Sparknet `chain3` and net-sircl for large transfers. If a node lacks relays, verify that all three select Socket for NCCL while Sparknet stays active for decode. Recheck with the transport explicitly set on every rank if investigating a difference. A useful comparison is `-e NCCL_NET=sircl` versus `-e NCCL_NET=Socket -e NCCL_NET_PLUGIN=none`. Record communication failures and timeouts. Never retry a failed collective in the same process.

## NVMe profiles

For Track F use the standard checkpoint and versioned packs described below. The separate Wave 2 tests use the existing Astra V2 directory. Point `MODEL_DIR` at that directory on each TP1 or TP2 rank. Its `experts.json` selects the eager store automatically. Each participating rank needs its own `experts-R.bin`, the common `consolidated.safetensors` and the model metadata. Keep the full checkpoint separate.

Only when preparing new packs, set `SOURCE` to the absolute original checkpoint directory and `BANKS` to a writable parent on A or B. The destination must be absent. Reserve room for another checkpoint. This example creates a TP2 pack and verifies both ranks against samples from the original weights. Use `--tp 1` and rank zero for a separate one-rank directory.

```sh
docker run --rm --pull never --network none -v "$SOURCE:/source:ro" -v "$BANKS:/banks" --entrypoint python3 ml5-spark:latest -m astra_stream.pack /source /banks/tp2 --tp 2
for rank in 0 1; do
  docker run --rm --pull never --network none --gpus all -v "$SOURCE:/source:ro" -v "$BANKS:/banks:ro" --entrypoint python3 ml5-spark:latest -m astra_stream.verify /source /banks/tp2 --tp 2 --rank "$rank"
done
```

The Track F pager uses the original checkpoint plus `ml5-ranks` or a separately mounted `--packs` directory. Reuse complete v1 packs on the checkpoint owner. The optional layout digest is computed from existing manifests in memory. An invalid or incomplete set requires a rebuild. Preserve the checkpoint file timestamps across replicas. Do not point this command at a V2 directory.

```sh
./launch.sh pack --local --tp 2 --pair ab
```

For the Track F AC run, use `--tp 2 --pair ac` on A and C. A is rank zero. For TP1, use `--tp 1 --host spark-node-a` on A. Check both the expert store interval logs (bytes, read count, current direct or buffered mode) and the resident-hit logs. Verify a cold start, a prompt that exceeds the hot cache and a repeat prompt. Check the cache miss counters, correct answer, absence of I/O errors and at least 12 GiB free under load. A guard trip is a failed run.

### Wave 11 reader comparison and Wave 3 cold sequence

For the owner’s `ca` comparison, C serves rank zero and A serves rank one. Use the same read-only packs and model for each run. The ordinary launcher selects `ML5_PAGER_IO=pread` explicitly. Verify the reader log on both ranks. For the second run set `--env ML5_PAGER_IO=uring` on both ranks and require the startup message reporting 128 possible reads in flight. A strict ring startup failure is a failed comparison. The cluster launcher retains the inherited `seccomp=unconfined` choice only for explicit ring use on paged ranks. `ML5_PAGER_IO=auto` keeps the standard policy and allows fallback.

1. Require all six smoke checks with Pixtral, then capture C1 and C4 using the same workloads as the baseline.
2. On the head of the idle pair use `./launch.sh prefill25 --local --tp 2 --pair ca`. It submits 6,500 tokens, twice 25,600 tokens, then 64 tokens with eight generated tokens. All four calls use different salts. This synthetic stress check has no retry. Keep the original text benchmark for speed comparisons.
3. Repeat the smoke and collect the minimum MemAvailable and the read counters on both hosts. A disconnect, worker exit, wrong generated count, cache hit in the stress run, OOM or guard trip fails the run. Preserve the first failure status and memory diagnostics before cleanup. Do not retain prompts, credentials or environment dumps.
4. Repeat on the other I/O path. Use the same six smoke cases on TP1, both TP3 chains and TP4. Check for the first-request warmup phase before graph capture and for fresh Triton compilations after readiness.

TP1 starts at one draft and measures two. A third C1 trial requires sustained evidence for two. Use `--env VLLM_ML5_TP1_TRIALS=0` for the one-draft control. TP2 reprices missing or stale depths at a 256-step period. The control is `--env VLLM_ML5_DEPTH_EXPLORE=0`. Keep the 50 GiB automatic ceiling for TP1. Standard TP3 stays resident. Use `--paged-tp3` on both pack and launch only for a separate experiment.

## Cold boot and correctness

Measure from the first scheduled rank launch to the first successful `/health`. Record the individual container start times. Use a checkpoint with no valid rank snapshots, distinguish cold and warm compiler caches, and record NFS cache conditions. Record whether `ml5-spark-cache:/cache` was populated before launch. Keep the compiler volume intact between trials. Check `/cache/startup` in each container for JSON phase timings and the worker logs for load time, b12x trial cutoff, BF12 payload counts, graph capture and workspace warmup. A snapshot restore is a separate measurement. Record minimum host MemAvailable on every rank throughout loading, graph capture and serving. Do not drop the page cache to get through preflight.

On **both TP4 and TP3**, check `VLLM_ML5_TRUNK=mxfp8`, `VLLM_ML5_GDP=mxfp8` and `VLLM_ML5_LATENT=mxfp8` on every rank. All 512 routed experts retain native MXFP4 bytes and scales. Compare against `--pure-bf16-trunk` with MTP intact, then against `--reference` with speculation disabled. Log the first warmup, first real prompt, compilation messages, cache identity and actual matrix counts.

1. Look for the 2,048-token residual threshold, 40 FFN gathers, 36 local routers and both `GDP MXFP8 bit-exact inputs=40/40` and `QKV MXFP8 bit-exact inputs=12/12`. Record any fallback. Trace one byte gather per dense FFN and two ordered plane gathers for each eligible shared FFN, GDP and QKV input. Verify the BF16 projection overlaps the first gather and the second waits for its event. Each padded row is 5,808 B for FFN or 6,128 / 6,144 B for TP4 / TP3 GDP. QKV carries 8,128 B including both BF16 index projections. A BF16 gather is 11,264 B. Check the side-stream unpack and join only for released GDP gates. Confirm QKV still has its plain copy. Compare QKV on/off on matched prompts including selected keys and logits. On the 36 shortcut blocks check that the FFN packet and BF16 latent gathers stay in order, with exactly one latent gather. For mode 2 check mixer scatter, latent gather during residual work, top-k gather, FFN values then scales alongside routed experts, and latent sum beside both shared halves. For mode 1 check shared w1 beside the latent gather. Check for duplicate reads and compare against a serial run. Check the index trial at 102,400 keys. A failed trial must keep DeepGEMM for that length.
2. Expect `Strands active=… candidates=276` with MTP. Collect all 11 TP4 or 12 TP3 shape lines on every rank. Read each mask left to right from M = 1 to 16. D selects the deep CTA, C the ordinary CTA, S a split and a dash keeps b12x. For each installed row verify its median event time is ≤ 98% of b12x on every rank, allowing for log rounding. The logged times cover the entire rotation. Compare identical rotations. Check K = 896, 2,432, 2,816, 5,632 and 7,552 against Wave 7 on matched inputs, including M = 3, 4, 12 and 16. Investigate any byte or product mismatch even if the fallback served successfully.
3. Check signed `saved_bytes`, `allocated_delta`, `pack_bench_s`, peak host memory and steady-state memory against the control. Check that all non-gates and partial masks retain plain weights. Compare `plain_retained` and `budget_mib` with the [Wave 11 allowance](docs/waves/WAVE_11_ARCHITECTURE.md). The 108 GiB admission floor has no extra budget. TP3 reserves 200 MiB before funding retained copies. Check for fresh JIT and any unprepared FixedBlockscaledQuery at first use, including the final partial chunks at 6500, 25600, 51200 and 96690 tokens. Confirm the BF16 local sum is inside the existing send kernel where eligible. Include calibration and graph capture in the cold boot time.
4. Check the five-layer profile with one 448-pixel square image, restored full model, complete expert plans, the 6,500-token `ML5 first prefill` and `ML5 startup seconds`. Exercise a large image after ready. Look for first-use JIT. Trace the extra 36 mixer windows at M = 2, 3, 4, 12, 14 and 16 on the ring and in each explicitly enabled chain bucket. Verify single publication, peer order, scale padding and a clean join before the next layer.
5. Confirm the expert-column exchange log on every rank for resident cold runs. Compare logical bytes, fabric interface, Gloo time, slowest load, and physical NFS reads. Expect about 68.42 GiB per TP4 rank or 88.40 / 88.40 / 86.34 GiB for TP3 before NFS readahead. Save the worker logs on each host and verify no collective timeouts or unexpected DBO. Record cold NFS and snapshot runs separately.

Run the remaining clients on rank zero after health passes. Adjust `URL` to the chosen row. The clients use the local API address and read `VLLM_API_KEY` from the environment. Keep the output directory private. The health endpoint is outside the authenticated v1 routes.

```sh
export URL=http://198.18.180.1:8010
export OUT="$PWD/.work.nosync/gb10-$(date +%Y%m%d-%H%M%S)"
umask 077
mkdir -p "$OUT"
curl --fail --noproxy '*' "$URL/health"
docker logs ml5-spark >"$OUT/rank0.log" 2>&1
docker cp ml5-spark:/cache/startup "$OUT/startup"
grep -E 'residual rows|local prologue|GDP MXFP8|QKV MXFP8|FixedBlockscaledQuery|Index of|Strands|Warmed up|graph captur' "$OUT/rank0.log"
python3 smoke.py --base-url "$URL"
```

Smoke checks the model ID, both reasoning efforts, parallel tool calls, the synthetic image and swapped-label scoring, then makes a raw completion. Require 6/6 checks. The binary sums should each print `1.000000`. The script enforces exact equality, stricter than the ±0.002 gate. The two calls use different random salts, forcing independent ordered forwards. Repeat the six checks on every topology. Send a normal completion after scoring to exercise restoration of ordinary execution.

## PPL gate

Use the approved 2,030-token JSONL, its independently trusted SHA-256 and a protected one-line key file. Set `TOKENS`, `PIN` and `KEY_FILE` to those inputs. The corpus is external. A generated prompt set cannot replace it. The capture commands create new files and refuse to overwrite existing ones.

The pinned headers store unscaled BF16 projections. Wave 10 converts the eligible dense projections to E4M3 with UE8M0 scales by default. On a separate TP4 run with at least 108 GiB free, add `--reference` to the launch on every rank and wait for health. Keep the same `OUT` across both captures. A previously verified compatible BF16 capture may be used if the original corpus and metadata match.

```sh
python3 tools/gate/ppl.py "$TOKENS" "$PIN" capture bf16 "$URL" "$KEY_FILE" "$OUT/bf16.json" --label tp4-bf16
```

Run the TP4 and TP3 candidates separately with default flags. Set `TP=4` or `TP=3` and update `URL` for the running profile. Preserve the reference and use unique names for each run.

```sh
python3 tools/gate/ppl.py "$TOKENS" "$PIN" capture candidate "$URL" "$KEY_FILE" "$OUT/astra-tp$TP.json" --label "ml5-spark-tp$TP"
python3 tools/gate/ppl.py "$TOKENS" "$PIN" compare "$OUT/bf16.json" "$OUT/astra-tp$TP.json" --tp "$TP"
```

Require the reference to reproduce 1.09078 and the candidate to stay within +0.08% on TP4 or +0.15% on TP3 against both the paired and published reference. Fail if even one of 2,030 tokens differs by more than one nat in absolute log probability. Exit status 1 fails the target. Status 2 means invalid evidence, including missing tokens, a bad hash or a nonfinite score. Repeat across five cold starts to check variance and retain the worst run. A change above +0.5% exceeds the competition's hard limit.

Run the identical requests in order under the default, then change just one setting per start. Disable Strands, fused RoCE, mixer overlap or ordered prefill in turn. Log actual prompt plus continuation lengths per request, maximum absolute drift, worst token ID and sign. The 2,030 scored positions span multiple requests. Compare the first differing layer on a matched replay before attributing drift to any kernel. Keep the worst run even when the average passes.

## Throughput and recall

Use an otherwise idle server. The first two commands are quick checks with the TP4 launcher. The Python probe uses exact token counts, verifies server counter deltas and records per-run results. Use the same probe and sampling settings for each candidate.

```sh
./launch.sh step --local --tp 4 --port 8010
./launch.sh prefill --local --tp 4 --port 8010
python3 probe.py --base-url "$URL" --sizes 6500 25600 51200 --reps 3 --out "$OUT/steps.json"
python3 gb10_mistral5_tg_bench.py --base-url "$URL" --label ml5-spark --reps 3 --out "$OUT/tg.json"
python3 long_context.py --base-url "$URL" --tokens 100000 --out "$OUT/long.json"
```

The long run first measures cold PP and prefix-reusing TG for C1 and C4. The separate `c4.burst` starts four new salts, each with a full prompt and 512 generated tokens. Require 400,000 computed prompt tokens at 100K, zero preemptions, positive overlap and 4/4 exact keys. Its PP ends at the last first token. TG counts 2,044 subsequent tokens from the earliest first token to the latest finish. Report `first_spread_s` and per-stream timestamps. The four concurrent retrievals need four distinct keys at 10%, 35%, 65% and 90%, correct prompt lengths and normal stop reasons. A length finish fails even with a matching prefix. Repeat at 96,700 for the historical comparison. Save each run in a separate directory. Record chat and raw C1 prose, code and JSON plus C4 aggregate code rates. Standard TP1 accepts 131,072 tokens. Run a single 100K request within its KV budget and measure C4 on shorter requests. The separate eager V2 profile still limits TP1 to 65,536 tokens.

For leaderboard comparison also run the owner's unchanged 100K shootout on each topology. Preserve its `100k.json`. Its four roughly 96K-token prompts use 1,024 completion tokens each and carry their own recall flags. All Wave 5 streams reached the length limit, including successful ones. Require all four flags on the same cold batch. The separate short-answer diagnostic above exercises exact output at known depths. Neither result substitutes for the other.

```sh
python3 - "$OUT/100k.json" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    report = json.load(source)
c4 = report["c4_100k"]
streams = c4["streams"]
if (len(streams) != 4 or c4["needles_ok"] != "4/4"
        or len({s["needle"] for s in streams if s["needle"]}) != 4
        or any(s["needle_recall_ok"] is not True or s["prompt_tokens"] < 95000
               or s["completion_tokens"] != 1024 for s in streams)
        or c4["total_prompt_tokens"] != sum(s["prompt_tokens"] for s in streams)
        or c4["total_completion_tokens"] != 4096):
    raise SystemExit("FAIL incomplete C4 or missed needle")
print("PASS 4/4", c4["pp_agg_tps"], c4["tg_c4_at_100k_agg_tps"])
PY
```

By default, confirm whole-step execution on resident ranks at 6,500 tokens and full chunks. Only for the DBO control, TP4 splits at 12,288 and TP3 splits at 7,744. Default resident verification uses two or three drafts, query lengths three or four. TP3 keeps all lanes uniform. On TP4 trace mixed C3/C4 query offsets, rows saved, graph mode and verification latency. Verify the second proposal survives any price-driven trim. Check for eager fallback and verify greedy output against the fixed-depth control. Compare per-user acceptance, actual emitted tokens per step and TG including the tail. Repeat the same prompts with unique output names for three independent C4 samples.

## A/B isolation

Apply a change to all ranks at the next launch. Keep the checkpoint, prompts, salts policy and concurrency fixed. Record a default run before changing one factor. Alternate the order over three repeats and report medians, slowest rank and variability. Test both short prompts and 100K C4. Include the last three output tokens and verify they receive no speculative credit beyond each request’s limit. For raw and chat C4 record `first_spread_s`, `last_spread_s`, `overlap_s` and the per-user median alongside aggregate TG. Verify actual graph hits for M = 12 and 16 and the tail at M = 9 or 12. Check the fused reduction trace for both sizes and compare with separate reductions. Hold MTP fixed at two for the transport and weight comparisons, then repeat the depth sweep. Check PPL and smoke after selecting a configuration.

| Question | Extra launch arguments |
|---|---|
| Full pre-KV profile | `-e VLLM_ML5_SHORT_PROFILE=0` |
| Short price and policy at 100K | `-e VLLM_ML5_LONG_DEPTH_COST=0` |
| Keep mixer reductions separate with the W8 fused boundaries | `-e VLLM_ML5_FUSE_MIXER=0` |
| Cost of the third draft | `--mtp 2`, then `--mtp 3` |
| Uniform proposals at chosen depth | `-e VLLM_ML5_PACKED_VERIFY=0` |
| W7 lane and packed settings | `-e VLLM_ML5_LANE_DEPTH=1 -e VLLM_ML5_PACKED_VERIFY=1 -e VLLM_ML5_MIN_DEPTH=1` |
| TP3 uniform acceptance | `-e VLLM_ML5_LANE_DEPTH=0 -e VLLM_ML5_MIN_DEPTH=2` |
| Independent NFS reads | `-e ML5_LOAD_EXCHANGE=0` |
| Retain large b12x bases | `-e ML5_PREFILL_SCRATCH=0` |
| No MTP | `--mtp 0` |
| Fixed schedule instead of feedback | `-e VLLM_ML5_ADAPTIVE_DEPTH=0` |
| Higher third-draft price | `-e VLLM_ML5_DEPTH_COST=0.22` |
| Separate reduction and residual | `-e VLLM_ML5_FUSE_ROCE=0` |
| Dense router, indexer and GDP reads | `-e VLLM_ML5_BF12_PROJECTIONS=0` |
| Original head GEMM | `-e VLLM_ML5_LM_HEAD_BF12=0` |
| No L2 read-ahead | `-e VLLM_ML5_L2_PREFETCH_MB=0` |
| Shared w1 beside latent transport | `-e VLLM_ML5_OVERLAP_GATHER=1` |
| Single packets and serial local projections without early shared w1 | `-e VLLM_ML5_OVERLAP_GATHER=0` |
| Serial shortcut | `-e VLLM_ML5_OVERLAP_SHORTCUT=0` |
| DeepGEMM index | `-e VLLM_ML5_B12X_INDEX=0` |
| Separate residual implementation | `-e VLLM_ML5_SM121_WIDE=0` |
| Opt into DBO | `-- --enable-dbo` |
| Local routing and BF16 gathers | `-e VLLM_ML5_SP_MXFP8_AG=0` |
| Whole residual on every rank | `-e VLLM_ML5_SP_RESIDUAL=0` |
| b12x throughout, no Strands packing | `-e VLLM_ML5_STRANDS=0` |
| BF16 attention gather | `-e VLLM_ML5_SP_MXFP8_QKV_AG=0` |
| Wave 5 FFN gathers only | `-e VLLM_ML5_SP_MXFP8_GDP_AG=0 -e VLLM_ML5_SP_MXFP8_QKV_AG=0` |
| Forbid net extra Strands bytes | `-e ML5_STRANDS_MIB=0` |
| Baseline short prefill order, cuBLASLt stays pinned for GDP | `-e VLLM_ML5_ORDER_PREFILL=0` |
| No idle burst wait | `-e VLLM_ML5_BATCH_SHORT=0` |
| Ordinary long-prompt admission | `-e VLLM_ML5_BATCH_LONG=0` |

## Acceptance targets

All W10 entries are **[E] qualification targets** for `ml5-spark:latest` with the reusable `ml5-spark-cache:/cache` volume. The engine has only been checked offline on macOS. W9 observations **[M]** come from `benchmark-logs/WAVE_9_LEADERBOARD.md`. Time includes weight conversion, calibration, warmup and graph capture.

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


For the standard profiles a preflight error can report `GiB of memory available, 108 needed` (four Sparks), `108` (three), `75` (two) or `103` (one). These are the minimum start budgets. At 108 GiB, V2 automatically uses 284 cached experts per layer on TP2 or 84 on TP1. At normal availability it retains 320 or 96. Check that the complete expert banks remain available. The runtime watchdog remains independent of admission. Preserve rank logs, exact image identity, startup traces and the raw benchmark reports with any result.
