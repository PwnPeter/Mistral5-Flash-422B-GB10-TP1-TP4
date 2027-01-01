#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Zero-Noise Fixed-Prompt A/B Benchmark Harness for Mistral 5 Flash 422B on 1x-4x GB10 (SM 12.1a).
#
# Eliminates random secrets.token_hex nonces from live benchmark runs:
#   - Prefix-cache bypass uses ONLY fixed deterministic salt indices (0, 1, 2), identical across every arm.
#   - Logs C1 AND C4 Prometheus metrics (step_ms, drafts, toks_step, steps, per_req_tg, agg_tok_s, preemptions).
#   - Logs cold prefill verification (kv_computed == prompt_tokens, server_pp_tok_s, wall pp_tok_s).
#   - Enforces <= 58 C cooling (or smart per-node thermal plateau calibration: dT/dt <= 0,
#     all nodes < 74 C, dSwTh == 0 held for --plateau-s 30s) before every arm/topology run.
#   - Captures per-node SM clocks, GPU temps, power, MemAvailable, and SW/HW Thermal Slowdown counters
#     before, during (1 Hz sampler), and after each run across spark-node-{a,b,c,d}.
#   - Drops OS page caches on all 4 nodes before every boot (prevents post-pack TP2 67->66 GiB shrinkage).
#   - Verifies exact Config.Image + RootFS.Layers SHA-256 on every rank, 6/6 smoke (Pixtral red, blue +
#     scoring 1.000000), 100K needle PASS, and optional --tp 3 --triangle verification.
set -euo pipefail

ALL_HOSTS=(spark-node-a spark-node-b spark-node-c spark-node-d)
MODEL_DIR="/mnt/ml5-422b/flat"
OUT_ROOT=""
TOPOLOGIES="tp4,tp3,tp2_uring,tp2_pread,tp1_uring"
TRIANGLE_MAP=""
MAX_TEMP_C=58
COOL_TIMEOUT_S=360
COOL_POLL_S=10
PLATEAU_S=30
PLATEAU_MAX_TEMP_C=74
PLATEAU_BAND_C=1.0
NODE_MAX_TEMPS=()
COOL_ONLY=0
STRICT_COOL=0
C1_REPS=3
C4_REPS=3
PP_REPS=2
SKIP_PUSH=0
DROP_CACHES=1
SKIP_100K=0
REQUIRE_SMOKE=1
TP2_EXPERT_GIB=""
ORDER="topo"
ARMS=()

usage() {
  cat <<'EOF'
Usage:
  run_flash_fixed_ab.sh --arm LABEL=SRC_DIR:IMAGE[:ENV1,ENV2] [--arm ...] [options]

Options:
  --arm SPEC            Arm spec: label=src_dir:docker_image[:K1=V1,K2=V2] (repeatable, required)
  --topologies CSV      Subset of: tp4,tp3,tp3_triangle,tp2_uring,tp2_pread,tp1_uring
                        (default: tp4,tp3,tp2_uring,tp2_pread,tp1_uring)
  --triangle-map PATH   3-cable triangle JSON for tp3_triangle (default: <src>/nodes-triangle3.example.json)
  --model-dir PATH      Checkpoint directory on GB10 (default: /mnt/ml5-422b/flat)
  --out DIR             Output directory (default: ~/ml5-bench/fixed-ab-YYYYmmdd-HHMMSS)
  --max-temp C          Cool all 4 GB10s to <= C deg before each run (default: 58)
  --node-max-temp SPEC  Per-node target override, e.g. spark-node-c=72 or c=72 (repeatable/CSV)
  --plateau-s SEC       Steady-state thermal plateau pass after SEC of dT/dt <= 0,
                        all nodes < --plateau-max-temp and dSwTh == 0 (default: 30; 0 disables)
  --plateau-max-temp C  Strict ceiling (< C deg) for every node during plateau pass (default: 74)
  --plateau-band-c C    Max allowed drop over --plateau-s for nodes > --max-temp (default: 1.0)
  --cool-poll-s SEC     Seconds between cooling telemetry polls (default: 10)
  --cool-timeout SEC    Max seconds to wait for cooling (default: 360)
  --cool-only           Run smart thermal calibration check and exit (no --arm needed)
  --strict-cool         Abort if cooling threshold/plateau is not reached within --cool-timeout
  --c1-reps N           Deterministic C1 salt reps (salt 0..N-1, default: 3)
  --c4-reps N           Deterministic C4 salt reps (salt 0..N-1, default: 3)
  --pp-reps N           Deterministic cold PP reps (salt 0..N-1, default: 2)
  --tp2-expert-gib N    Pin ML5_EXPERT_GIB on TP2 (e.g. 67) across all arms
  --order topo|arm      Interleave arms per topology (topo, default) or run all topologies per arm (arm)
  --skip-push           Assume images already exist on all nodes
  --no-drop-caches      Do not drop OS page caches before each boot
  --skip-100k           Skip 100K needle test (fast kernel A/B mode)
  --allow-smoke-fail    Continue benchmark even if smoke < 6/6
  -h, --help            Show this help

Example:
  ./bench/run_flash_fixed_ab.sh \
    --topologies tp4,tp3,tp2_uring,tp2_pread,tp1_uring \
    --arm baseline=/path/to/baseline-engine:ml5-spark-base:latest \
    --arm candidate=/path/to/engine:ml5-spark:latest \
    --arm candidate_scalar=/path/to/engine:ml5-spark:latest:ML5_STRANDS_WIDE_FINISH=scalar
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --arm) ARMS+=("${2:?missing --arm value}"); shift 2 ;;
    --topologies) TOPOLOGIES="${2:?missing --topologies value}"; shift 2 ;;
    --triangle-map) TRIANGLE_MAP="${2:?missing --triangle-map value}"; shift 2 ;;
    --model-dir) MODEL_DIR="${2:?missing --model-dir value}"; shift 2 ;;
    --out) OUT_ROOT="${2:?missing --out value}"; shift 2 ;;
    --max-temp) MAX_TEMP_C="${2:?missing --max-temp value}"; shift 2 ;;
    --node-max-temp) NODE_MAX_TEMPS+=("${2:?missing --node-max-temp value}"); shift 2 ;;
    --plateau-s) PLATEAU_S="${2:?missing --plateau-s value}"; shift 2 ;;
    --plateau-max-temp) PLATEAU_MAX_TEMP_C="${2:?missing --plateau-max-temp value}"; shift 2 ;;
    --plateau-band-c) PLATEAU_BAND_C="${2:?missing --plateau-band-c value}"; shift 2 ;;
    --cool-poll-s) COOL_POLL_S="${2:?missing --cool-poll-s value}"; shift 2 ;;
    --cool-timeout) COOL_TIMEOUT_S="${2:?missing --cool-timeout value}"; shift 2 ;;
    --cool-only) COOL_ONLY=1; shift ;;
    --strict-cool) STRICT_COOL=1; shift ;;
    --c1-reps) C1_REPS="${2:?missing --c1-reps value}"; shift 2 ;;
    --c4-reps) C4_REPS="${2:?missing --c4-reps value}"; shift 2 ;;
    --pp-reps) PP_REPS="${2:?missing --pp-reps value}"; shift 2 ;;
    --tp2-expert-gib) TP2_EXPERT_GIB="${2:?missing --tp2-expert-gib value}"; shift 2 ;;
    --order) ORDER="${2:?missing --order value}"; shift 2 ;;
    --skip-push) SKIP_PUSH=1; shift ;;
    --no-drop-caches) DROP_CACHES=0; shift ;;
    --skip-100k) SKIP_100K=1; shift ;;
    --allow-smoke-fail) REQUIRE_SMOKE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$COOL_ONLY" -ne 1 ] && [ "${#ARMS[@]}" -eq 0 ]; then
  echo "ERROR: at least one --arm LABEL=SRC_DIR:IMAGE[:ENVS] is required" >&2
  usage >&2
  exit 2
fi
if [ "$ORDER" != "topo" ] && [ "$ORDER" != "arm" ]; then
  echo "ERROR: --order must be 'topo' or 'arm'" >&2
  exit 2
fi

OUT_ROOT="${OUT_ROOT:-$HOME/ml5-bench/fixed-ab-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT_ROOT"
JSONL_FILE="$OUT_ROOT/results.jsonl"
touch "$JSONL_FILE"

SAMPLER_PID=""

stop_sampler() {
  if [ -n "${SAMPLER_PID:-}" ]; then
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
    SAMPLER_PID=""
  fi
}

cleanup_all() {
  stop_sampler
  if [ "$COOL_ONLY" -eq 1 ]; then
    return 0
  fi
  for h in "${ALL_HOSTS[@]}"; do
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$h" \
      "docker ps -aq --filter 'name=^ml5-' | xargs -r docker rm -f >/dev/null 2>&1 || true" \
      2>/dev/null || true
  done
}
trap cleanup_all EXIT

ensure_mounts() {
  echo "[$(date -Is)] Ensuring RO NFS /mnt/ml5-422b on B, C, D..."
  ssh -n -o BatchMode=yes spark-node-b \
    'sudo -n mkdir -p /mnt/ml5-422b; mountpoint -q /mnt/ml5-422b || sudo -n mount -t nfs4 -o ro,vers=4.2,nconnect=8,rsize=1048576,wsize=1048576 198.18.180.1:${MODEL_NFS_EXPORT:-/srv/models/NemoChonk-Flash-422B-A24B-Preview} /mnt/ml5-422b; ls /mnt/ml5-422b/flat/params.json >/dev/null'
  ssh -n -o BatchMode=yes spark-node-c \
    'sudo -n mkdir -p /mnt/ml5-422b; mountpoint -q /mnt/ml5-422b || sudo -n mount -t nfs4 -o ro,vers=4.2,nconnect=8,rsize=1048576,wsize=1048576 198.18.186.1:${MODEL_NFS_EXPORT:-/srv/models/NemoChonk-Flash-422B-A24B-Preview} /mnt/ml5-422b; ls /mnt/ml5-422b/flat/params.json >/dev/null'
  ssh -n -o BatchMode=yes spark-node-d \
    'sudo -n mkdir -p /mnt/ml5-422b; if ! mountpoint -q /mnt/ml5-422b; then sudo -n mount -t nfs4 -o ro,vers=4.2,nconnect=8,rsize=1048576,wsize=1048576 198.18.180.1:${MODEL_NFS_EXPORT:-/srv/models/NemoChonk-Flash-422B-A24B-Preview} /mnt/ml5-422b || sudo -n mount -t nfs4 -o ro,vers=4.2,nconnect=8,rsize=1048576,wsize=1048576 198.18.186.1:${MODEL_NFS_EXPORT:-/srv/models/NemoChonk-Flash-422B-A24B-Preview} /mnt/ml5-422b; fi; ls /mnt/ml5-422b/flat/params.json >/dev/null'
}

drop_caches_all() {
  if [ "$DROP_CACHES" -ne 1 ]; then
    return 0
  fi
  echo "[$(date -Is)] Dropping OS page caches across all 4 GB10s (restores full MemAvailable / 67-68 GiB TP2 experts)..."
  for h in "${ALL_HOSTS[@]}"; do
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$h" \
      "sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'" 2>/dev/null || true
  done
}

# Captures per-node SM clocks, temps, power, MemAvailable, and SW/HW Thermal Slowdown counters
# on all 4 GB10s (spark-node-a, spark-node-b, spark-node-c, spark-node-d) as JSON.
capture_telemetry() {
  local out_json="$1"
  python3 - "$out_json" "${ALL_HOSTS[@]}" <<'PY'
import concurrent.futures, json, re, subprocess, sys, time

out_json = sys.argv[1]
hosts = sys.argv[2:]

REMOTE_CMD = (
    "nvidia-smi --query-gpu=temperature.gpu,clocks.current.sm,clocks.max.sm,power.draw,utilization.gpu "
    "--format=csv,noheader,nounits; "
    "echo '---MEMINFO---'; grep -E '^(MemAvailable|MemFree|Cached):' /proc/meminfo; "
    "echo '---NVSMIQ---'; nvidia-smi -q"
)

def parse_float(val):
    try:
        return float(val.strip())
    except Exception:
        return None

def parse_us(text, label):
    # Matches e.g. "SW Thermal Slowdown : 59832560 us" or "SW Thermal Slowdown : 0 us"
    m = re.search(rf"{re.escape(label)}\s*:\s*([0-9][0-9,\.]*)\s*(us|ms|s)\b", text, re.I)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    unit = m.group(2).lower()
    if unit == "ms":
        return int(round(val * 1000.0))
    if unit == "s":
        return int(round(val * 1_000_000.0))
    return int(round(val))

def parse_active(text, label):
    m = re.search(rf"{re.escape(label)}\s*:\s*(Active|Not Active)\b", text, re.I)
    return (m.group(1).lower() == "active") if m else None

def probe_host(host):
    t0 = time.time()
    rec = {"host": host, "ts": t0, "ok": False}
    try:
        proc = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, REMOTE_CMD],
            capture_output=True, text=True, timeout=20,
        )
        if proc.returncode != 0:
            rec["error"] = proc.stderr.strip()[:200]
            return rec
        out = proc.stdout
        part_csv, _, rest = out.partition("---MEMINFO---")
        part_mem, _, part_q = rest.partition("---NVSMIQ---")
        csv_line = next((ln.strip() for ln in part_csv.splitlines() if ln.strip()), "")
        cols = [c.strip() for c in csv_line.split(",")]
        if len(cols) >= 5:
            rec["temp_c"] = parse_float(cols[0])
            rec["sm_mhz"] = parse_float(cols[1])
            rec["sm_max_mhz"] = parse_float(cols[2])
            rec["power_w"] = parse_float(cols[3])
            rec["util_pct"] = parse_float(cols[4])
        for ln in part_mem.splitlines():
            if ln.startswith("MemAvailable:"):
                rec["mem_available_gib"] = round(int(ln.split()[1]) / (1024.0 * 1024.0), 2)
        rec["sw_thermal_slowdown_active"] = parse_active(part_q, "SW Thermal Slowdown")
        rec["hw_thermal_slowdown_active"] = parse_active(part_q, "HW Thermal Slowdown")
        rec["hw_slowdown_active"] = parse_active(part_q, "HW Slowdown")
        rec["sw_power_cap_active"] = parse_active(part_q, "SW Power Cap")
        rec["sw_thermal_slowdown_us"] = parse_us(part_q, "SW Thermal Slowdown")
        rec["hw_thermal_slowdown_us"] = parse_us(part_q, "HW Thermal Slowdown")
        rec["hw_slowdown_us"] = parse_us(part_q, "HW Slowdown")
        rec["ok"] = True
    except Exception as exc:
        rec["error"] = str(exc)[:200]
    return rec

with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
    nodes = list(ex.map(probe_host, hosts))

payload = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "nodes": {n["host"]: n for n in nodes}}
with open(out_json, "w") as fh:
    json.dump(payload, fh, indent=2, sort_keys=True)

parts = []
for h in hosts:
    n = payload["nodes"][h]
    short = h.split("-")[-1] if "-" in h else h
    if not n.get("ok"):
        parts.append(f"{short}:ERR")
        continue
    sw_ms = (n["sw_thermal_slowdown_us"] / 1000.0) if n.get("sw_thermal_slowdown_us") is not None else -1.0
    parts.append(
        f"{short}={n.get('temp_c', -1):.0f}C/{n.get('sm_mhz', -1):.0f}MHz/"
        f"{n.get('mem_available_gib', -1):.1f}GiB/swTh={sw_ms:.0f}ms"
    )
print("TELEMETRY " + " | ".join(parts), flush=True)
PY
}

start_sampler() {
  local sample_jsonl="$1"
  : > "$sample_jsonl"
  (
    while true; do
      python3 - "$sample_jsonl" "${ALL_HOSTS[@]}" <<'PY' 2>/dev/null || true
import concurrent.futures, json, subprocess, sys, time
out_f, hosts = sys.argv[1], sys.argv[2:]
def one(h):
    p = subprocess.run(
        ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", h,
         "nvidia-smi --query-gpu=temperature.gpu,clocks.current.sm,power.draw,utilization.gpu --format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=8,
    )
    if p.returncode != 0:
        return h, None
    c = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
    return h, {"temp_c": float(c[0]), "sm_mhz": float(c[1]), "power_w": float(c[2]) if c[2] != "[N/A]" else None, "util_pct": float(c[3])}
with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
    rows = dict(ex.map(one, hosts))
with open(out_f, "a") as fh:
    fh.write(json.dumps({"ts": round(time.time(), 2), "nodes": rows}) + "\n")
PY
      sleep 1
    done
  ) &
  SAMPLER_PID=$!
}

summarize_telemetry() {
  local before_json="$1" after_json="$2" samples_jsonl="$3" summary_json="$4" label="$5"
  python3 - "$before_json" "$after_json" "$samples_jsonl" "$summary_json" "$label" "${ALL_HOSTS[@]}" <<'PY'
import json, statistics, sys

before = json.load(open(sys.argv[1]))["nodes"]
after = json.load(open(sys.argv[2]))["nodes"]
samples_path, summary_path, label = sys.argv[3], sys.argv[4], sys.argv[5]
hosts = sys.argv[6:]

per_host_samples = {h: {"temps": [], "clocks": [], "active_clocks": [], "powers": []} for h in hosts}
try:
    with open(samples_path) as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln).get("nodes", {})
            for h in hosts:
                s = row.get(h)
                if not s:
                    continue
                if s.get("temp_c") is not None:
                    per_host_samples[h]["temps"].append(s["temp_c"])
                if s.get("sm_mhz") is not None:
                    per_host_samples[h]["clocks"].append(s["sm_mhz"])
                    if (s.get("util_pct") or 0) >= 20:
                        per_host_samples[h]["active_clocks"].append(s["sm_mhz"])
                if s.get("power_w") is not None:
                    per_host_samples[h]["powers"].append(s["power_w"])
except FileNotFoundError:
    pass

report = {"label": label, "nodes": {}}
lines = []
for h in hosts:
    b, a = before.get(h, {}), after.get(h, {})
    sm = per_host_samples[h]
    sw_b, sw_a = b.get("sw_thermal_slowdown_us"), a.get("sw_thermal_slowdown_us")
    hw_b, hw_a = b.get("hw_thermal_slowdown_us"), a.get("hw_thermal_slowdown_us")
    sw_delta_ms = round((sw_a - sw_b) / 1000.0, 2) if (sw_a is not None and sw_b is not None) else None
    hw_delta_ms = round((hw_a - hw_b) / 1000.0, 2) if (hw_a is not None and hw_b is not None) else None
    active_clk = sm["active_clocks"] or sm["clocks"]
    entry = {
        "temp_before_c": b.get("temp_c"),
        "temp_after_c": a.get("temp_c"),
        "temp_peak_c": max(sm["temps"]) if sm["temps"] else a.get("temp_c"),
        "sm_before_mhz": b.get("sm_mhz"),
        "sm_after_mhz": a.get("sm_mhz"),
        "sm_active_min_mhz": min(active_clk) if active_clk else a.get("sm_mhz"),
        "sm_active_med_mhz": round(statistics.median(active_clk), 1) if active_clk else a.get("sm_mhz"),
        "sm_active_max_mhz": max(active_clk) if active_clk else a.get("sm_mhz"),
        "mem_avail_before_gib": b.get("mem_available_gib"),
        "sw_thermal_delta_ms": sw_delta_ms,
        "hw_thermal_delta_ms": hw_delta_ms,
        "sw_thermal_after_us": sw_a,
        "hw_thermal_after_us": hw_a,
        "samples": len(sm["temps"]),
    }
    report["nodes"][h] = entry
    short = h.split("-")[-1] if "-" in h else h
    lines.append(
        f"{short}:T={entry['temp_before_c']}->{entry['temp_after_c']}C(pk={entry['temp_peak_c']}C) "
        f"SM_load={entry['sm_active_min_mhz']}/{entry['sm_active_med_mhz']}/{entry['sm_active_max_mhz']}MHz "
        f"dSwTh={entry['sw_thermal_delta_ms']}ms dHwTh={entry['hw_thermal_delta_ms']}ms"
    )

with open(summary_path, "w") as fh:
    json.dump(report, fh, indent=2, sort_keys=True)
print(f"{label}_THERMAL " + " | ".join(lines), flush=True)
PY
}

wait_for_cooling() {
  local max_c="$1" timeout_s="$2" reason="$3" out_json="${4:-}"
  local node_spec=""
  if [ "${#NODE_MAX_TEMPS[@]}" -gt 0 ]; then
    local IFS=','
    node_spec="${NODE_MAX_TEMPS[*]}"
  fi
  local ts_now
  ts_now=$(date -Is 2>/dev/null || date -u +"%Y-%m-%dT%H:%M:%SZ")
  echo "[${ts_now}] Cooling gate (${reason}): target <= ${max_c}C, plateau=${PLATEAU_S}s (dT/dt<=0, <${PLATEAU_MAX_TEMP_C}C, dSwTh==0, band<=${PLATEAU_BAND_C}C, timeout=${timeout_s}s)..."
  python3 - "$max_c" "$timeout_s" "$PLATEAU_S" "$PLATEAU_MAX_TEMP_C" "$PLATEAU_BAND_C" \
    "$COOL_POLL_S" "$STRICT_COOL" "$node_spec" "$out_json" "${ALL_HOSTS[@]}" <<'PY'
import concurrent.futures, json, re, subprocess, sys, time

max_c = float(sys.argv[1])
timeout_s = float(sys.argv[2])
plateau_s = float(sys.argv[3])
plateau_max_c = float(sys.argv[4])
plateau_band_c = float(sys.argv[5])
poll_s = float(sys.argv[6])
strict_cool = sys.argv[7] == "1"
node_spec = sys.argv[8]
out_json = sys.argv[9]
hosts = sys.argv[10:]

def short_name(h):
    return h.split("-")[-1] if "-" in h else h

targets = {h: max_c for h in hosts}
if node_spec.strip():
    for tok in node_spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise SystemExit(f"Invalid --node-max-temp entry: {tok!r} (expected host=C)")
        k, v = tok.split("=", 1)
        k = k.strip()
        val = float(v.strip())
        matched = [h for h in hosts if h == k or short_name(h) == k]
        if not matched:
            raise SystemExit(f"Unknown host in --node-max-temp: {k!r}")
        for h in matched:
            targets[h] = val

REMOTE_COOL_CMD = (
    "nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits; "
    "echo '---NVSMIQ---'; nvidia-smi -q | grep -iE 'Thermal Slowdown' || true"
)

def parse_us(text, label):
    m = re.search(rf"{re.escape(label)}\s*:\s*([0-9][0-9,\.]*)\s*(us|ms|s)\b", text, re.I)
    if not m:
        return None
    val = float(m.group(1).replace(",", ""))
    unit = m.group(2).lower()
    if unit == "ms":
        return int(round(val * 1000.0))
    if unit == "s":
        return int(round(val * 1_000_000.0))
    return int(round(val))

def parse_active(text, label):
    m = re.search(rf"{re.escape(label)}\s*:\s*(Active|Not Active)\b", text, re.I)
    return (m.group(1).lower() == "active") if m else False

def probe(h):
    try:
        p = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", h, REMOTE_COOL_CMD],
            capture_output=True, text=True, timeout=15,
        )
        if p.returncode != 0:
            return h, {"ok": False, "error": p.stderr.strip()[:120]}
        part_t, _, part_q = p.stdout.partition("---NVSMIQ---")
        t_line = next((ln.strip() for ln in part_t.splitlines() if ln.strip()), "")
        temp = float(t_line.split(",")[0].strip())
        return h, {
            "ok": True,
            "temp_c": temp,
            "sw_active": parse_active(part_q, "SW Thermal Slowdown"),
            "hw_active": parse_active(part_q, "HW Thermal Slowdown"),
            "sw_us": parse_us(part_q, "SW Thermal Slowdown"),
            "hw_us": parse_us(part_q, "HW Thermal Slowdown"),
        }
    except Exception as exc:
        return h, {"ok": False, "error": str(exc)[:120]}

start_mono = time.monotonic()
prev = None
plateau_start = None
plateau_ref = None
plateau_polls = 0
polls = 0

def write_report(status, elapsed, held, snap, deltas):
    if not out_json:
        return
    final_nodes = {}
    for h in hosts:
        rec = dict(snap[h])
        rec["target_c"] = targets[h]
        rec["d_sw_us"] = deltas[h][0]
        rec["d_hw_us"] = deltas[h][1]
        final_nodes[h] = rec
    payload = {
        "reason": status,
        "elapsed_s": round(elapsed, 2),
        "plateau_held_s": round(held, 2),
        "max_temp_c": max_c,
        "plateau_s": plateau_s,
        "plateau_max_temp_c": plateau_max_c,
        "plateau_band_c": plateau_band_c,
        "node_targets": targets,
        "polls": polls,
        "final_nodes": final_nodes,
    }
    with open(out_json, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)

while True:
    polls += 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        snap = dict(ex.map(probe, hosts))
    now = time.monotonic()
    elapsed = now - start_mono

    deltas = {}
    for h in hosts:
        cur = snap[h]
        prv = prev[h] if prev else None
        if cur.get("ok") and prv and prv.get("ok"):
            d_sw = (cur["sw_us"] - prv["sw_us"]) if (cur["sw_us"] is not None and prv["sw_us"] is not None) else 0
            d_hw = (cur["hw_us"] - prv["hw_us"]) if (cur["hw_us"] is not None and prv["hw_us"] is not None) else 0
        else:
            d_sw = 0
            d_hw = 0
        deltas[h] = (d_sw, d_hw)

    all_ok = all(snap[h].get("ok") for h in hosts)
    no_throttle = all_ok and all(
        (not snap[h]["sw_active"]) and (not snap[h]["hw_active"])
        and deltas[h][0] == 0 and deltas[h][1] == 0
        for h in hosts
    )
    target_ok = no_throttle and all(snap[h]["temp_c"] <= targets[h] for h in hosts)

    # Smart steady-state plateau detector:
    # Requires all nodes < plateau_max_c (default 74 C), dSwTh == 0 & no active throttle,
    # dT/dt <= 0 on every node, and any node still above its target to have stabilized
    # within plateau_band_c (default 1.0 C) for >= plateau_s seconds across >= 2 polls.
    plateau_held = 0.0
    plateau_ok = False
    if plateau_s > 0 and no_throttle and all(snap[h]["temp_c"] < plateau_max_c for h in hosts):
        rising = (
            prev is not None
            and any(prev[h].get("ok") and snap[h]["temp_c"] > prev[h]["temp_c"] for h in hosts)
        )
        if rising or plateau_start is None:
            plateau_start = now
            plateau_ref = {h: snap[h]["temp_c"] for h in hosts}
            plateau_polls = 1
        else:
            still_cooling = any(
                snap[h]["temp_c"] > targets[h] and (plateau_ref[h] - snap[h]["temp_c"]) > plateau_band_c
                for h in hosts
            )
            if still_cooling:
                plateau_start = now
                plateau_ref = {h: snap[h]["temp_c"] for h in hosts}
                plateau_polls = 1
            else:
                plateau_polls += 1
                plateau_held = now - plateau_start
                if plateau_polls >= 2 and plateau_held >= plateau_s:
                    plateau_ok = True
    else:
        plateau_start = None
        plateau_ref = None
        plateau_polls = 0

    parts = []
    for h in hosts:
        s = short_name(h)
        cur = snap[h]
        if not cur.get("ok"):
            parts.append(f"{s}=ERR")
            continue
        dt_s = ""
        if prev and prev[h].get("ok"):
            diff = cur["temp_c"] - prev[h]["temp_c"]
            dt_s = f"({diff:+.0f})"
        th_s = "!SWTH" if (cur["sw_active"] or deltas[h][0] > 0) else ""
        if cur["hw_active"] or deltas[h][1] > 0:
            th_s += "!HWTH"
        parts.append(f"{s}={cur['temp_c']:.0f}C{dt_s}{th_s}")
    summary = " ".join(parts)
    state = "OK_TARGET" if target_ok else ("OK_PLATEAU" if plateau_ok else "HOT")
    ts_str = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(f"[{ts_str}] COOL_CHECK (+{elapsed:.0f}s, plat={plateau_held:.0f}/{plateau_s:.0f}s): {state} {summary}", flush=True)

    if target_ok:
        write_report("target_temp", elapsed, plateau_held, snap, deltas)
        print(f"[{ts_str}] Cooling gate PASS (target_temp after +{elapsed:.0f}s): {summary}", flush=True)
        sys.exit(0)
    if plateau_ok:
        write_report("plateau", elapsed, plateau_held, snap, deltas)
        print(f"[{ts_str}] Cooling gate PASS (plateau after +{elapsed:.0f}s, held={plateau_held:.1f}s < {plateau_max_c:.0f}C, dSwTh=0): {summary}", flush=True)
        sys.exit(0)
    if elapsed >= timeout_s:
        write_report("timeout", elapsed, plateau_held, snap, deltas)
        if strict_cool:
            print(f"FATAL: Cooling gate failed after {elapsed:.0f}s ({summary})", file=sys.stderr, flush=True)
            sys.exit(1)
        print(f"WARN: Cooling timeout after {elapsed:.0f}s ({summary}); proceeding with thermal telemetry logged.", file=sys.stderr, flush=True)
        sys.exit(0)

    prev = snap
    if poll_s > 0:
        time.sleep(poll_s)
PY
}

push_image_all() {
  local src="$1" name="$2" img="$3" out="$4"
  if [ "$SKIP_PUSH" -eq 1 ]; then
    echo "[$(date -Is)] --skip-push: assuming $img already present on all ranks"
    return 0
  fi
  (
    cd "$src"
    echo "[$(date -Is)] Pushing $img to B, C, D..."
    if ML5_TEST_NAME="$name" IMAGE="$img" ML5_IMAGE="$img" ./launch.sh push 2>&1 | tee "$out/push.log"; then
      echo "PUSH_VIA_LAUNCH_OK $img"
    else
      echo "Fallback docker save -> B, C, D for $img"
      local exp_layers
      exp_layers=$(docker image inspect --format '{{json .RootFS.Layers}}' "$img")
      for h in spark-node-b spark-node-c spark-node-d; do
        local rem_layers
        rem_layers=$(ssh -n -o BatchMode=yes "$h" "docker image inspect --format '{{json .RootFS.Layers}}' '$img' 2>/dev/null || echo NONE")
        if [ "$rem_layers" = "$exp_layers" ]; then
          echo "SKIP_PUSH $h already has exact RootFS.Layers for $img" | tee -a "$out/push.log"
        else
          docker save "$img" | ssh -o BatchMode=yes "$h" "docker load" 2>&1 | tee -a "$out/push.log"
        fi
      done
    fi
  )
}

verify_running() {
  local name="$1" img="$2" hosts="$3" outf="$4" expect_env="${5:-}"
  local exp_id exp_layers exp_sha
  exp_id=$(docker image inspect --format '{{.Id}}' "$img")
  exp_layers=$(docker image inspect --format '{{json .RootFS.Layers}}' "$img")
  exp_sha=$(printf '%s' "$exp_layers" | sha256sum | awk '{print $1}')
  echo "EXPECTED_IMAGE=$img EXPECTED_ID=$exp_id LAYERS_SHA=$exp_sha" | tee -a "$outf"
  for h in $hosts; do
    local got_cfg got_id got_layers got_sha
    got_cfg=$(ssh -n -o BatchMode=yes "$h" "docker inspect --format '{{.Config.Image}}' '$name'")
    got_id=$(ssh -n -o BatchMode=yes "$h" "docker inspect --format '{{.Image}}' '$name'")
    got_layers=$(ssh -n -o BatchMode=yes "$h" "docker image inspect --format '{{json .RootFS.Layers}}' '$got_id'")
    got_sha=$(printf '%s' "$got_layers" | sha256sum | awk '{print $1}')
    echo "LIVE_CHECK host=$h container=$name config_image=$got_cfg running_id=$got_id layers_sha=$got_sha" | tee -a "$outf"
    if [ "$got_cfg" != "$img" ] || [ "$got_layers" != "$exp_layers" ]; then
      echo "FATAL: $h ran $got_cfg ($got_sha) instead of $img ($exp_sha)" | tee -a "$outf"
      return 1
    fi
    if [ -n "$expect_env" ]; then
      if ! ssh -n -o BatchMode=yes "$h" "docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' '$name'" | grep -Fxq "$expect_env"; then
        echo "FATAL: $h missing expected env $expect_env" | tee -a "$outf"
        return 1
      fi
    fi
  done
}

capture_fail_logs() {
  local name="$1" hosts="$2" outf="$3"
  for h in $hosts; do
    echo "=== FAIL LOGS $h ($name) ===" >> "$outf"
    ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$h" "docker logs '$name' 2>&1 | tail -n 80" >> "$outf" 2>&1 || true
  done
}

# Zero-noise deterministic benchmark runner (ZERO random nonces!).
run_fixed_bench() {
  local url="$1" lbl="$2" mode="$3" arm_label="$4" topo="$5" out_json="$6" src_dir="$7"
  URL="$url" LABEL="$lbl" MODE="$mode" ARM_LABEL="$arm_label" TOPO="$topo" \
    OUT_JSON="$out_json" SRC_DIR="$src_dir" \
    C1_REPS="$C1_REPS" C4_REPS="$C4_REPS" PP_REPS="$PP_REPS" \
    SKIP_100K="$SKIP_100K" REQUIRE_SMOKE="$REQUIRE_SMOKE" \
    python3 - <<'PY'
import concurrent.futures
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request

src_dir = os.environ["SRC_DIR"]
sys.path.insert(0, src_dir)
if os.path.isdir(os.path.join(src_dir, "tests")):
    sys.path.insert(0, os.path.join(src_dir, "tests"))
import smoke  # noqa: E402

url = os.environ["URL"]
lbl = os.environ["LABEL"]
mode = os.environ["MODE"]
arm_label = os.environ["ARM_LABEL"]
topo = os.environ["TOPO"]
out_json = os.environ["OUT_JSON"]
c1_reps = int(os.environ["C1_REPS"])
c4_reps = int(os.environ["C4_REPS"])
pp_reps = int(os.environ["PP_REPS"])
skip_100k = os.environ["SKIP_100K"] == "1"
require_smoke = os.environ["REQUIRE_SMOKE"] == "1"

GAUGES = ("num_requests_running", "num_requests_waiting")
METRIC_NAMES = (
    "request_prefill_time_seconds_count",
    "request_prefill_time_seconds_sum",
    "request_prefill_kv_computed_tokens_sum",
    "request_prompt_tokens_sum",
    "request_decode_time_seconds_sum",
    "request_generation_tokens_sum",
    "request_num_preemptions_sum",
    "inter_token_latency_seconds_count",
    "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    *GAUGES,
)
METRIC_RE = re.compile(r"^vllm:(\w+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?$", re.M)

# Fixed deterministic prompts (ZERO random nonces!).
# Prefix-cache bypass uses ONLY fixed deterministic salt index 0, 1, 2 (identical across every arm).
C1_PROMPT = "The Lighthouse Keeper\n\nChapter 1\n\n"
C4_PROMPTS = (
    "Story 0: In the year 2099, the ocean currents shifted along the northern shelf.\n\n",
    "Story 1: In the year 2099, the orbital elevators dimmed during the solstice storm.\n\n",
    "Story 2: In the year 2099, the archival vaults beneath the glacier opened.\n\n",
    "Story 3: In the year 2099, the deep-sea relays began transmitting a slow chorus.\n\n",
)
PP_FILLER = "The quick brown fox jumps over the lazy dog near the mountain stream. "


def post(path, **body):
    body.setdefault("model", "mistral-5-flash")
    req = urllib.request.Request(
        url + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read().decode())


def chat(text, effort="low", **fields):
    res = post(
        "/v1/chat/completions",
        messages=[{"role": "user", "content": text}],
        temperature=0,
        max_tokens=2000 if effort == "max" else 1000,
        reasoning_effort=effort,
        **fields,
    )
    return res["choices"][0]["message"]


def snapshot_metrics():
    txt = urllib.request.urlopen(url + "/metrics", timeout=30).read().decode()
    counts = {name: 0.0 for name in METRIC_NAMES}
    for name, raw in METRIC_RE.findall(txt):
        if name in counts:
            val = float(raw)
            if math.isfinite(val):
                counts[name] += val
    return counts


def wait_settled(before, expected_reqs, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    last = before
    while True:
        time.sleep(0.5)
        last = snapshot_metrics()
        done = last["request_prefill_time_seconds_count"] - before["request_prefill_time_seconds_count"]
        idle = all(last[g] == 0.0 for g in GAUGES)
        if done >= expected_reqs and idle:
            return {k: last[k] - before[k] for k in METRIC_NAMES}
        if time.monotonic() >= deadline:
            return {k: last[k] - before[k] for k in METRIC_NAMES}


summary = {
    "arm": arm_label,
    "topo": topo,
    "mode": mode,
    "label": lbl,
    "smoke": {},
    "c1": [],
    "c4": [],
    "pp": [],
    "needle_100k": None,
}

# 1. 6/6 Smoke Gate (Pixtral red, blue + exact scoring 1.000000)
ok_cnt = 0
for key, task, effort, ans in (
    ("low_math", "What is 17 times 23?", "low", "391"),
    ("max_math", "How many primes lie between 100 and 200?", "max", "21"),
):
    r = chat(task + " Answer with the number only.", effort)
    ok = re.findall(r"\d+", r["content"] or "") == [ans]
    print(f"SMOKE {effort} math: {'PASS' if ok else 'FAIL'} ({(r['content'] or '')[:40]})", flush=True)
    summary["smoke"][key] = ok
    ok_cnt += int(ok)

weather = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
calls = chat("What is the weather in Lyon and in Porto?", tools=[weather]).get("tool_calls") or []
got = sorted((c["function"]["name"], json.loads(c["function"]["arguments"])["city"]) for c in calls)
ok = got == [("get_weather", "Lyon"), ("get_weather", "Porto")]
print(f"SMOKE tools: {'PASS' if ok else 'FAIL'}", flush=True)
summary["smoke"]["tools"] = ok
ok_cnt += int(ok)

r = (chat([{"type": "text", "text": "Name the two colors from left to right. Only the colors in English."}, smoke.image()])["content"] or "").lower()
ok = re.findall(r"\b(?:blue|red)\b", r) == ["red", "blue"]
print(f"SMOKE Pixtral: {'PASS' if ok else 'FAIL'} ({r[:40]})", flush=True)
summary["smoke"]["pixtral"] = ok
ok_cnt += int(ok)


def scores(labels, salt_tag):
    res = post(
        "/generative_scoring",
        query="Complete the sequence. ",
        items=["1 2 3", "A B C"],
        label_token_ids=labels,
        apply_softmax=True,
        cache_salt=f"fixed-smoke-score-{salt_tag}",
    )["data"]
    return [x["score"] for x in res]


pairs = list(zip(scores([1024, 1025], "fwd"), scores([1025, 1024], "rev"), strict=True))
ok = all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and abs((x + y) - 1.0) < 1e-6 for x, y in pairs)
print(
    f"SMOKE scoring: {'PASS' if ok else 'FAIL'}",
    *(f"{x:.4f}+{y:.4f}={x + y:.6f}" for x, y in pairs),
    flush=True,
)
summary["smoke"]["scoring"] = ok
summary["smoke"]["scoring_sums"] = [round(x + y, 6) for x, y in pairs]
ok_cnt += int(ok)

raw = post("/v1/completions", prompt="The first three primes are", max_tokens=16, temperature=0, cache_salt="fixed-smoke-raw")
ok = bool(raw["choices"][0]["text"].strip())
print(f"SMOKE raw: {'PASS' if ok else 'FAIL'}", flush=True)
summary["smoke"]["raw"] = ok
ok_cnt += int(ok)

summary["smoke"]["passed"] = ok_cnt
summary["smoke"]["total"] = 6
print(f"{lbl}_SMOKE={ok_cnt}/6", flush=True)
if require_smoke and ok_cnt != 6:
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    raise SystemExit(f"FATAL: {lbl} smoke failed ({ok_cnt}/6)")

# 2. Fixed-Prompt C1 Decode (deterministic salt_idx 0, 1, 2)
c1_max_toks = 64 if mode == "tp1" else 256 if mode in ("tp3", "tp4") else 128
c1_count = min(c1_reps, 2) if mode == "tp1" else c1_reps
for salt_idx in range(c1_count):
    before = snapshot_metrics()
    t0 = time.monotonic()
    res = post(
        "/v1/completions",
        prompt=C1_PROMPT,
        max_tokens=c1_max_toks,
        ignore_eos=True,
        temperature=0,
        cache_salt=f"fixed-c1-s{salt_idx}",
    )
    wall = time.monotonic() - t0
    diff = wait_settled(before, expected_reqs=1)
    sec = diff["request_decode_time_seconds_sum"]
    steps = diff["spec_decode_num_drafts_total"]
    draft_toks = diff["spec_decode_num_draft_tokens_total"]
    acc = diff["spec_decode_num_accepted_tokens_total"]
    itl_steps = diff["inter_token_latency_seconds_count"]
    preempt = int(diff["request_num_preemptions_sum"])
    ct = int(res["usage"]["completion_tokens"])
    step_ms = 1000.0 * sec / max(steps, 1.0)
    itl_step_ms = 1000.0 * sec / max(itl_steps, 1.0)
    mean_drafts = draft_toks / max(steps, 1.0)
    toks_step = (1.0 + acc / steps) if steps > 0 else 1.0
    tg_tok_s = toks_step * steps / max(sec, 1e-6)
    wall_tg = ct / max(wall, 1e-6)
    row = {
        "salt": salt_idx,
        "step_ms": round(step_ms, 3),
        "itl_step_ms": round(itl_step_ms, 3),
        "drafts": round(mean_drafts, 3),
        "toks_step": round(toks_step, 3),
        "steps": int(round(steps)),
        "tg_tok_s": round(tg_tok_s, 2),
        "wall_tg": round(wall_tg, 2),
        "ct": ct,
        "wall_s": round(wall, 3),
        "preemptions": preempt,
    }
    summary["c1"].append(row)
    print(
        f"{lbl}_C1_S{salt_idx} step_ms={step_ms:.2f} itl_ms={itl_step_ms:.2f} "
        f"drafts={mean_drafts:.2f} toks_step={toks_step:.2f} steps={int(round(steps))} "
        f"tg_tok_s={tg_tok_s:.2f} wall_tg={wall_tg:.2f} ct={ct} wall_s={wall:.2f} preempt={preempt}",
        flush=True,
    )

if summary["c1"]:
    c1_med = {
        "step_ms": round(statistics.median(r["step_ms"] for r in summary["c1"]), 3),
        "drafts": round(statistics.median(r["drafts"] for r in summary["c1"]), 3),
        "toks_step": round(statistics.median(r["toks_step"] for r in summary["c1"]), 3),
        "tg_tok_s": round(statistics.median(r["tg_tok_s"] for r in summary["c1"]), 2),
        "wall_tg": round(statistics.median(r["wall_tg"] for r in summary["c1"]), 2),
    }
    summary["c1_median"] = c1_med
    print(
        f"{lbl}_C1_MEDIAN step_ms={c1_med['step_ms']:.2f} drafts={c1_med['drafts']:.2f} "
        f"toks_step={c1_med['toks_step']:.2f} tg_tok_s={c1_med['tg_tok_s']:.2f} wall_tg={c1_med['wall_tg']:.2f}",
        flush=True,
    )

# 3. Fixed-Prompt C4 Concurrent Decode WITH full Prometheus step_ms / drafts / toks_step telemetry
if mode != "tp1":
    c4_max_toks = 256 if mode in ("tp3", "tp4") else 128
    c4_count = min(c4_reps, 2) if mode == "tp2" else c4_reps
    for salt_idx in range(c4_count):
        before = snapshot_metrics()
        t0 = time.monotonic()

        def one(i, s=salt_idx):
            return post(
                "/v1/completions",
                prompt=C4_PROMPTS[i],
                max_tokens=c4_max_toks,
                ignore_eos=True,
                temperature=0,
                cache_salt=f"fixed-c4-s{s}-r{i}",
            )["usage"]["completion_tokens"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            cts = list(ex.map(one, range(4)))
        wall = time.monotonic() - t0
        diff = wait_settled(before, expected_reqs=4)
        sec_sum = diff["request_decode_time_seconds_sum"]
        steps = diff["spec_decode_num_drafts_total"]
        draft_toks = diff["spec_decode_num_draft_tokens_total"]
        acc = diff["spec_decode_num_accepted_tokens_total"]
        preempt = int(diff["request_num_preemptions_sum"])
        # For N concurrent requests, request_decode_time_seconds_sum and spec_decode_num_drafts_total
        # both scale by N, so 1000 * sec_sum / steps is the exact request-weighted mean step_ms!
        step_ms = 1000.0 * sec_sum / max(steps, 1.0)
        mean_drafts = draft_toks / max(steps, 1.0)
        toks_step = (1.0 + acc / steps) if steps > 0 else 1.0
        per_req_tg = toks_step * steps / max(sec_sum, 1e-6)
        agg_tok_s = sum(cts) / max(wall, 1e-6)
        row = {
            "salt": salt_idx,
            "agg_tok_s": round(agg_tok_s, 2),
            "step_ms": round(step_ms, 3),
            "drafts": round(mean_drafts, 3),
            "toks_step": round(toks_step, 3),
            "steps": int(round(steps)),
            "per_req_tg": round(per_req_tg, 2),
            "total_toks": int(sum(cts)),
            "wall_s": round(wall, 3),
            "preemptions": preempt,
        }
        summary["c4"].append(row)
        print(
            f"{lbl}_C4_S{salt_idx} agg_tok_s={agg_tok_s:.2f} step_ms={step_ms:.2f} "
            f"drafts={mean_drafts:.2f} toks_step={toks_step:.2f} steps={int(round(steps))} "
            f"per_req_tg={per_req_tg:.2f} total_toks={sum(cts)} wall_s={wall:.2f} preempt={preempt}",
            flush=True,
        )

    if summary["c4"]:
        c4_med = {
            "agg_tok_s": round(statistics.median(r["agg_tok_s"] for r in summary["c4"]), 2),
            "step_ms": round(statistics.median(r["step_ms"] for r in summary["c4"]), 3),
            "drafts": round(statistics.median(r["drafts"] for r in summary["c4"]), 3),
            "toks_step": round(statistics.median(r["toks_step"] for r in summary["c4"]), 3),
            "wall_s": round(statistics.median(r["wall_s"] for r in summary["c4"]), 3),
        }
        summary["c4_median"] = c4_med
        print(
            f"{lbl}_C4_MEDIAN agg_tok_s={c4_med['agg_tok_s']:.2f} step_ms={c4_med['step_ms']:.2f} "
            f"drafts={c4_med['drafts']:.2f} toks_step={c4_med['toks_step']:.2f} wall_s={c4_med['wall_s']:.2f}",
            flush=True,
        )

# 4. Cold Prefill (PP25K on TP4/TP3/TP2, PP6K on TP1) with kv_computed cold verification
pp_tag = "PP6K" if mode == "tp1" else "PP25K"
pp_repeat = 450 if mode == "tp1" else 1900
pp_prompt = "Fixed prefill benchmark document.\n" + (PP_FILLER * pp_repeat) + "\nSummarize in one sentence."
for salt_idx in range(pp_reps):
    before = snapshot_metrics()
    t0 = time.monotonic()
    rpp = post(
        "/v1/completions",
        prompt=pp_prompt,
        max_tokens=1,
        temperature=0,
        cache_salt=f"fixed-pp-s{salt_idx}",
    )
    wall = time.monotonic() - t0
    diff = wait_settled(before, expected_reqs=1)
    pt = int(rpp["usage"]["prompt_tokens"])
    kv_comp = int(round(diff["request_prefill_kv_computed_tokens_sum"]))
    srv_s = diff["request_prefill_time_seconds_sum"]
    cold_ok = abs(kv_comp - pt) <= 1
    srv_pp = (pt / srv_s) if srv_s > 0 else 0.0
    wall_pp = pt / max(wall, 1e-6)
    row = {
        "salt": salt_idx,
        "prompt_tokens": pt,
        "kv_computed": kv_comp,
        "cold_ok": cold_ok,
        "ttft_s": round(wall, 3),
        "pp_tok_s": round(wall_pp, 1),
        "server_prefill_s": round(srv_s, 3),
        "server_pp_tok_s": round(srv_pp, 1),
    }
    summary["pp"].append(row)
    print(
        f"{lbl}_{pp_tag}_S{salt_idx} prompt_tokens={pt} kv_computed={kv_comp} cold_ok={cold_ok} "
        f"ttft_s={wall:.2f} pp_tok_s={wall_pp:.1f} server_s={srv_s:.2f} server_pp={srv_pp:.1f}",
        flush=True,
    )

if summary["pp"]:
    pp_med = {
        "pp_tok_s": round(statistics.median(r["pp_tok_s"] for r in summary["pp"]), 1),
        "server_pp_tok_s": round(statistics.median(r["server_pp_tok_s"] for r in summary["pp"]), 1),
        "ttft_s": round(statistics.median(r["ttft_s"] for r in summary["pp"]), 3),
        "all_cold": all(r["cold_ok"] for r in summary["pp"]),
    }
    summary["pp_median"] = pp_med
    print(
        f"{lbl}_{pp_tag}_MEDIAN pp_tok_s={pp_med['pp_tok_s']:.1f} "
        f"server_pp={pp_med['server_pp_tok_s']:.1f} ttft_s={pp_med['ttft_s']:.2f} all_cold={pp_med['all_cold']}",
        flush=True,
    )

# 5. Cold 100K Needle Gate on TP3 / TP3_TRIANGLE / TP4 (fixed deterministic archive!)
if mode in ("tp3", "tp4") and not skip_100k:
    archive_id = "FIXED-ARCHIVE-00"
    needle = f"FLASH-NEEDLE-{archive_id}-7429"
    lines = [f"Telemetry archive {archive_id}."]
    n_lines = 4500
    mid = n_lines // 2
    for i in range(n_lines):
        if i == mid:
            lines.append(f"CRITICAL MARKER: The verification token for archive {archive_id} is {needle}. Remember it exactly.")
        else:
            lines.append(f"Row {archive_id}-{i:05d}: valve {(i * 7) % 31} flow {100 + (i * 13) % 90} L/min pressure {40 + (i * 11) % 70} kPa.")
    lines.append(
        f"\nFirst print the exact CRITICAL MARKER verification token for archive {archive_id}, "
        "then summarize the archive in 120 words."
    )
    p100 = "\n".join(lines)
    before = snapshot_metrics()
    t0 = time.monotonic()
    r100 = post(
        "/v1/chat/completions",
        messages=[{"role": "user", "content": p100}],
        temperature=0,
        max_tokens=1536,
        reasoning_effort="low",
        cache_salt="fixed-100k-s0",
    )
    dt = time.monotonic() - t0
    diff = wait_settled(before, expected_reqs=1)
    pt100 = int(r100["usage"]["prompt_tokens"])
    comp_toks_100k = int(r100["usage"]["completion_tokens"])
    kv100 = int(round(diff["request_prefill_kv_computed_tokens_sum"]))
    txt100 = r100["choices"][0]["message"].get("content") or ""
    found = needle in txt100
    summary["needle_100k"] = {
        "prompt_tokens": pt100,
        "kv_computed": kv100,
        "completion_tokens": comp_toks_100k,
        "total_s": round(dt, 2),
        "needle": found,
    }
    print(
        f"{lbl}_100K prompt_tokens={pt100} kv_computed={kv100} completion_tokens={comp_toks_100k} "
        f"total_s={dt:.2f} needle={found}",
        flush=True,
    )

with open(out_json, "w") as fh:
    json.dump(summary, fh, indent=2, sort_keys=True)
PY
}

triangle_hosts_from_map() {
  local map_file="$1"
  python3 - "$map_file" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
nodes = sorted(doc["nodes"], key=lambda n: n["rank"])
print(" ".join(n["name"] for n in nodes))
PY
}

parse_arm() {
  local spec="$1"
  local label="${spec%%=*}"
  local rest="${spec#*=}"
  local src="${rest%%:*}"
  rest="${rest#*:}"
  # Image may contain a tag colon (e.g. ml5-spark:latest) and optional extra env after a 2nd colon.
  local img env_csv=""
  if [[ "$rest" == *:*:* ]]; then
    local name_part="${rest%%:*}"
    local after_first="${rest#*:}"
    local tag_part="${after_first%%:*}"
    env_csv="${after_first#*:}"
    img="${name_part}:${tag_part}"
  elif [[ "$rest" == *:*=* ]]; then
    img="${rest%%:*}"
    env_csv="${rest#*:}"
  else
    img="$rest"
  fi
  printf '%s\n%s\n%s\n%s\n' "$label" "$src" "$img" "$env_csv"
}

run_one_arm_topo() {
  local spec="$1" topo="$2"
  local parsed
  mapfile -t parsed < <(parse_arm "$spec")
  local arm_label="${parsed[0]}" src="${parsed[1]}" img="${parsed[2]}" env_csv="${parsed[3]}"
  local safe_arm="${arm_label//[^a-z0-9-]/-}"
  local container_name="ml5-ab-${safe_arm}"
  local out="$OUT_ROOT/${arm_label}"
  mkdir -p "$out"

  local extra_env_flags=()
  if [ -n "$env_csv" ]; then
    local _kvs=()
    IFS=',' read -ra _kvs <<< "$env_csv"
    for kv in "${_kvs[@]}"; do
      [ -n "$kv" ] && extra_env_flags+=(-e "$kv")
    done
  fi
  if [ -n "$TP2_EXPERT_GIB" ] && [[ "$topo" == tp2_* ]]; then
    extra_env_flags+=(-e "ML5_EXPERT_GIB=${TP2_EXPERT_GIB}")
  fi

  local tag="$topo"
  local lbl="${arm_label}_${topo}"
  local hosts="" mode="" expect_env="" default_url="http://198.18.180.1:8010"
  local start_args=()
  local pack_dir=""

  cleanup_all
  wait_for_cooling "$MAX_TEMP_C" "$COOL_TIMEOUT_S" "${arm_label}/${topo}" "$out/${tag}-cool.json"

  case "$topo" in
    tp4)
      mode="tp4"
      hosts="spark-node-a spark-node-b spark-node-d spark-node-c"
      start_args=(start --tp 4 --model-dir "$MODEL_DIR" "${extra_env_flags[@]}")
      ;;
    tp3)
      mode="tp3"
      hosts="spark-node-a spark-node-b spark-node-d"
      start_args=(start --tp 3 --chain abd --model-dir "$MODEL_DIR" "${extra_env_flags[@]}")
      ;;
    tp3_triangle)
      mode="tp3"
      local tmap="${TRIANGLE_MAP:-$src/nodes-triangle3.example.json}"
      if [ ! -f "$tmap" ]; then
        echo "FATAL: triangle map not found: $tmap" >&2
        return 1
      fi
      hosts=$(triangle_hosts_from_map "$tmap")
      expect_env="SPARKNET_ROCE_TOPOLOGY=direct"
      start_args=(start --tp 3 --triangle "$tmap" --model-dir "$MODEL_DIR" "${extra_env_flags[@]}")
      ;;
    tp2_uring|tp2_pread)
      mode="tp2"
      local io_mode="${topo#tp2_}"
      hosts="spark-node-a spark-node-c"
      default_url="http://198.18.186.4:8010"
      pack_dir="/mnt/ml5-422b/fixed-ab-packs-tp2-${safe_arm}"
      mkdir -p "$pack_dir"
      if [ ! -f "$pack_dir/experts-0of2.json" ]; then
        echo "[$(date -Is)] === ${arm_label}: PACK TP2 ==="
        (cd "$src" && ML5_TEST_NAME="$container_name" IMAGE="$img" ML5_IMAGE="$img" \
          ./launch.sh pack --tp 2 --model-dir "$MODEL_DIR" --packs "$pack_dir" 2>&1 | tee "$out/tp2-pack.log")
      fi
      start_args=(start --tp 2 --pair ca --model-dir "$MODEL_DIR" --packs "$pack_dir" -e "ML5_PAGER_IO=${io_mode}" "${extra_env_flags[@]}")
      ;;
    tp1_uring)
      mode="tp1"
      hosts="spark-node-a"
      pack_dir="/mnt/ml5-422b/fixed-ab-packs-tp1-${safe_arm}"
      mkdir -p "$pack_dir"
      if [ ! -f "$pack_dir/experts-0of1.json" ]; then
        echo "[$(date -Is)] === ${arm_label}: PACK TP1 ==="
        (cd "$src" && ML5_TEST_NAME="$container_name" IMAGE="$img" ML5_IMAGE="$img" \
          ./launch.sh pack --tp 1 --model-dir "$MODEL_DIR" --packs "$pack_dir" 2>&1 | tee "$out/tp1-pack.log")
      fi
      start_args=(start --tp 1 --host spark-node-a --model-dir "$MODEL_DIR" --packs "$pack_dir" -e "ML5_PAGER_IO=uring" "${extra_env_flags[@]}")
      ;;
    *)
      echo "FATAL: unsupported topology '$topo'" >&2
      return 1
      ;;
  esac

  drop_caches_all
  capture_telemetry "$out/${tag}-telemetry-before.json"

  echo "[$(date -Is)] === FIXED-AB ${arm_label} :: ${topo} (${img}) ==="
  local t0 boot_s boot_ok=0
  t0=$(date +%s)
  if (cd "$src" && ML5_TEST_NAME="$container_name" IMAGE="$img" ML5_IMAGE="$img" \
      timeout 360 ./launch.sh "${start_args[@]}" 2>&1 | tee "$out/${tag}-boot.log"); then
    boot_s=$(( $(date +%s) - t0 ))
    boot_ok=1
    echo "${lbl}_BOOT_S=${boot_s}" | tee "$out/${tag}-boot.s"
    verify_running "$container_name" "$img" "$hosts" "$out/${tag}-verify.txt" "$expect_env"
    local url
    url=$(grep -oE 'http://[0-9.]+:8010' "$out/${tag}-boot.log" | tail -n 1 || echo "$default_url")

    start_sampler "$out/${tag}-samples.jsonl"
    run_fixed_bench "$url" "$lbl" "$mode" "$arm_label" "$topo" "$out/${tag}-bench.json" "$src" \
      2>&1 | tee "$out/${tag}-bench.log" || true
    stop_sampler

    if [ "$mode" = "tp3" ] || [ "$mode" = "tp4" ]; then
      docker logs "$container_name" 2>&1 | grep -iE "strands|FixedBlockscaledQuery|not prepared" | tail -n 30 > "$out/${tag}-strands.txt" || true
      local lazy
      lazy=$(docker logs "$container_name" 2>&1 | grep -c "was not prepared before its first use" || true)
      echo "${lbl}_LAZY_WARNS=${lazy}" | tee -a "$out/${tag}-strands.txt"
    fi
  else
    boot_s=$(( $(date +%s) - t0 ))
    echo "BOOT_FAIL_${lbl}" | tee -a "$out/${tag}-boot.log"
    capture_fail_logs "$container_name" "$hosts" "$out/${tag}-boot-fail.log"
  fi

  capture_telemetry "$out/${tag}-telemetry-after.json"
  summarize_telemetry \
    "$out/${tag}-telemetry-before.json" \
    "$out/${tag}-telemetry-after.json" \
    "$out/${tag}-samples.jsonl" \
    "$out/${tag}-telemetry.json" \
    "$lbl"

  # Append merged record into results.jsonl
  python3 - "$out/${tag}-bench.json" "$out/${tag}-telemetry.json" "$out/${tag}-cool.json" "$out/${tag}-boot.log" \
    "$out/${tag}-verify.txt" "$out/${tag}-strands.txt" "$JSONL_FILE" \
    "$arm_label" "$topo" "$img" "$env_csv" "$boot_ok" "$boot_s" <<'PY'
import json, os, re, sys
(bench_f, tel_f, cool_f, boot_f, ver_f, str_f, jsonl_f,
 arm, topo, img, env_csv, boot_ok, boot_s) = sys.argv[1:14]
rec = {
    "arm": arm,
    "topo": topo,
    "image": img,
    "extra_env": env_csv,
    "boot_ok": boot_ok == "1",
    "boot_s": int(boot_s),
}
if os.path.exists(bench_f):
    rec["bench"] = json.load(open(bench_f))
if os.path.exists(tel_f):
    rec["telemetry"] = json.load(open(tel_f))
if os.path.exists(cool_f):
    rec["cooling"] = json.load(open(cool_f))
if os.path.exists(boot_f):
    bt = open(boot_f).read()
    m = re.findall(r"(\d+)\s+GiB of it for experts", bt)
    if m:
        rec["expert_gib"] = int(m[0])
if os.path.exists(ver_f):
    vt = open(ver_f).read()
    m = re.search(r"LAYERS_SHA=([0-9a-f]+)", vt)
    if m:
        rec["layers_sha256"] = m.group(1)
    rec["verify_ok"] = "FATAL:" not in vt
if os.path.exists(str_f):
    st = open(str_f).read()
    m = re.search(r"Strands active=(\d+) candidates=(\d+)", st)
    if m:
        rec["strands_active"] = f"{m.group(1)}/{m.group(2)}"
    m = re.search(r"_LAZY_WARNS=(\d+)", st)
    if m:
        rec["lazy_warns"] = int(m.group(1))
with open(jsonl_f, "a") as fh:
    fh.write(json.dumps(rec, sort_keys=True) + "\n")
PY

  cleanup_all
}

write_markdown_summary() {
  python3 - "$JSONL_FILE" "$OUT_ROOT/SUMMARY.md" <<'PY'
import json, sys

jsonl_f, md_f = sys.argv[1], sys.argv[2]
rows = [json.loads(ln) for ln in open(jsonl_f) if ln.strip()]
lines = [
    "# Mistral 5 Flash 422B — Fixed-Prompt Zero-Noise A/B Summary",
    "",
    "| Topo | Arm | Boot / ExpGiB / Strands | Cool | Smoke | C1 Med (`tg` / `ms` @ `t/s`) | C4 Med (`agg` / `ms` @ `t/s`, `k`) | Cold PP (`wall` / `srv`) | 100K Needle | Peak Temp / Min Load SM / dSwTh |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
]
for r in rows:
    b = r.get("bench") or {}
    t = (r.get("telemetry") or {}).get("nodes") or {}
    c = r.get("cooling") or {}
    cool_s = (
        f"{c['elapsed_s']:.0f}s/{c['reason'][:4]}" if c.get("reason") else "—"
    )
    smoke = f"{b['smoke']['passed']}/{b['smoke']['total']}" if b.get("smoke") else "FAIL"
    c1 = b.get("c1_median")
    c1_s = f"{c1['tg_tok_s']:.2f} / {c1['step_ms']:.2f}ms @ {c1['toks_step']:.2f}" if c1 else "—"
    c4 = b.get("c4_median")
    c4_s = f"{c4['agg_tok_s']:.2f} / {c4['step_ms']:.2f}ms @ {c4['toks_step']:.2f} (d={c4['drafts']:.2f})" if c4 else "—"
    pp = b.get("pp_median")
    pp_s = f"{pp['pp_tok_s']:.1f} / {pp['server_pp_tok_s']:.1f}" + ("" if pp.get("all_cold") else " ⚠️CACHE") if pp else "—"
    n100 = b.get("needle_100k")
    n100_s = f"{'PASS' if n100['needle'] else 'FAIL'} ({n100['prompt_tokens']})" if n100 else "—"
    temps = [v["temp_peak_c"] for v in t.values() if v.get("temp_peak_c") is not None]
    sms = [v["sm_active_min_mhz"] for v in t.values() if v.get("sm_active_min_mhz") is not None]
    sws = [v["sw_thermal_delta_ms"] for v in t.values() if v.get("sw_thermal_delta_ms") is not None]
    th_s = (
        f"pk={max(temps):.0f}C / minSM={min(sms):.0f}MHz / dSwTh={sum(sws):.0f}ms"
        if (temps and sms and sws) else "—"
    )
    meta = f"{r['boot_s']}s"
    if r.get("expert_gib"):
        meta += f" / {r['expert_gib']}G"
    if r.get("strands_active"):
        meta += f" / {r['strands_active']}"
    lines.append(
        f"| `{r['topo']}` | `{r['arm']}` | {meta} | {cool_s} | {smoke} | {c1_s} | {c4_s} | {pp_s} | {n100_s} | {th_s} |"
    )

with open(md_f, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
PY
}

if [ "$COOL_ONLY" -eq 1 ]; then
  wait_for_cooling "$MAX_TEMP_C" "$COOL_TIMEOUT_S" "cool-only" "$OUT_ROOT/cool.json"
  exit $?
fi

ensure_mounts

# Push every unique arm image once upfront.
declare -A PUSHED_IMAGES=()
for spec in "${ARMS[@]}"; do
  mapfile -t parsed < <(parse_arm "$spec")
  arm_label="${parsed[0]}" src="${parsed[1]}" img="${parsed[2]}"
  if [ -z "${PUSHED_IMAGES[$img]+x}" ]; then
    safe_arm="${arm_label//[^a-z0-9-]/-}"
    mkdir -p "$OUT_ROOT/${arm_label}"
    push_image_all "$src" "ml5-ab-${safe_arm}" "$img" "$OUT_ROOT/${arm_label}"
    PUSHED_IMAGES["$img"]=1
  fi
done

IFS=',' read -r -a TOPO_LIST <<< "$TOPOLOGIES"

if [ "$ORDER" = "topo" ]; then
  for topo in "${TOPO_LIST[@]}"; do
    for spec in "${ARMS[@]}"; do
      run_one_arm_topo "$spec" "$topo"
    done
  done
else
  for spec in "${ARMS[@]}"; do
    for topo in "${TOPO_LIST[@]}"; do
      run_one_arm_topo "$spec" "$topo"
    done
  done
fi

# Clean temporary fixed-ab pack dirs on completion
for spec in "${ARMS[@]}"; do
  mapfile -t parsed < <(parse_arm "$spec")
  safe_arm="${parsed[0]//[^a-z0-9-]/-}"
  rm -rf "/mnt/ml5-422b/fixed-ab-packs-tp2-${safe_arm:?}" "/mnt/ml5-422b/fixed-ab-packs-tp1-${safe_arm:?}" 2>/dev/null || true
done

echo "[$(date -Is)] === GENERATING FIXED-PROMPT A/B SUMMARY ==="
write_markdown_summary
echo "[$(date -Is)] FLASH_FIXED_AB_DONE=0 ($OUT_ROOT/SUMMARY.md)" | tee "$OUT_ROOT/done.flag"
