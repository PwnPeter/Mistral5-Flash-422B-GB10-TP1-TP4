#!/bin/bash
# `vllm serve` with a memory guard. The GPU of a DGX Spark allocates from the node's only memory,
# and a node that runs out of it stops answering, even to ssh. So vLLM is killed before that. The
# container then ends (`docker run --init`) and its memory is free again.
set -euo pipefail

# Names the directory of the snapshots: other patches may store the same weights differently.
read -r ML5_PATCHES_REVISION _ </opt/ml5/patches.sha256
export ML5_PATCHES_REVISION

guard() {
  local floor=$((${ML5_MIN_FREE_GIB:-10} * 1048576)) key kb
  local warn=$((floor + 4 * 1048576))
  while sleep 1 && kill -0 $$ 2>/dev/null; do
    while read -r key kb _; do
      [[ $key != MemAvailable: ]] || break
    done </proc/meminfo
    if [[ $key == MemAvailable: ]] && ((kb < warn && kb >= floor)); then
      # Record only crossings of quarter-GiB boundaries, never request data.
      echo "ml5: low memory, $((kb / 1024)) MiB available, guard $((floor / 1024)) MiB" >&2
      warn=$((kb / 262144 * 262144))
    fi
    if [[ $key == MemAvailable: ]] && ((kb < floor)); then
      echo "ml5: only $((kb / 1024)) MiB of memory left on this node, killing vLLM" >&2
      kill -KILL $$ # this shell, which has become vLLM
    fi
  done
}
guard &
[[ ${1:-} != pack ]] || exec python3 -m ml5_spark.experts "${@:2}"
exec vllm serve "$@"
