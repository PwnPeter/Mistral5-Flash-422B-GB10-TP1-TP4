#!/usr/bin/env bash
# Every offline test, in a few minutes: `bash tests/run.sh`. No GPU, Docker or network needed.
# It takes clang++ and bash 4 or later, and uv to set up .venv.nosync the first time.
# (.nosync: iCloud would move the files of a synced folder off a full disk, in the middle of a run.)
set -euo pipefail
cd "$(dirname "$0")/.."

export TMPDIR="$PWD/.work.nosync/tmp"
export XDG_CACHE_HOME="$PWD/.work.nosync/cache"
mkdir -p "$TMPDIR"
if ! cmp -s tests/requirements.txt .venv.nosync/requirements.txt; then
  uv venv --quiet --allow-existing --python 3.12 .venv.nosync
  uv pip install --quiet --python .venv.nosync -r tests/requirements.txt
  cp tests/requirements.txt .venv.nosync/
fi
logs=$(mktemp -d)
trap 'rm -r "$logs"' EXIT

export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
jobs_limit=${ML5_TEST_JOBS:-4}
[[ $jobs_limit =~ ^[1-9][0-9]*$ ]] || exit 2
export PYTHONPYCACHEPREFIX=$PWD/.venv.nosync/pycache
# Start the long simulations and whole-checkpoint tests first on busy Macs.
long=() rest=()
for file in tests/test_*.py; do
  case "$file" in
    */test_ring4.py|*/test_chain3.py|*/test_split.py|*/test_residual_rows.py|*/test_strands.py|*/test_layouts.py|*/test_image.py)
      long+=("$file") ;;
    *) rest+=("$file") ;;
  esac
done
files=("${long[@]}" "${rest[@]}")
pids=()
for file in "${files[@]}"; do
  while (($(jobs -rp | wc -l) >= $jobs_limit)); do sleep 0.2; done
  .venv.nosync/bin/python "$file" >"$logs/$(basename "$file")" 2>&1 &
  pids+=($!)
done

total=0 failed=0
for i in "${!files[@]}"; do
  log=$logs/$(basename "${files[$i]}") verdict=passed
  wait "${pids[$i]}" || verdict=FAILED
  # A failed sub-suite can print its own "Ran" line in the traceback.
  count=$(sed -nE 's/^Ran ([0-9]+) tests? in .*/\1/p' "$log" | tail -n 1)
  # A file that crashes, runs nothing or skips something has not passed.
  if [ "$verdict" = FAILED ] || [ "${count:-0}" -eq 0 ] || grep -q "skipped=" "$log"; then
    failed=$((failed + 1)) verdict=FAILED
    cat "$log"
  fi
  printf '%-28s %3d tests  %s\n' "${files[$i]}" "${count:-0}" "$verdict"
  total=$((total + ${count:-0}))
done
echo "$total tests in ${#files[@]} files, $failed files failed"
[ "$failed" -eq 0 ]
echo "PASS  $total tests, 0 failures, 0 skipped"
