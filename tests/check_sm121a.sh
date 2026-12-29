#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Inside the offline CUDA toolchain container. No GPU or engine required.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
nvcc --version
bash tests/check_handoff.sh
gcc -O3 -std=c11 -shared -pthread -fPIC -Wall -Wextra -Werror csrc/ml5_pager.c -lm -o "$work/host.so"

# Run the shipping recipe itself in a disposable tree. The repository can
# be read-only. Keep intermediates and the generated Sparknet header local.
mkdir "$work/ml5_spark"
cp -R csrc "$work/"
ln -s "$PWD/third_party" "$work/third_party"
sed -n '/^RUN nvcc=/,/^    awk .*\/tmp\/pager\.ptxas;/p' Dockerfile |
    sed -e '1s/^RUN //' -e 's|/tmp/|./|g' -e '$s/ \\$//' >"$work/build.sh"
cd "$work"
bash -euo pipefail build.sh
for lib in sm121 strands pager; do
    binary="ml5_spark/libml5_${lib}.so"
    cuobjdump -lelf "$binary" >"$lib.cubins"
    grep -q 'sm_121a\.cubin' "$lib.cubins"
    if grep '^ELF file' "$lib.cubins" | grep -v 'sm_121a\.cubin'; then exit 1; fi
    cuobjdump -lptx "$binary" >"$lib.ptx-list" 2>&1
    if grep -E '^PTX file[[:space:]]+[0-9]+' "$lib.ptx-list"; then exit 1; fi
    awk -v name="$lib" '/bytes spill stores/{total++}
        END {if (!total) exit 1; print name, total, "spill-free reports, sm_121a cubins only"}' "$lib.ptxas"
done
