#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Inside the offline Linux test container. Pass trusted source roots.
# All input is synthetic. Each binary reads only its own tmpfs file.
set -euo pipefail
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if (( !$# )); then set -- "$PWD"; fi
for root in "$@"; do
    src="$root/csrc"
    for tp in 1 2; do
        includes=(-I "$src")
        if [[ $tp == 2 && -f $src/tp2_reader.patch ]]; then
            patch --batch --fuzz=0 -o "$work/ml5_pager.c" "$src/ml5_pager.c" < "$src/tp2_reader.patch"
            includes=(-I "$work" -I "$src")
        fi
        "${CC:-gcc}" "${includes[@]}" -DTRACE_TP="$tp" -std=c11 -O3 -pthread \
            "$(dirname "$0")/trace_tp2_dispatch.c" -lm -o "$work/dispatch"
        for io in uring pread; do
            for extra in "" buffered; do
                echo "$root TP$tp $io $extra"
                "$work/dispatch" "$io" ${extra:+"$extra"}
            done
        done
    done
done
