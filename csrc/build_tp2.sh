#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Keep the standalone reader and its ABI intact. The pair supplies its own
# host functions and resolves the device entry points from the same cubin.
set -euo pipefail
out=$1
shift
src=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
patch --batch --fuzz=0 -o "$work/pair.c" "$src/ml5_pager.c" < "$src/tp2_reader.patch"
"${CC:-gcc}" -std=c11 -O3 -Wall -Wextra -Werror -pthread -fPIC -shared "$@" -I "$src" "$work/pair.c" \
    -lm -L "$out" -Wl,-Bsymbolic-functions,--no-as-needed,-rpath,'$ORIGIN' -lml5_pager -o "$out/libml5_pager_tp2.so"
