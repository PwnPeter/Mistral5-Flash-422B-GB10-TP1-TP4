#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Cross-check publication instructions without a GPU or an ARM sysroot.
# Requires a toolchain container with clang (AArch64 backend) and CUDA 13.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# Keep the real job and piece definitions and the complete function body.
# Only the two counters of the enclosing pager are needed by arrived().
{
  printf '%s\n' '#include <stdatomic.h>' '#include <stdint.h>'
  sed -n '/^struct job {/,/^};/p; /^struct piece {/,/^};/p' csrc/ml5_pager.c
  echo 'struct ml5_pager { atomic_uint_fast64_t bytes_read; atomic_uint flying; };'
  sed -n '/^static void publish(/,/^}/p; /^static int arrived(/,/^}/p' csrc/ml5_pager.c | sed 's/^static int/int/'
} > "$work/completion.c"
clang -target aarch64-none-elf -std=c11 -O2 -ffreestanding -Wall -Werror -S "$work/completion.c" -o "$work/arm.s"
# On baseline AArch64 the acq_rel decrement uses an exclusive pair.
awk '/ldaxr/{acquire=NR} /stlxr/{release=NR} /dmb[[:space:]]+sy/{barrier=NR} /stlr[[:space:]]/{ready=NR}
     END{exit !(acquire && acquire < release && release < barrier && barrier < ready)}' "$work/arm.s"
grep -E 'ldaxr|stlxr|dmb[[:space:]]+sy|stlr[[:space:]]' "$work/arm.s"

# This PTX is a disposable inspection artifact. The serving libraries embed
# only sm_121a cubins. Check both the poll and the copy in the fill kernel.
nvcc -O3 -std=c++17 -arch=compute_121a -ptx csrc/ml5_pager.cu -o "$work/pager.ptx"
awk '/\.entry .*fill/{inside=1} inside && /ld\.acquire\.sys\.global\.u32/{polls++}
     inside && /ld\.relaxed\.sys\.global\.v4\.u32/{loads++}
     inside && /membar\.sys|fence\.sc\.sys/{fences++}
     inside && /^}/{inside=0}
     END{print "SM121a fill",polls,"acquire polls,",loads,"vector loads,",fences,"system fences"
         exit !(polls >= 2 && loads && fences)}' "$work/pager.ptx"

# Dependent activations and split partials can be produced by the previous
# grid. Check the actual PTX of every specialization, including the fallback.
extra=()
if ! nvcc --version | grep -q 'release 13\.0,'; then extra+=(-DML5_DIRECT_BF16); fi
nvcc -O3 -std=c++17 -arch=compute_121a -ptx "${extra[@]}" csrc/ml5_strands.cu -o "$work/strands.ptx"
awk '/\.entry .*(4gemv|11finish_quad)/{inside=1; waits=loads=0}
     inside && /griddepcontrol\.wait/{waits++}
     inside && /ld\.global\.ca\.v4\.u32/{loads++; if (!waits) early++}
     inside && /^}/{inside=0; variants++; if (!waits || !loads) missing++}
     END{print "SM121a Strands",variants,"PDL readers,",early+0,"early loads,",missing+0,"missing handoffs"
         exit !(variants && !early && !missing && !inside)}' "$work/strands.ptx"

# Above four rows the stream orders the split writer and finish. Keep
# four-wide FP32 loads here without a second programmatic launch wait.
awk '/\.entry .*6finishE/{inside=1; variants++}
     inside && /ld\.global(\.nc)?\.v4\.[fbu]32/{vectors++}
     inside && /griddepcontrol\.wait/{waits++}
     inside && /^}/{inside=0}
     END{print "SM121a wide finish",vectors+0,"vector loads,",waits+0,"PDL waits"
         exit !(variants==1 && vectors && !waits && !inside)}' "$work/strands.ptx"
awk '/\.entry .*(6finishE|11finish_quad)/{inside=1; stores=0; variants++}
     inside && /st\.global/{stores++; if (!/st\.global\.(v2\.[bu]32|[bu]64)/) bad++}
     inside && /^}/{inside=0; if (stores != 1) bad++}
     END{print "SM121a split epilogues",variants,"invalid store sequences",bad+0
         exit !(variants==2 && !bad && !inside)}' "$work/strands.ptx"
