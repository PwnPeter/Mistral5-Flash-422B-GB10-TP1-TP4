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
sed -n '/^RUN nvcc=/,/^    bash csrc\/build_tp2\.sh ml5_spark;/p' Dockerfile |
    sed -e '1s/^RUN //' -e 's|/tmp/|./|g' -e '$s/ \\$//' >"$work/build.sh"
cd "$work"
bash -euo pipefail build.sh
readelf -d ml5_spark/libml5_pager_tp2.so > pair.dynamic
grep -Fq 'Shared library: [libml5_pager.so]' pair.dynamic
grep -Fq '[$ORIGIN]' pair.dynamic
for lib in sm121 strands pager ring_kernels; do
    binary="ml5_spark/libml5_${lib}.so"
    cuobjdump -lelf "$binary" >"$lib.cubins"
    grep -q 'sm_121a\.cubin' "$lib.cubins"
    if grep '^ELF file' "$lib.cubins" | grep -v 'sm_121a\.cubin'; then exit 1; fi
    cuobjdump -lptx "$binary" >"$lib.ptx-list" 2>&1
    if grep -E '^PTX file[[:space:]]+[0-9]+' "$lib.ptx-list"; then exit 1; fi
    awk -v name="$lib" '/bytes spill stores/{total++; if (!/ 0 bytes spill stores, 0 bytes spill loads/) exit 1}
        END {if (!total) exit 1; print name, total, "spill-free reports, sm_121a cubins only"}' "$lib.ptxas"
done

# The pair of single-warp split geometries must bypass the shared
# reduction for both row counts, and the K=2816 and 5632 splits of up to eight
# rows must stay <= 64 regs (full SM121a occupancy, avoiding the 70-reg cliff
# seen when Across prefetched, and the 66 regs of Wave 17's epilogue).
awk '/Function properties .*4gemvILi[12]ELb1ELi(2432|7552)ELi2ELi1ELb0E/{one=1}
     one && /Used .* registers/{
       if (!/used 0 barriers/ || /bytes smem/) exit 1
       one=0; found++
     }
     /Function properties .*4gemvILi1ELb1ELi(2816|5632)ELi2ELi[24]ELb0E/{k=$0; sub(/^.*ELb1ELi/, "", k)}
     k && /Used [0-9]+ registers/{
       regs = $0; sub(/^.*Used /, "", regs); sub(/ registers.*$/, "", regs)
       if (regs + 0 > 64) { print "K=" k+0, "split exceeded 64 regs:", regs+0; bad=1 }
       else splits_ok++
       k=""
     }
     END{print "SM121a direct split writers without barriers or shared memory:",found,"(splits <=64 regs ok:",splits_ok+0,"of 2)"
         if (bad || one || found!=4 || splits_ok!=2) exit 1}' strands.ptxas

# PTX order alone cannot exclude a load hoisted by ptxas. On SM121a
# ACQBULK is the programmatic wait and the coherent uint4 reads become
# LDG.E.128.STRONG.SM. The global loads of immutable weights can precede it.
# Wave 16: pre-PDL UBLKPF.L2 runs on the 16 Deep + 8 multi-warp long-run CTA
# variants (24 total), excluding short 2-tile runs, W=1, and split-K (Across).
cuobjdump -sass ml5_spark/libml5_strands.so > strands.sass
awk '/Function :/ {
       reader = /4gemv|11finish_quad/
       wide = /6finishE|13finish_scalarE/
       wide_quad = /6finishE/
       small = /11finish_quad/
       if (reader) { variant++; waited=0 }
       if (wide) nonpdl++
     }
     wide && /ACQBULK/ {bad++}
     wide_quad && /LDG\.E\.128/ {wide_loads++}
     small && /LDG\.E\.128/ {small_loads++}
     reader && /ACQBULK/ {waited=1; waits[variant]=1}
     reader && /LDG\.E\.128\.STRONG\.SM/ {reads[variant]=1; if (!waited) bad++}
     reader && !waited && /UBLKPF\.L2/ {prefetch[variant]=1}
     END{print "SM121a SASS:",variant,"readers,",length(prefetch),"prefetch before wait,",bad+0,"ordering errors"
         print "SM121a split load sites: narrow",small_loads,"wide",wide_loads
         exit !(variant==53 && length(waits)==variant && length(reads)==variant &&
                length(prefetch)==24 && nonpdl==2 && !bad &&
                small_loads==4 && wide_loads==4)}' strands.sass

# Apply the same dependency rule to the four local and six RoCE (TP2/TP3/TP4) mixer variants.
cuobjdump -sass ml5_spark/libml5_sm121.so > sm121.sass
awk '/Function :/ {
       reader = /wide_write_read_rms_norm/
       if (reader) { variant++; waited=0 }
     }
     reader && /ACQBULK/ {waited=1; waits[variant]=1}
     reader && /LDG\.E\.128\.STRONG\.SM/ {reads[variant]=1; if (!waited) bad++}
     END{print "SM121a mixer readers",variant,"ordering errors",bad+0
         exit !(variant==10 && length(waits)==variant && length(reads)==variant && !bad)}' sm121.sass
