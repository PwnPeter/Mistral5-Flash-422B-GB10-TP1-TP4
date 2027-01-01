# Mistral 5 Flash on one to four DGX Sparks without a switch. build_gb10.sh builds this on spark-node-a,
# with --network=none: the base image is all that does not come with this repository.
#
# `full` is the pinned vLLM image with its patches, less what a Spark never loads. A removed file
# still takes up disk in the layer that brought it, so p1 to p8 lay out what is left again from
# nothing: 13 GiB instead of 24. One directory per layer, the largest first and ours last, because
# a node pulls them one at a time and spark-node-c has little room (launch.py's `push`).
ARG BASE=vllm/vllm-openai@sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46
ARG SITE=/usr/local/lib/python3.14/dist-packages
# Kernels for other GPUs, CUDA 12 builds, and the driver of another board.
ARG PRUNE="\
 $SITE/flashinfer_cubin/cubins/**/*[Ss]m10[037][af]* \
 $SITE/flashinfer_jit_cache/providers/sm[89]* \
 $SITE/flashinfer_jit_cache/providers/sm1[01]* \
 $SITE/flashinfer_jit_cache/providers/sm120f \
 $SITE/flashinfer_jit_cache_sm[89]* \
 $SITE/flashinfer_jit_cache_sm1[01]* \
 $SITE/flashinfer_jit_cache_sm120f* \
 $SITE/nvidia_cutlass_dsl/cu12 \
 $SITE/nvidia_cutlass_dsl/dsl_packages/cutlass/_mlir/_mlir_libs/_cutlass_ir.cu12.* \
 /usr/local/cuda-13.2/compat_orin"

FROM $BASE AS nccl
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
WORKDIR /src
COPY third_party/ring-s8/nccl /patches
COPY third_party/nccl-12df1a11.tar.gz /nccl-12df1a11.tar.gz
# The second checksum is that of the source tree qualified on four Sparks (git tree bae6b6ad4d6c).
RUN echo "34a6c0c3b1e5d870d0fe8611f76ca1ece072c591f7cf128d96936525a02b6d9e  /nccl-12df1a11.tar.gz" | sha256sum -c /dev/stdin; \
    tar xzf /nccl-12df1a11.tar.gz --strip-components=1; \
    for p in /patches/*.patch; do patch -p1 --fuzz=0 --no-backup-if-mismatch <"$p"; done; \
    export LC_ALL=C; find . -type f -not -path './bindings/*' -print0 | sort -z | xargs -0 sha256sum | sha256sum | grep 7d17d1e2df5607ebfed5ba4897e6e7aa118a87791715a06079503eaea92e71f9; \
    make -j4 src.build CUDA_HOME=/usr/local/cuda NVCC_GENCODE="-gencode=arch=compute_121a,code=sm_121a"; \
    cp -L build/lib/libnccl.so.2 /libnccl.so.2

FROM $BASE AS full
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ARG SITE PRUNE
WORKDIR /ml5
COPY third_party third_party
# sparknet needs TileLang 0.1.15 or later; vLLM's own use of it is in other models.
RUN wheel=$PWD/third_party/tilelang-0.1.16-cp39-abi3-manylinux_2_34_aarch64.whl; \
    echo "7be7d9f5679a2a8e037d5fa41e66c6921ce242cc6e2f42bb2a01206fdd41f3e6  $wheel" | sha256sum -c /dev/stdin; \
    python3 -m pip install --no-index --no-deps --no-cache-dir "$wheel"
COPY --from=nccl /libnccl.so.2 .
RUN python3 -c 'import importlib.metadata as m; assert m.version("nvidia-nccl-cu13") == "2.32.3"'; \
    install -m 755 libnccl.so.2 "$SITE/nvidia/nccl/lib/libnccl.so.2"
COPY patches patches
RUN b12x=$PWD/third_party/ring-s8/b12x-84fa0d61.tar.gz; \
    echo "691a480b267f0304274735db77e51412ef488f97c2e4c020f917de73c2b2ce33  $b12x" | sha256sum -c /dev/stdin; \
    mkdir -p /opt/ml5/licences; \
    cd "$SITE"; rm -r flashinfer/experimental/b12x b12x; tar xzf "$b12x"; mv b12x-licences /opt/ml5/licences/b12x; \
    grep -v '^#' /ml5/patches/series | while read -r p; do patch -p1 --fuzz=0 --no-backup-if-mismatch <"/ml5/$p"; done; \
    python3 -m compileall -q -j 4 vllm b12x flashinfer/experimental/b12x; \
    cd /ml5; { cat "$b12x"; grep -v '^#' patches/series | xargs cat; } | sha256sum >/opt/ml5/patches.sha256
COPY csrc csrc
COPY ml5_spark ml5_spark
COPY astra_stream astra_stream
COPY pyproject.toml LICENSE NOTICE entrypoint.sh ./
RUN nvcc="nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -cudart shared"; \
    python3 csrc/sparknet_header.py >csrc/sparknet_device.cuh; \
    echo '__global__ void probe(unsigned short q, unsigned *out) { unsigned x; asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(x) : "h"(q)); *out=x; }' >/tmp/convert.cu; \
    if nvcc --version | grep -q 'release 13\.0,'; then direct_bf16=""; else \
        nvcc -gencode=arch=compute_121a,code=sm_121a -cubin /tmp/convert.cu -o /tmp/convert.cubin; direct_bf16="-DML5_DIRECT_BF16"; \
    fi; \
    $nvcc -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v,-warn-spills -o ml5_spark/libml5_sm121.so csrc/ml5_sm121.cu 2>&1 | tee /tmp/sm121.ptxas; \
    awk '/bytes spill stores/ { seen++; if (!/ 0 bytes spill stores, 0 bytes spill loads/) bad++ } END { exit (!seen || bad) }' /tmp/sm121.ptxas; \
    $nvcc $direct_bf16 -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v,-warn-spills -o ml5_spark/libml5_strands.so csrc/ml5_strands.cu 2>&1 | tee /tmp/strands.ptxas; \
    awk '/bytes spill stores/ { seen++; if (!/ 0 bytes spill stores, 0 bytes spill loads/) bad++ } END { exit (!seen || bad) }' /tmp/strands.ptxas; \
    gcc -std=c11 -O3 -Wall -Wextra -Werror -pthread -fPIC -c -o csrc/ml5_pager.o csrc/ml5_pager.c; \
    $nvcc -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v,-warn-spills -o ml5_spark/libml5_pager.so csrc/ml5_pager.cu csrc/ml5_pager.o -lpthread -lm 2>&1 | tee /tmp/pager.ptxas; \
    awk '/bytes spill stores/ { seen++; if (!/ 0 bytes spill stores, 0 bytes spill loads/) bad++ } END { exit (!seen || bad) }' /tmp/pager.ptxas; \
    $nvcc -gencode=arch=compute_121a,code=sm_121a -Xptxas=-v,-warn-spills -o ml5_spark/libml5_ring_kernels.so csrc/ml5_ring_kernels.cu 2>&1 | tee /tmp/ring_kernels.ptxas; \
    awk '/bytes spill stores/ { seen++; if (!/ 0 bytes spill stores, 0 bytes spill loads/) bad++ } END { exit (!seen || bad) }' /tmp/ring_kernels.ptxas; \
    bash csrc/build_tp2.sh ml5_spark; \
    python3 -m pip install --no-index --no-deps --no-build-isolation --target /opt/ml5/site . ./third_party/sparknet; \
    install -m 755 entrypoint.sh /opt/ml5/; \
    cp LICENSE NOTICE /opt/ml5/licences/; \
    for d in ring-s8 sparknet; do install -D -t "/opt/ml5/licences/$d" "third_party/$d/LICENSE" "third_party/$d/NOTICE"; done
COPY --from=nccl /src/LICENSE.txt /opt/ml5/licences/NCCL.txt
ENV PYTHONPATH=/opt/ml5/site SPARKNET_ROCE_CACHE_DIR=/opt/ml5/roce
# sparknet compiles its proxy when it is first loaded. The names of the prebuilt kernels exceed one command line, hence xargs.
RUN python3 -c 'from sparknet.oneshot._proxy import load; print("proxy ABI", load().roce_abi_version())'; \
    shopt -s globstar; printf '%s\0' $PRUNE | xargs -0 rm -r

FROM full AS rest
ARG SITE
RUN rm -r "$SITE/nvidia" /usr/local/cuda-13.2 "$SITE/torch" "$SITE/flashinfer" "$SITE/triton" "$SITE/vllm" /opt/ml5 /ml5

FROM scratch AS p1
COPY --from=rest / /
FROM p1 AS p2
ARG SITE
COPY --from=full $SITE/nvidia $SITE/nvidia
FROM p2 AS p3
COPY --from=full /usr/local/cuda-13.2 /usr/local/cuda-13.2
FROM p3 AS p4
ARG SITE
COPY --from=full $SITE/torch $SITE/torch
FROM p4 AS p5
ARG SITE
COPY --from=full $SITE/triton $SITE/triton
FROM p5 AS p6
ARG SITE
COPY --from=full $SITE/flashinfer $SITE/flashinfer
FROM p6 AS p7
ARG SITE
COPY --from=full $SITE/vllm $SITE/vllm
FROM p7 AS p8
COPY --from=full /opt/ml5 /opt/ml5
# What the base image sets for run time. NVIDIA_REQUIRE_CUDA is left out: the driver here is known.
ENV PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    CUDA_HOME=/usr/local/cuda CUDA_VERSION=13.2.1 NVARCH=sbsa \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    VLLM_ENABLE_CUDA_COMPATIBILITY=0 VLLM_CUDA_COMPATIBILITY_PATH=/usr/local/cuda/compat \
    PYTHONPATH=/opt/ml5/site SPARKNET_ROCE_CACHE_DIR=/opt/ml5/roce
ENTRYPOINT ["/opt/ml5/entrypoint.sh"]
