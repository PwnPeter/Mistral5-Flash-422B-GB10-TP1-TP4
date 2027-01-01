// SPDX-License-Identifier: Apache-2.0
// Native b12x W4A8 MXFP4 W2 tile addressing for records produced by ml5_spark.experts.pack.
// Each 256 x 128 tile stores 16,384 code bytes (2 nibbles/byte) and 1,024 UE8M0 scale bytes.
#pragma once

#include <stddef.h>

namespace ml5 {
namespace native_w2 {

// Byte offsets in the packed w2_fp4 and w2_blockscale planes.
// `r` is the output row (0 <= r < h, h % 256 == 0),
// `c` is the logical input nibble column (0 <= c < k, k % 256 == 0),
// `k` is the rank's padded input width.
struct Offsets {
  size_t code;
  size_t scale;
};

#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr Offsets offsets(size_t r, size_t c, size_t k) {
  const size_t tile = (r / 256) * (k / 128) + (c / 128);
  const size_t word = ((c / 32) % 4) * 1024 + ((r / 32) % 8) * 128
                      + (r % 8) * 16 + ((c / 8) % 4) * 4 + ((r / 8) % 4);
  return {tile * 16384 + word * 4 + ((c / 2) % 4),
          tile * 1024 + (r % 256) * 4 + ((c / 32) % 4)};
}

}  // namespace native_w2
}  // namespace ml5
