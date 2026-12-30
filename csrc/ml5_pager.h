// SPDX-License-Identifier: Apache-2.0
// What the GPU kernels (ml5_pager.cu) and the host thread (ml5_pager.c) of the expert pager share.
#pragma once
#include <stdint.h>

#define ML5_EXPERTS 512  // of a layer
#define ML5_FILLS 120    // the most a decode step can lack: 12 tokens with 10 experts each
#define ML5_NO_GUESS 0xffffffffu

struct ml5_fill {
  uint32_t expert, evicted;  // evicted: the expert that was in the slot, or ML5_EXPERTS
  uint32_t slot, buffer;
};

// In pinned memory. The GPU has one request at a time: the MoE layers of a step run one after the
// other. Every word that says "ready" holds the number of the request it is ready for.
struct ml5_mailbox {
  uint32_t wanted[ML5_EXPERTS / 32];  // GPU: a bit for each expert the step needs
  uint32_t guessed[ML5_EXPERTS / 32];  // and for those that it will probably need in guess_layer, the next MoE
  uint32_t layer, guess_layer;         // guess_layer: ML5_NO_GUESS without one
  uint32_t asked;  // GPU, after the words above and the previous answered
  uint32_t unused_a[29];
  uint32_t count;     // host: how many of them are not resident
  uint32_t answered;  // host, after scores, count and fill, including all-hit posts
  uint32_t unused_b[30];
  struct ml5_fill fill[ML5_FILLS];
  uint32_t arrived[ML5_FILLS];  // host: fill[i] is in its buffer
  uint32_t taken[ML5_FILLS];    // GPU: fill[i] is in its slot, so the buffer is free again
};
