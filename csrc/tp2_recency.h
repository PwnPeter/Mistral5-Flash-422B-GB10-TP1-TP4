// SPDX-License-Identifier: Apache-2.0
// Included only in the two-rank host reader. Each history has four
// generations. A generation expires even when the new post is all hits.
#pragma once

// Protect four small cohorts of demand fills on the thread reader. With
// S slots the union includes all incoming IDs and has at most
// 2 * floor(S/3) + 4 * floor(S/16) entries. Every miss has a victim.
static void keep_fills(struct layer* l, unsigned slots, const uint32_t* wanted, unsigned uses,
                       const int32_t* missing, unsigned n, uint32_t* keep) {
  const int small = uses * 3 <= slots;
  if (!small) memset(l->recent, 0, sizeof l->recent);
  uint32_t* incoming = l->recent[l->head++ % 4];
  for (int w = 0; w < ML5_EXPERTS / 32; ++w) {
    keep[w] = wanted[w] | (small ? l->previous[w] : 0)
              | l->recent[0][w] | l->recent[1][w] | l->recent[2][w] | l->recent[3][w];
    l->previous[w] = small ? wanted[w] : 0;
    incoming[w] = 0;
  }
  if (small && n * 16 <= slots)
    for (unsigned i = 0; i < n; ++i) incoming[missing[i] / 32] |= 1u << (missing[i] % 32);
}

// Ring readers can keep wider route sets if the *union* fits. Admit
// newest first, always leaving a third of the slots outside protection.
// A larger current request still wins outright, even at full capacity.
static void keep_routes(struct layer* l, unsigned slots, const uint32_t* wanted, unsigned uses, uint32_t* keep) {
  const unsigned limit = 2 * slots / 3;
  memcpy(keep, wanted, sizeof l->previous);
  if (uses > limit) {
    memset(l->recent, 0, sizeof l->recent);
    return;
  }
  for (unsigned age = 1; age <= 4; ++age) {
    const uint32_t* past = l->recent[(l->head - age) % 4];
    unsigned count = 0;
    for (int w = 0; w < ML5_EXPERTS / 32; ++w) count += __builtin_popcount(keep[w] | past[w]);
    if (count > limit) break;
    for (int w = 0; w < ML5_EXPERTS / 32; ++w) keep[w] |= past[w];
  }
  memcpy(l->recent[l->head++ % 4], wanted, sizeof l->previous);
}
