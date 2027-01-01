// SPDX-License-Identifier: Apache-2.0
// Drive the production CQ consumer through outcomes a real disk rarely returns.
#include "../csrc/ml5_pager.c"
#include <assert.h>
#include <limits.h>

static int complete(struct ml5_pager* p, struct ring* ring, uint64_t ticket, int result) {
  unsigned at = (*ring->cq_tail)++ & *ring->cq_mask;
  ring->cqes[at].user_data = ticket;
  ring->cqes[at].res = result;
  return ring_reap(p, ring);
}

int main(int argc, char** argv) {
  struct ml5_pager* p = calloc(1, sizeof *p);
  assert(p);
  p->buffered = p->file = -1;
  for (int host = 0; host <= 1; host++) {
    unsigned sh = UINT_MAX, st = sh, ch = sh, ct = ch, mask = 1, array[2];
    struct io_uring_sqe sq[2] = {0};
    struct io_uring_cqe cq[2] = {0};
    uint32_t available[2];
    char dst[32] = {0};
    _Atomic uint32_t ready = 8;
    struct job job = {.left = 2, .number = 9, .ready = &ready, .notify = host};
    struct op ops[2] = {{{dst, 1024, 16, &job}, 0}, {{dst + 16, 1040, 16, &job}, 0}};
    struct ring r = {.entries = 2, .busy = 2, .ops = ops, .sqes = sq, .cqes = cq, .free_ops = available,
                     .sq_head = &sh, .sq_tail = &st, .sq_mask = &mask, .sq_array = array,
                     .cq_head = &ch, .cq_tail = &ct, .cq_mask = &mask};
    atomic_store(&p->flying, 2);
    atomic_store(&p->bytes_read, 0);
    atomic_store(&p->use_buffered, 0);
    p->decode_limit_bytes = 32;
    p->prefill_limit_bytes = 0;
    p->queue[0] = ops[0].piece;
    atomic_store(&p->decode_inflight_bytes, host ? 0 : 11);
    atomic_store(&p->prefill_inflight_bytes, 0);
    assert(!piece_capped(p, 5, 0));
    assert(piece_capped(p, 6, 0) == !host);
    assert(piece_capped(p, 32, 0) == !host);
    if (host) {
      p->prefill_limit_bytes = 32;
      atomic_store(&p->prefill_inflight_bytes, 11);
      assert(!piece_capped(p, 0, 5));
      assert(piece_capped(p, 0, 6));
      assert(piece_capped(p, 0, 32));
      p->prefill_limit_bytes = 0;
      atomic_store(&p->prefill_inflight_bytes, 0);
    }
    atomic_store(&p->decode_inflight_bytes, host ? 0 : 32);
    ring_prepare(p, &r, 0);
    ring_prepare(p, &r, 1);
    assert(ring_unsent(&r) == 2);
    ++sh;
    assert(ring_unsent(&r) == 1);
    ++sh;
    assert(!ring_unsent(&r));
    assert(!complete(p, &r, 1, 16));
    assert(ready == 8 && job.left == 1 && r.busy == 1);
    assert(!complete(p, &r, 0, 7));
    assert(ch == 1 && ring_unsent(&r) == 1);
    for (int code = 0; code < 3; ++code) {
      struct io_uring_sqe *s = &sq[sh++ & mask];
      assert(s->len == 9 && s->off == 1031 && s->addr == (uintptr_t)(dst + 7));
      assert(!complete(p, &r, s->user_data, code == 0 ? -EINTR : code == 1 ? -EAGAIN : -EINVAL));
      assert(job.left == 1 && ready == 8 && p->flying == 1 && p->bytes_read == 16);
      assert(p->decode_inflight_bytes == (host ? 0u : 16u));
    }
    assert(p->use_buffered);
    uint64_t ticket = sq[sh++ & mask].user_data;
    assert(ticket == (1ULL << 32));
    if (argc > 1) {
      if (!strcmp(argv[1], "duplicate")) complete(p, &r, 1, 16);
      if (!strcmp(argv[1], "oversize")) complete(p, &r, ticket, 10);
      if (!strcmp(argv[1], "eof")) complete(p, &r, ticket, 0);
      if (!strcmp(argv[1], "bad")) complete(p, &r, 2, 1);
      return 2;
    }
    assert(complete(p, &r, ticket, 9) == host);
    assert(atomic_load_explicit(&ready, memory_order_acquire) == 9);
    assert(!job.left && !p->flying && !r.busy && p->bytes_read == 32 && r.free_count == 2);
    assert(p->decode_inflight_bytes == 0);
  }
  free(p);
  return 0;
}
