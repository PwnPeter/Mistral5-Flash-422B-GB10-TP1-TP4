// SPDX-License-Identifier: Apache-2.0
// Linux-only diagnostic. Compile with -I pointing at either revision's csrc.
// Use -DTRACE_TP=1 for full records. Observe actual submission widths
// and completed preads without modifying the reader under test.
// Add "buffered" after the backend to exercise the direct-I/O refusal
// hook and count actual cache advice. tmpfs never measures NVMe speed.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <unistd.h>

static atomic_uint largest;
static atomic_uint advice, partial;
static atomic_ullong advised;
static int refuse_direct;
static off_t record_size;

static int trace_advice(int fd, off_t start, off_t bytes, int kind) {
  if (record_size && kind == POSIX_FADV_DONTNEED) {
    atomic_fetch_add(&advice, 1);
    atomic_fetch_add(&advised, bytes);
    if (start % record_size || bytes % record_size) atomic_fetch_add(&partial, 1);
  }
  return posix_fadvise(fd, start, bytes, kind);
}

static long traced_enter(int fd, unsigned submit, unsigned wait, unsigned flags, void* sig, size_t size) {
  unsigned peak = atomic_load(&largest);
  while (peak < submit && !atomic_compare_exchange_weak(&largest, &peak, submit)) {}
  return syscall(__NR_io_uring_enter, fd, submit, wait, flags, sig, size);
}

#define trace___NR_io_uring_setup(...) syscall(__NR_io_uring_setup, __VA_ARGS__)
#define trace___NR_io_uring_enter traced_enter
#define syscall(number, ...) trace_##number(__VA_ARGS__)
#define ML5_REFUSE_DIRECT(fd) refuse_direct
#define posix_fadvise trace_advice
#include "ml5_pager.c"
#undef posix_fadvise
#undef syscall
#include <assert.h>

#ifndef ML5_URING
#error "This diagnostic requires Linux io_uring headers"
#endif
#ifdef NDEBUG
#error "This diagnostic requires assertions"
#endif

#ifndef TRACE_TP
#define TRACE_TP 2
#endif
_Static_assert(TRACE_TP == 1 || TRACE_TP == 2, "only paged TP1 and TP2");
enum { BASE = 128, SLOTS = TRACE_TP == 1 ? 120 : 330, COLD = 10, USES = TRACE_TP == 1 ? 20 : 40, REPEATS = 10,
       STRIDE = 2 * (7168 / TRACE_TP) * 1536 * 17 / 32 };

static void await_idle(struct ml5_pager* p) {
  for (;;) {
    pthread_mutex_lock(&p->lock);
    int idle = p->sleeping == (unsigned)(p->rings ? p->rings : p->threads) && p->head == p->tail;
    pthread_mutex_unlock(&p->lock);
    if (idle) return;
    pause_ns(50000);
  }
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "uring";
  const int rings = !strcmp(mode, "uring");
  assert(argc <= 3 && (rings || !strcmp(mode, "pread")));
  refuse_direct = argc == 3;
  assert(!refuse_direct || !strcmp(argv[2], "buffered"));
  const unsigned misses[] = {1, 2, 3, 4, 7, 10};
  const unsigned groups = sizeof misses / sizeof *misses;
  alarm(60);
  assert(!setenv("ML5_PAGER_IO", mode, 1));
  assert(!setenv("ML5_PAGER_RINGS", "2", 1));
  assert(!setenv("ML5_PAGER_QD", "64", 1));
  assert(!setenv("ML5_PAGER_STEP_TOKENS", TRACE_TP == 1 ? "8" : "12", 1));
  assert(!unsetenv("ML5_PAGER_DECODE_MIB"));

  char path[] = "/dev/shm/ml5-dispatch-XXXXXX";
  int fd = mkstemp(path);
  assert(fd >= 0);
  // One complete pack record for each cold ID. The other IDs are resident.
  const size_t bytes = (size_t)COLD * STRIDE;
  assert(!ftruncate(fd, bytes));
  unsigned char* records = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  assert(records != MAP_FAILED);
  for (size_t i = 0; i < bytes; ++i) records[i] = (unsigned char)(i ^ (i >> 12) ^ (i >> 20));
  char* staging = aligned_alloc(4096, bytes + STRIDE);
  assert(staging);
  struct ml5_mailbox m = {0};
  struct ml5_pager* p = ml5_open(path, groups * REPEATS + 3, SLOTS, &m, staging, STRIDE, COLD, COLD + 1, 16);
  assert(!unlink(path));
  close(fd);
  if (!p) {
    perror("ml5_open");
    return 1;
  }
  assert(ml5_io(p, NULL) == (rings ? 128 : 0));
  record_size = STRIDE;  // exclude the ring startup probe
  double score[ML5_EXPERTS] = {0};
  for (int i = 0; i < SLOTS; ++i) score[BASE + i] = SLOTS - i;
  int32_t resident[SLOTS];
  unsigned seq = 0;
  printf("TP%d record=%d bytes, %d distinct experts per burst, %s\n", TRACE_TP, STRIDE, USES,
         rings ? "two rings of depth 64" : "16 pread threads");
  for (unsigned g = 0; g < groups; ++g) {
    const unsigned n = misses[g];
    atomic_store(&largest, 0);
    unsigned shared = 0, submissions = 0;
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
      await_idle(p);
      ml5_add_layer(p, seq, 0, STRIDE, score, resident);
      memset(staging, 0, n * STRIDE);
      memset(m.wanted, 0, sizeof m.wanted);
      for (unsigned i = 0; i < USES; ++i) {
        const unsigned e = i < n ? i : BASE + i;
        m.wanted[e / 32] |= 1u << (e % 32);
      }
      m.layer = seq++;
      unsigned before[2] = {0};
      const uint64_t calls = ml5_read_calls(p);
      for (int j = 0; j < p->rings; ++j) before[j] = __atomic_load_n(p->ring[j].sq_tail, __ATOMIC_ACQUIRE);
      atomic_store_explicit(word(&m.asked), seq, memory_order_release);
      ml5_drain(p);
      assert(m.count == n);
      for (unsigned i = 0; i < n; ++i) {
        while (atomic_load_explicit(word(&m.arrived[i]), memory_order_acquire) != seq) pause_ns(10000);
        assert(m.fill[i].expert == i && m.fill[i].buffer == i);
        assert(!memcmp(staging + i * STRIDE, records + i * STRIDE, STRIDE));
        atomic_store_explicit(word(&m.taken[i]), seq, memory_order_release);
      }
      if (!rings) {
        const uint64_t reads = ml5_read_calls(p) - calls;
        assert(reads == n * ((STRIDE + PIECE_BYTES - 1) / PIECE_BYTES));
        submissions += (unsigned)reads;
        continue;
      }
      unsigned used = 0;
      for (int j = 0; j < 2; ++j) {
        const unsigned delta = __atomic_load_n(p->ring[j].sq_tail, __ATOMIC_ACQUIRE) - before[j];
        submissions += delta;
        used += delta > 0;
      }
      assert(used > 0);
      shared += used == 2;
    }
    if (rings) printf("misses=%u submissions=%u both_issuers=%u/%d max_submit=%u\n",
                      n, submissions, shared, REPEATS, atomic_load(&largest));
    else printf("misses=%u preads=%u\n", n, submissions);
  }
  // Repeat each route four times against a stale profile, varying only the reuse distance.
  for (unsigned period = 2; period <= 4; ++period) {
    const unsigned layer = groups * REPEATS + period - 2, width = COLD / period;
    for (int i = 0; i < SLOTS; ++i) score[BASE + i] = 100;
    ml5_add_layer(p, layer, 0, STRIDE, score, resident);
    unsigned total = 0;
    printf("period=%u misses=", period);
    for (unsigned step = 0; step < 4 * period; ++step) {
      const unsigned start = (step % period) * width;
      memset(m.wanted, 0, sizeof m.wanted);
      for (unsigned i = 0; i < USES; ++i) {
        const unsigned e = i < width ? start + i : BASE + i;
        m.wanted[e / 32] |= 1u << (e % 32);
      }
      m.layer = layer;
      ++seq;
      atomic_store_explicit(word(&m.asked), seq, memory_order_release);
      ml5_drain(p);
      assert(m.count <= width);
      printf("%s%u", step ? "," : "", m.count);
      total += m.count;
      for (unsigned i = 0; i < m.count; ++i) {
        while (atomic_load_explicit(word(&m.arrived[i]), memory_order_acquire) != seq) pause_ns(10000);
        unsigned e = m.fill[i].expert;
        assert(e >= start && e < start + width && m.fill[i].buffer == i);
        assert(!memcmp(staging + i * STRIDE, records + e * STRIDE, STRIDE));
        atomic_store_explicit(word(&m.taken[i]), seq, memory_order_release);
      }
      for (unsigned i = 0; i < width; ++i) assert(p->layer[layer].slot_of[start + i] >= 0);
    }
    printf(" total=%u bytes=%zu\n", total, (size_t)total * STRIDE);
  }
  uint64_t totals[5];
  ml5_totals(p, totals);
  const int buffered = ml5_buffered(p);
  assert(!refuse_direct || buffered);
  assert(totals[4] == STRIDE * totals[1]);
  ml5_close(p);  // joins the advice worker
  printf("slots=%d buffered=%d records=%llu advice=%u partial_spans=%u advised_bytes=%llu\n",
         SLOTS, buffered, (unsigned long long)totals[1], atomic_load(&advice),
         atomic_load(&partial), atomic_load(&advised));
  assert(atomic_load(&advised) == (buffered ? totals[4] : 0));
  free(staging);
  munmap(records, bytes);
  return 0;
}
