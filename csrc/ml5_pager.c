// SPDX-License-Identifier: Apache-2.0
//
// The host side of the expert pager, for TP1/2 and the optional paged TP3 profile:
// which experts are resident, and reading the others from the NVMe drive.
//
// During decoding a thread of its own does both, because a step has no time for Python. A kernel
// posts the experts a layer needs, this thread answers with the slots for those that are missing
// and has them read, and a second kernel copies each one into its slot as it arrives (ml5_pager.cu).
// During a prefill, Python plans (ml5_plan) and asks for reads itself (ml5_read_batch, ml5_wait). The two
// modes share the cache: the planner waits for the GPU count event and the previous host acknowledgment.
//
// An expert's score is the number of decode steps that used it, where a use counts half after
// HALF_LIFE steps. The lowest score outside the current and (when
// capacity allows) preceding small decode set makes room.
//
// Reads go through io_uring when the kernel and the container's seccomp profile allow it: a few rings
// with up to ML5_PAGER_QD reads each in flight, one io_uring_enter per batch of pieces taken from the
// queue. Docker's default profile answers io_uring_setup with EPERM, an old kernel with ENOSYS, and a
// sysctl can disable it: then, and with ML5_PAGER_IO=pread, the same queue feeds `threads` pread readers.
// ML5_PAGER_IO=uring refuses to fall back. Both read into the same staging pages and complete the same jobs.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__) && defined(__has_include) && !defined(ML5_NO_URING)  // ML5_NO_URING: pread readers only
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#ifdef IORING_FEAT_RW_CUR_POS  // headers of Linux 5.6 or later, which have IORING_OP_READ
#include <sys/mman.h>
#include <sys/syscall.h>
#define ML5_URING 1
#ifndef __NR_io_uring_setup  // the same numbers on every architecture since Linux 5.1
#define __NR_io_uring_setup 425
#define __NR_io_uring_enter 426
#endif
#endif
#endif
#endif

#include "ml5_pager.h"

// Test hooks (tests/cuda_shim/slow_drive.h): refuse a direct read, or refuse io_uring with an errno.
#ifndef ML5_REFUSE_DIRECT
#define ML5_REFUSE_DIRECT(fd) 0
#endif
#ifndef ML5_URING_REFUSED
#define ML5_URING_REFUSED() 0
#endif

#define HALF_LIFE 512.0
#define ZIPF_EXPONENT 0.841641914224085  // 80 expected distinct experts in 120 draws from 512
#define PROMPT_STEPS 16.0      // cap one scan, regardless of chunk size
#define STEP_TOKENS 3.0        // of a decode step, to compare a prompt's tokens with steps
#ifndef PIECE_BYTES
#define PIECE_BYTES (1u << 20)  // one read. A record takes several, for the drive's queue depth
#endif
#define BULK_BYTES (8u * PIECE_BYTES)  // contiguous boot/prompt runs
#define DECODE_INFLIGHT_PIECES 24u     // paired, ordered decode window (24 MiB on GB10)
#define PREFILL_INFLIGHT_MIB 96u       // bounded io_uring prefill window for dynamic ring work-stealing
#define QUEUE 8192u             // a power of two
#define FADVISE_QUEUE 2048u     // bounded async POSIX_FADV_DONTNEED queue (power of two)
#define SPIN_NS 20000000ull           // 20 ms hot spin across active decode layers/steps
#define IDLE_WARM_NS 200000000ull     // 200 ms warm backoff (50 us sleep)
#define IDLE_COOL_NS 2000000000ull    // 2 s cool backoff (250 us sleep), then 1 ms deep idle
#define RING_DEPTH 64           // reads in flight per ring, ML5_PAGER_QD
#define RINGS 2                 // rings, each with its own thread, ML5_PAGER_RINGS
#define MAX_RINGS 8
#define GUESSES 24              // staging buffers after decode's, for what the next request may want (prestage.h)
#define GUESS_READERS 4         // 1 MiB each: what a request can find in front of it on the drive
// Wave 17: 8-way scan-resistant 2-segment SLRU (2 Probationary + 6 Protected per 8-way group).
#define ML5_SLRU_WAYS 8u
#define ML5_SLRU_PROB_WAYS 2u
#define ML5_SLRU_PROT_WAYS 6u
#define ML5_SLRU_GROUPS (ML5_EXPERTS / ML5_SLRU_WAYS)
#define ML5_SLRU_REF_BIT  0x01u  // Probationary (T1) reference / warm bit
#define ML5_SLRU_PROT_BIT 0x04u  // Protected (T2) residency bit (6 of 8 ways)
#define ML5_SLRU_PREF_BIT 0x08u  // Protected (T2) second-chance recency bit

#ifdef POSIX_FADV_DONTNEED
struct fadvise_item {
  uint64_t offset;
  uint64_t bytes;
};
#endif

struct layer {
  uint64_t offset, bytes;  // of its records in the file
  double unit;             // what one use is worth now; growing it ages all earlier ones
  double score[ML5_EXPERTS];
  double decode[ML5_EXPERTS];  // prompt traffic alone cannot enter the protected set
  uint32_t previous[ML5_EXPERTS / 32];  // one decode step of recency, independent of the persisted profile
  int32_t slot_of[ML5_EXPERTS];  // or -1
  int32_t expert_in[ML5_EXPERTS];
  uint8_t slru_bits[ML5_EXPERTS];          // per-slot 2-segment SLRU flags (T1 ref / T2 prot & second-chance)
  uint8_t slru_hand[ML5_SLRU_GROUPS];      // per-8-way-group Clock hand for T2 aging
  uint8_t slru_group_prot[ML5_SLRU_GROUPS];  // live Protected (T2) count in each 8-way group
  uint32_t slru_prot_count;                // live Protected (T2) count in this layer
};

struct job {  // the reads of one decode record or one sorted transaction
  atomic_uint left;
  _Atomic uint32_t* ready;  // gets `number` after the last one
  uint32_t number;
  int notify;  // host waiters only
  uint64_t offset, bytes;  // exact contiguous range, or bytes=0 for piecewise eviction
};

struct piece {
  char* to;
  uint64_t offset;
  uint32_t bytes;
  struct job* job;
};

struct guess {  // a record that the next request may want, in staging buffer ML5_FILLS + its index
  int32_t expert;         // or -1: dropped or taken
  uint32_t next, pieces;  // the next piece to read, of how many
  uint32_t taken;         // the request that uses it
};

struct ring;

struct ml5_pager {
  int file, buffered, layers, slots, steps_buffers, buffers, threads;
  int rings, depth, refused, rings_ready;  // io_uring rings and reads per ring, or 0; the errno that made it fall back
  int slru_enabled;  // 8-way scan-resistant SLRU policy (ML5_PAGER_SLRU, default 1)
  struct ring* ring;
  atomic_bool use_buffered;
  atomic_uint_fast64_t calls, drops, decode_bytes, decode_posts;
  atomic_uint_fast64_t slru_promotions, slru_demotions, slru_scan_bypasses;
  atomic_uint slru_prot_total;
  atomic_uint flying, peak;  // reads in flight now, and at most
  int standalone;  // TP1 has full-width records, twice the size of TP2's
  uint32_t decode_limit_bytes, prefill_limit_bytes;
  atomic_uint decode_inflight_bytes, prefill_inflight_bytes, queued;
  char* staging;
  uint64_t stride;
  struct ml5_mailbox* mailbox;
  struct layer* layer;
  double prior[ML5_EXPERTS];  // bounded first-use credit, indexed by observed popularity rank
  uint32_t small_piece;
  atomic_uint decode_buffers;
  struct job* job;           // of each staging buffer
  _Atomic uint32_t* loaded;  // ml5_read's completions, by buffer
  atomic_uint_fast64_t uses[2], misses[2], bytes_read;  // the first by decode steps, the second by prompts
  atomic_uint served;  // last decode request whose post-answered prestage has finished (for ml5_drain)
  atomic_bool closing;
  pthread_mutex_t lock, scores;  // the second is for whoever changes the scores, and ml5_scores
  pthread_cond_t work, done;
  struct piece queue[QUEUE];
  uint32_t head, tail, sleeping;  // of the queue, under the lock
  uint32_t claim;  // max pieces taken on the first pass of a shared burst
  atomic_uint_fast64_t shared_bursts, ring_reads[MAX_RINGS], ring_enters, ring_wait_ns;
  int guesses, guess_layer, guessing;  // buffers for them, or 0; their layer; pieces of them being read
  struct guess guess[GUESSES];         // under the lock, like the counts of one trial
  uint32_t guess_begun, guess_used, guess_pause;
  pthread_cond_t guessed;
  pthread_t guesser[GUESS_READERS];
  atomic_uint_fast64_t guess_stats[4];
#ifdef POSIX_FADV_DONTNEED
  pthread_mutex_t fadv_lock;
  pthread_cond_t fadv_work;
  struct fadvise_item fadv_q[FADVISE_QUEUE];
  uint32_t fadv_head, fadv_tail;
  int fadv_closing, fadv_started;
  pthread_t fadv_thread;
#endif
  pthread_t server, reader[64];
};

static void note_flying(struct ml5_pager* p, unsigned more) {
  const unsigned now = atomic_fetch_add_explicit(&p->flying, more, memory_order_relaxed) + more;
  unsigned peak = atomic_load_explicit(&p->peak, memory_order_relaxed);
  while (now > peak && !atomic_compare_exchange_weak_explicit(&p->peak, &peak, now, memory_order_relaxed, memory_order_relaxed)) {
  }
}

static _Atomic uint32_t* word(uint32_t* p) { return (_Atomic uint32_t*)p; }

static uint64_t now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}

static void pause_ns(long ns) { nanosleep(&(struct timespec){0, ns}, NULL); }

// The GPU is waiting for this expert, and there is no other source for it.
static void give_up(const char* what, uint64_t offset) {
  fprintf(stderr, "ml5: %s at byte %llu of the expert store: %s\n", what, (unsigned long long)offset, strerror(errno));
  abort();
}

// Use ordinary, page-aligned RAM registered with CUDA. If a filesystem refuses direct
// I/O into that mapping, retry into the same pages via the buffered fd and latch it.
// Never allocate an extra copy of a record per reader.
#ifdef POSIX_FADV_DONTNEED
// Offload buffered page-cache eviction off the critical-path I/O threads and coalesce
// consecutive pieces of the same expert record into one posix_fadvise call.
static void fadvise_defer(struct ml5_pager* p, uint64_t offset, uint64_t bytes) {
  if (!bytes || p->buffered < 0) return;
  if (!p->fadv_started) {
    posix_fadvise(p->buffered, (off_t)offset, (off_t)bytes, POSIX_FADV_DONTNEED);
    return;
  }
  pthread_mutex_lock(&p->fadv_lock);
  const uint32_t used = p->fadv_tail - p->fadv_head;
  if (used > 0) {
    struct fadvise_item* last = &p->fadv_q[(p->fadv_tail - 1) & (FADVISE_QUEUE - 1)];
    if (last->offset + last->bytes == offset) {
      last->bytes += bytes;
      pthread_mutex_unlock(&p->fadv_lock);
      return;
    }
  }
  if (used < FADVISE_QUEUE) {
    p->fadv_q[p->fadv_tail++ & (FADVISE_QUEUE - 1)] = (struct fadvise_item){offset, bytes};
    if (used == 0) pthread_cond_signal(&p->fadv_work);
    pthread_mutex_unlock(&p->fadv_lock);
    return;
  }
  pthread_mutex_unlock(&p->fadv_lock);
  posix_fadvise(p->buffered, (off_t)offset, (off_t)bytes, POSIX_FADV_DONTNEED);
}

static void* fadvise_worker(void* arg) {
  struct ml5_pager* p = arg;
  struct fadvise_item batch[16];
  for (;;) {
    pthread_mutex_lock(&p->fadv_lock);
    while (p->fadv_head == p->fadv_tail && !p->fadv_closing)
      pthread_cond_wait(&p->fadv_work, &p->fadv_lock);
    unsigned n = 0;
    while (p->fadv_head != p->fadv_tail && n < 16)
      batch[n++] = p->fadv_q[p->fadv_head++ & (FADVISE_QUEUE - 1)];
    const int stop = p->fadv_closing && p->fadv_head == p->fadv_tail;
    pthread_mutex_unlock(&p->fadv_lock);
    for (unsigned i = 0; i < n; ++i)
      posix_fadvise(p->buffered, (off_t)batch[i].offset, (off_t)batch[i].bytes, POSIX_FADV_DONTNEED);
    if (stop) break;
  }
  return NULL;
}
#endif

static void read_piece(struct ml5_pager* p, const struct piece* piece) {
  for (uint32_t done = 0; done < piece->bytes;) {
    const int buffered = atomic_load_explicit(&p->use_buffered, memory_order_relaxed);
    const uint64_t offset = piece->offset + done;
    const int fd = buffered ? p->buffered : p->file;
    ssize_t n = !buffered && ML5_REFUSE_DIRECT(fd) ? (errno = EFAULT, -1) : pread(fd, piece->to + done, piece->bytes - done, offset);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (n < 0 && !buffered && (errno == EFAULT || errno == EINVAL || errno == EOPNOTSUPP)) {
      atomic_store(&p->use_buffered, 1);
      continue;
    }
    if (n <= 0) give_up(n ? "read error" : "the file ends", offset);
    atomic_fetch_add_explicit(&p->calls, 1, memory_order_relaxed);
    done += n;
  }
}

// A record is complete in its buffer.
static void publish(_Atomic uint32_t* ready, uint32_t number) {
#if defined(__aarch64__)
  __asm__ volatile("dmb sy" ::: "memory");  // include the GPU observing mapped memory
#else
  atomic_thread_fence(memory_order_release);
#endif
  atomic_store_explicit(ready, number, memory_order_release);
}

// A piece is in its buffer. Return true only to the last completing reader.
static int arrived(struct ml5_pager* p, const struct piece* piece) {
  atomic_fetch_add_explicit(&p->bytes_read, piece->bytes, memory_order_relaxed);
  atomic_fetch_sub_explicit(&p->flying, 1, memory_order_relaxed);
  struct job* job = piece->job;
  // The acq_rel chain joins pieces completed on different readers/rings, and whoever took a guess.
  // Only then is it settled whom to tell, and once told the GPU or host may immediately reuse this job.
  if (atomic_fetch_sub_explicit(&job->left, 1, memory_order_acq_rel) != 1) return 0;
  publish(job->ready, job->number);
  return 1;
}

// Both readers publish complete records before dropping buffered pages.
// Snapshot the job first. A consumer can recycle it as soon as arrived()
// publishes, while this thread still owns its private piece.
static int finish_piece(struct ml5_pager* p, const struct piece* piece) {
  const int notify = piece->job->notify;
#ifdef POSIX_FADV_DONTNEED
  const uint64_t start = piece->job->offset, bytes = piece->job->bytes;
#endif
  const int complete = arrived(p, piece);
#ifdef POSIX_FADV_DONTNEED
  if ((complete || !bytes) && atomic_load_explicit(&p->use_buffered, memory_order_relaxed)) {
    fadvise_defer(p, bytes ? start : piece->offset, bytes ? bytes : piece->bytes);
    atomic_fetch_add_explicit(&p->drops, 1, memory_order_relaxed);
  }
#endif
  return complete && notify;
}

static void* read_pieces(void* arg) {
  struct ml5_pager* p = arg;
  pthread_mutex_lock(&p->lock);
  for (;;) {
    while (p->head == p->tail && !p->closing) {
      ++p->sleeping;
      pthread_cond_wait(&p->work, &p->lock);
      --p->sleeping;
    }
    if (p->head == p->tail) break;
    const struct piece piece = p->queue[p->head++ % QUEUE];
    atomic_fetch_sub_explicit(&p->queued, 1, memory_order_relaxed);
    pthread_mutex_unlock(&p->lock);
    note_flying(p, 1);
    read_piece(p, &piece);
    const int wake = finish_piece(p, &piece);
    pthread_mutex_lock(&p->lock);
    if (wake) pthread_cond_broadcast(&p->done);
  }
  pthread_mutex_unlock(&p->lock);
  return NULL;
}

#ifdef ML5_URING
// One ring and the thread that owns it: it takes pieces from the queue while it has room, submits them
// with one io_uring_enter, and completes them as the drive answers. Short and interrupted reads go again
// for the rest; a direct read the filesystem refuses latches the buffered descriptor, as read_piece does.
struct op {
  struct piece piece;
  uint32_t done;
};

struct ring {
  struct ml5_pager* pager;
  int fd, init_state, init_errno;
  unsigned req_entries, entries, busy;  // busy: ops that are prepared or in flight
  uint32_t last_decode_done, last_prefill_done;
  unsigned *sq_head, *sq_tail, *sq_mask, *sq_array, *cq_head, *cq_tail, *cq_mask;
  struct io_uring_sqe* sqes;
  struct io_uring_cqe* cqes;
  void *sq_map, *cq_map;
  size_t sq_bytes, cq_bytes, sqe_bytes;
  struct op* ops;
  uint32_t* free_ops;
  unsigned free_count;
  pthread_t thread;
};

static int ring_enter(int fd, unsigned submit, unsigned wait) {
  return (int)syscall(__NR_io_uring_enter, fd, submit, wait, wait ? IORING_ENTER_GETEVENTS : 0, NULL, 0);
}

static void ring_free(struct ring* r) {
  if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqe_bytes);
  if (r->cq_map && r->cq_map != MAP_FAILED && r->cq_map != r->sq_map) munmap(r->cq_map, r->cq_bytes);
  if (r->sq_map && r->sq_map != MAP_FAILED) munmap(r->sq_map, r->sq_bytes);
  if (r->fd >= 0) close(r->fd);
  free(r->ops), free(r->free_ops);
  r->fd = -1, r->sqes = NULL, r->sq_map = r->cq_map = NULL, r->ops = NULL, r->free_ops = NULL;
}

// Returns 0, or -1 with errno set and nothing left open. Called on the owner worker thread
// so Linux 6.1+/7.0 SINGLE_ISSUER | DEFER_TASKRUN eliminates cross-CPU IPI task_work storms.
static int ring_setup(struct ring* r, unsigned entries) {
  // start_rings allocated zeroed state. Never overwrite the parent's
  // pthread handle or reset init_state while the parent is waiting.
  const int refused = ML5_URING_REFUSED();
  if (refused) {
    errno = refused;
    return -1;
  }
  struct io_uring_params params;
  static const unsigned try_flags[] = {
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
      IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN,
#endif
#ifdef IORING_SETUP_COOP_TASKRUN
      IORING_SETUP_COOP_TASKRUN,
#endif
      0u,
  };
  for (size_t i = 0; i < sizeof(try_flags) / sizeof(try_flags[0]); ++i) {
    memset(&params, 0, sizeof params);
    params.flags = try_flags[i];
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
    // The full-width TP1 reader uses Opus W11's cooperative completion
    // policy. Keep the paired worker-owned deferred rings.
    if (r->pager->standalone && (params.flags & IORING_SETUP_DEFER_TASKRUN)) continue;
#endif
    r->fd = (int)syscall(__NR_io_uring_setup, entries, &params);
    if (r->fd >= 0 || errno != EINVAL) break;
  }
  if (r->fd < 0) return -1;
  r->entries = params.sq_entries;
  r->sq_bytes = params.sq_off.array + params.sq_entries * sizeof(unsigned);
  r->cq_bytes = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
  const int single = params.features & IORING_FEAT_SINGLE_MMAP;
  if (single) r->sq_bytes = r->cq_bytes = r->sq_bytes > r->cq_bytes ? r->sq_bytes : r->cq_bytes;
  r->sq_map = mmap(NULL, r->sq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
  if (r->sq_map == MAP_FAILED) goto fail;
  r->cq_map = single ? r->sq_map : mmap(NULL, r->cq_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_CQ_RING);
  if (r->cq_map == MAP_FAILED) goto fail;
  r->sqe_bytes = params.sq_entries * sizeof(struct io_uring_sqe);
  r->sqes = mmap(NULL, r->sqe_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES);
  if (r->sqes == MAP_FAILED) goto fail;
  char *sq = r->sq_map, *cq = r->cq_map;
  r->sq_head = (unsigned*)(sq + params.sq_off.head), r->sq_tail = (unsigned*)(sq + params.sq_off.tail);
  r->sq_mask = (unsigned*)(sq + params.sq_off.ring_mask), r->sq_array = (unsigned*)(sq + params.sq_off.array);
  r->cq_head = (unsigned*)(cq + params.cq_off.head), r->cq_tail = (unsigned*)(cq + params.cq_off.tail);
  r->cq_mask = (unsigned*)(cq + params.cq_off.ring_mask);
  r->cqes = (struct io_uring_cqe*)(cq + params.cq_off.cqes);
  r->ops = calloc(r->entries, sizeof *r->ops);
  r->free_ops = calloc(r->entries, sizeof *r->free_ops);
  if (!r->ops || !r->free_ops) {
    errno = ENOMEM;
    goto fail;
  }
  for (unsigned i = 0; i < r->entries; ++i) r->free_ops[i] = r->entries - 1 - i;
  r->free_count = r->entries;
  return 0;
fail:;
  const int error = errno;
  ring_free(r);
  errno = error;
  return -1;
}

// Queues the rest of an op's piece. The caller submits.
static void ring_prepare(struct ml5_pager* p, struct ring* r, uint32_t index) {
  struct op* op = &r->ops[index];
  int buffered = atomic_load_explicit(&p->use_buffered, memory_order_relaxed);
  if (!buffered && ML5_REFUSE_DIRECT(p->file)) atomic_store(&p->use_buffered, 1), buffered = 1;
  const unsigned tail = *r->sq_tail, at = tail & *r->sq_mask;
  struct io_uring_sqe* sqe = &r->sqes[at];
  memset(sqe, 0, sizeof *sqe);
  sqe->opcode = IORING_OP_READ;
  sqe->fd = buffered ? p->buffered : p->file;
  sqe->addr = (uint64_t)(uintptr_t)(op->piece.to + op->done);
  sqe->len = op->piece.bytes - op->done;
  sqe->off = op->piece.offset + op->done;
  sqe->user_data = index | (uint64_t)buffered << 32;
  r->sq_array[at] = at;
  __atomic_store_n(r->sq_tail, tail + 1, __ATOMIC_RELEASE);
}

// One issuer per ring, no SQPOLL. On a partial submission or an interrupt
// only the kernel's acquired head says which entries it has consumed.
static unsigned ring_unsent(const struct ring* r) {
  return *r->sq_tail - __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
}

// One block through every ring, into a staging page nobody uses yet: a seccomp profile may allow io_uring_setup
// and still refuse io_uring_enter, and a kernel before 5.6 answers IORING_OP_READ with EINVAL.
static int ring_works(struct ring* r, int file, char* to) {
  const unsigned tail = *r->sq_tail, at = tail & *r->sq_mask;
  memset(&r->sqes[at], 0, sizeof r->sqes[at]);
  r->sqes[at].opcode = IORING_OP_READ;
  r->sqes[at].fd = file;
  r->sqes[at].addr = (uint64_t)(uintptr_t)to;
  r->sqes[at].len = 4096;
  r->sq_array[at] = at;
  __atomic_store_n(r->sq_tail, tail + 1, __ATOMIC_RELEASE);
  int done;
  while ((done = ring_enter(r->fd, ring_unsent(r), 1)) < 0 && errno == EINTR) {
  }
  if (done < 0) return -1;
  const unsigned head = *r->cq_head;
  if (__atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE) == head) return errno = EIO, -1;
  const int result = r->cqes[head & *r->cq_mask].res;
  __atomic_store_n(r->cq_head, head + 1, __ATOMIC_RELEASE);
  return result == 4096 ? 0 : (errno = result < 0 ? -result : EIO, -1);
}

// Completes what the drive has answered. Returns whether a host waiter has to be woken.
static int ring_reap(struct ml5_pager* p, struct ring* r) {
  int wake = 0;
  uint32_t done_decode = 0, done_prefill = 0;
  unsigned head = *r->cq_head;
  const unsigned tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
  for (; head != tail; ++head) {
    const struct io_uring_cqe* cqe = &r->cqes[head & *r->cq_mask];
    const uint32_t index = (uint32_t)cqe->user_data;
    const int buffered = (int)(cqe->user_data >> 32), result = cqe->res;
    if (index >= r->entries || !r->ops[index].piece.job) {
      errno = EPROTO;
      give_up("invalid io_uring completion ticket", 0);
    }
    struct op* op = &r->ops[index];
    const uint64_t offset = op->piece.offset + op->done;
    if (result == -EINTR || result == -EAGAIN) {
      ring_prepare(p, r, index);
      continue;
    }
    if (result < 0 && !buffered && (result == -EFAULT || result == -EINVAL || result == -EOPNOTSUPP)) {
      atomic_store(&p->use_buffered, 1);
      ring_prepare(p, r, index);
      continue;
    }
    if (result > 0 && (uint32_t)result > op->piece.bytes - op->done) {
      errno = EPROTO;
      give_up("oversized io_uring completion", offset);
    }
    if (result <= 0) {
      errno = result ? -result : EIO;
      give_up(result ? "read error" : "the file ends", offset);
    }
    atomic_fetch_add_explicit(&p->calls, 1, memory_order_relaxed);
    op->done += (uint32_t)result;
    // A positive short CQE is not a completed piece. Resubmit only its
    // suffix. Never decrement the job or publish a partial buffer.
    if (op->done != op->piece.bytes) {
      ring_prepare(p, r, index);
      continue;
    }
    if (op->piece.job->notify) done_prefill += op->piece.bytes;
    else done_decode += op->piece.bytes;
    wake |= finish_piece(p, &op->piece);
    op->piece.job = NULL;
    r->free_ops[r->free_count++] = index;
    --r->busy;
  }
  __atomic_store_n(r->cq_head, head, __ATOMIC_RELEASE);
  r->last_decode_done = done_decode;
  r->last_prefill_done = done_prefill;
  if (done_decode && p->decode_limit_bytes)
    atomic_fetch_sub_explicit(&p->decode_inflight_bytes, done_decode, memory_order_release);
  if (done_prefill && p->prefill_limit_bytes)
    atomic_fetch_sub_explicit(&p->prefill_inflight_bytes, done_prefill, memory_order_release);
  return wake;
}

// Called under the FIFO mutex with a nonempty queue. Include the next piece.
// Always admit at least one piece when nothing of that class is in flight or claimed,
// so a single piece larger than a manual cap can never deadlock.
static int piece_capped(const struct ml5_pager* p, uint32_t claimed_decode, uint32_t claimed_prefill) {
  if (p->closing) return 0;
  const struct piece* next = &p->queue[p->head % QUEUE];
  if (next->job->notify) {
    if (!p->prefill_limit_bytes) return 0;
    const uint64_t inflight = atomic_load_explicit(&p->prefill_inflight_bytes, memory_order_acquire);
    return (inflight + claimed_prefill > 0) && (inflight + claimed_prefill + next->bytes > p->prefill_limit_bytes);
  }
  if (!p->decode_limit_bytes) return 0;
  const uint64_t inflight = atomic_load_explicit(&p->decode_inflight_bytes, memory_order_acquire);
  return (inflight + claimed_decode > 0) && (inflight + claimed_decode + next->bytes > p->decode_limit_bytes);
}

static void* ring_pieces(void* arg) {
  struct ring* r = arg;
  struct ml5_pager* p = r->pager;
  const unsigned req = r->req_entries;
  const int ok = !ring_setup(r, req) && !ring_works(r, p->buffered, p->staging);
  const int err = ok ? 0 : (errno ? errno : EIO);
  if (!ok) ring_free(r);
  pthread_mutex_lock(&p->lock);
  r->init_errno = err;
  r->init_state = ok ? 1 : -1;
  pthread_cond_broadcast(&p->done);
  if (!ok) {
    pthread_mutex_unlock(&p->lock);
    return NULL;
  }
  while (!p->rings_ready && !p->closing) pthread_cond_wait(&p->work, &p->lock);
  int wake = 0;
  for (;;) {
    if (wake) {
      pthread_cond_broadcast(&p->done);
      wake = 0;
    }
    if (p->head != p->tail && p->sleeping && !piece_capped(p, 0, 0)) pthread_cond_signal(&p->work);
    while (!p->closing && !r->busy && (p->head == p->tail || piece_capped(p, 0, 0))) {
      ++p->sleeping;
      pthread_cond_wait(&p->work, &p->lock);
      --p->sleeping;
    }
    if (p->head == p->tail && !r->busy) break;
    // Reserve a bounded share of the FIFO, then fill the private SQ outside the
    // queue mutex. Only completions can decrease the outstanding byte
    // count during this claim. Publish both counters once per batch.
    unsigned taken = 0, before = r->free_count;
    uint32_t claimed_decode = 0, claimed_prefill = 0;
    const unsigned limit = p->claim ? p->claim : r->entries;
    while (p->head != p->tail && r->free_count && taken < limit) {
      const struct piece* next = &p->queue[p->head % QUEUE];
      if (piece_capped(p, claimed_decode, claimed_prefill)) break;
      const uint32_t index = r->free_ops[--r->free_count];
      r->ops[index] = (struct op){*next, 0};
      if (next->job->notify) {
        if (p->prefill_limit_bytes) claimed_prefill += next->bytes;
      } else if (p->decode_limit_bytes) {
        claimed_decode += next->bytes;
      }
      ++p->head;
      ++taken;
    }
    if (claimed_decode) atomic_fetch_add_explicit(&p->decode_inflight_bytes, claimed_decode, memory_order_relaxed);
    if (claimed_prefill) atomic_fetch_add_explicit(&p->prefill_inflight_bytes, claimed_prefill, memory_order_relaxed);
    if (taken) atomic_fetch_sub_explicit(&p->queued, taken, memory_order_relaxed);
    if (!taken && !r->busy) continue;
    pthread_mutex_unlock(&p->lock);
    for (unsigned i = 0; i < taken; ++i) ring_prepare(p, r, r->free_ops[before - 1 - i]);
    r->busy += taken;
    if (taken) {
      note_flying(p, taken);
      atomic_fetch_add_explicit(&p->ring_reads[r - p->ring], taken, memory_order_relaxed);
    }
    // Submit prepared SQEs and reap CQEs without re-locking p->lock unless a host waiter
    // woke, the ring emptied, or queued work can now refill / wake a peer ring.
    for (;;) {
      const unsigned unsent = ring_unsent(r);
      if (unsent || __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE) == *r->cq_head) {
        for (;;) {
          const uint64_t start = now_ns();
          const int submitted = ring_enter(r->fd, ring_unsent(r), 1);
          const int error = errno;
          atomic_fetch_add_explicit(&p->ring_wait_ns, now_ns() - start, memory_order_relaxed);
          atomic_fetch_add_explicit(&p->ring_enters, 1, memory_order_relaxed);
          if (submitted >= 0) break;
          errno = error;
          if (errno == EINTR) continue;
          if (errno == EAGAIN || errno == EBUSY) {
            if (__atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE) != *r->cq_head) break;
            pause_ns(50000);
            continue;
          }
          give_up("io_uring_enter", 0);
        }
      }
      wake = ring_reap(p, r);
      if (wake || !r->busy) break;
      if (atomic_load_explicit(&p->queued, memory_order_relaxed) &&
          (r->free_count || r->last_decode_done || r->last_prefill_done)) break;
    }
    pthread_mutex_lock(&p->lock);
  }
  pthread_mutex_unlock(&p->lock);
  ring_free(r);
  return NULL;
}
#endif

// ML5_PAGER_IO: auto (the default), uring or pread. Returns -1 for an unknown value.
static int io_wanted(void) {
  const char* io = getenv("ML5_PAGER_IO");
  if (!io || !*io || !strcmp(io, "auto")) return 0;
  if (!strcmp(io, "uring")) return 1;
  if (!strcmp(io, "pread")) return 2;
  return -1;
}

static int setting(const char* name, int fallback, int low, int high) {
  const char* value = getenv(name);
  if (!value || !*value) return fallback;
  char* end;
  const long n = strtol(value, &end, 10);
  return *end || n < low || n > high ? -1 : (int)n;
}

// Sets up the rings, or explains in p->refused why not. Returns 0 if the caller may continue.
static int start_rings(struct ml5_pager* p, int wanted) {
  const int depth = setting("ML5_PAGER_QD", RING_DEPTH, 1, 4096), rings = setting("ML5_PAGER_RINGS", RINGS, 1, MAX_RINGS);
  if (depth < 0 || rings < 0) return errno = EINVAL, -1;
  if (wanted == 2) return 0;
#ifdef ML5_URING
  p->ring = calloc(rings, sizeof *p->ring);
  if (!p->ring) return errno = ENOMEM, -1;
  int started = 0;
  for (int i = 0; i < rings; ++i) {
    p->ring[i].pager = p;
    p->ring[i].fd = -1;
    p->ring[i].req_entries = (unsigned)depth;
    const int error = pthread_create(&p->ring[i].thread, NULL, ring_pieces, &p->ring[i]);
    if (error) {
      p->refused = error;
      break;
    }
    ++started;
    pthread_mutex_lock(&p->lock);
    while (!p->ring[i].init_state) pthread_cond_wait(&p->done, &p->lock);
    const int state = p->ring[i].init_state, err = p->ring[i].init_errno;
    pthread_mutex_unlock(&p->lock);
    if (state < 0) {
      p->refused = err ? err : EIO;
      break;
    }
  }
  if (p->refused) {
    pthread_mutex_lock(&p->lock);
    p->closing = 1;
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->lock);
    for (int j = 0; j < started; ++j) pthread_join(p->ring[j].thread, NULL);
    for (int j = 0; j < started; ++j) ring_free(&p->ring[j]);
    free(p->ring);
    p->ring = NULL;
    p->closing = 0;
    if (wanted == 1) return errno = p->refused, -1;
    return 0;
  }
  pthread_mutex_lock(&p->lock);
  p->rings = rings, p->depth = (int)p->ring[0].entries;
  p->rings_ready = 1;
  pthread_cond_broadcast(&p->work);
  pthread_mutex_unlock(&p->lock);
#ifdef POSIX_FADV_DONTNEED
  posix_fadvise(p->buffered, 0, 4096, POSIX_FADV_DONTNEED);
#endif
  return 0;
#else
  (void)depth, (void)rings;
  p->refused = ENOSYS;  // built without io_uring
  return wanted == 1 ? (errno = ENOSYS, -1) : 0;
#endif
}

// One transaction per decode record or sorted batch. Only merge if both file
// and destination are contiguous. No gap reads, even for a sparse prompt.
static void enqueue(struct ml5_pager* p, int layer, const int32_t* experts, int count,
                   int buffer, _Atomic uint32_t* ready, uint32_t number, uint32_t limit) {
  const struct layer* l = &p->layer[layer];
  struct job* job = &p->job[buffer];
  job->ready = ready;
  job->number = number;
  job->notify = ready == &p->loaded[buffer];
  job->offset = l->offset + experts[0] * l->bytes;
  // Bound page-cache residency for long prefill runs. Never drop a gap.
  const uint64_t span = count * l->bytes;
  job->bytes = span <= (16u << 20) && experts[count - 1] - experts[0] == count - 1 ? span : 0;
  const uint32_t start = p->tail;
  for (int i = 0; i < count;) {
    const int first = i;
    if (count > 1 && l->bytes == p->stride)
      while (i + 1 < count && experts[i + 1] == experts[i] + 1) ++i;
    ++i;
    char* to = p->staging + (buffer + first) * p->stride;
    const uint64_t offset = l->offset + experts[first] * l->bytes, bytes = (i - first) * l->bytes;
    for (uint64_t at = 0; at < bytes; at += limit) {
      const uint64_t left = bytes - at;
      if (p->tail - p->head >= QUEUE) {
        errno = EOVERFLOW;
        give_up("expert read queue capacity exceeded", offset + at);
      }
      p->queue[p->tail++ % QUEUE] = (struct piece){to + at, offset + at, left < limit ? (uint32_t)left : limit, job};
    }
  }
  const uint32_t pieces = p->tail - start;
  atomic_fetch_add_explicit(&p->queued, pieces, memory_order_relaxed);
  atomic_store_explicit(&job->left, pieces, memory_order_relaxed);
}

// Ring capacity is not submission parallelism. Three to ten TP2 misses
// occupy only 18..60 SQEs: waiting for overflow left the second ring idle.
// Compact routes can still use just one issuer if they fit in its SQ.
static unsigned issuers(unsigned pending, unsigned depth, unsigned rings, int spread) {
  unsigned n = (pending + depth - 1) / depth;
  if (spread && n < rings) n = rings;
  if (n > rings) n = rings;
  return n > pending ? pending : n;
}

static void dispatch(struct ml5_pager* p, uint32_t start, int spread, int decode) {
  uint32_t workers = p->tail - start;
  if (p->rings) {
    const unsigned pending = p->tail - p->head;
    workers = issuers(pending, p->depth, p->rings, spread || pending > workers);
    unsigned claim = (pending + workers - 1) / workers;
    if (decode && p->decode_limit_bytes) {
      // Divide the window in *bytes*. A limit of 12 SQEs throttled
      // 256 KiB pieces to 3 MiB and forced another blocking enter even
      // for one 5.58 MiB miss. The shared byte counter is authoritative.
      const uint32_t bytes = p->queue[p->head % QUEUE].bytes;
      const uint32_t share = p->decode_limit_bytes / workers / bytes;
      if (claim > share) claim = share ? share : 1;
    } else if (decode && p->standalone) {
      claim = (unsigned)p->depth;  // one SQ per issuer, as in Opus W11
    } else if (!decode && p->prefill_limit_bytes) {
      // Bound bulk prefill in-flight bytes per ring so large 64-expert waves
      // avoid NVMe queue saturation and retain dynamic work-stealing across rings.
      const uint32_t bytes = p->queue[p->head % QUEUE].bytes;
      const uint32_t share = bytes ? p->prefill_limit_bytes / workers / bytes : 1;
      if (claim > share) claim = share ? share : 1;
    }
    p->claim = claim;
    if (workers > 1) atomic_fetch_add_explicit(&p->shared_bursts, 1, memory_order_relaxed);
  }
  if (p->sleeping && workers >= p->sleeping)
    pthread_cond_broadcast(&p->work);
  else
    for (uint32_t i = 0; i < workers && i < p->sleeping; ++i) pthread_cond_signal(&p->work);
  pthread_mutex_unlock(&p->lock);
}

static int is_wanted(const uint32_t* wanted, int expert) { return wanted[expert / 32] >> (expert % 32) & 1; }

static unsigned slru_group_ways(int slots, unsigned group) {
  const unsigned base = group * ML5_SLRU_WAYS;
  if (base >= (unsigned)slots) return 0;
  const unsigned rem = (unsigned)slots - base;
  return rem < ML5_SLRU_WAYS ? rem : ML5_SLRU_WAYS;
}

static unsigned slru_group_prot_cap(int slots, unsigned group) {
  return (slru_group_ways(slots, group) * ML5_SLRU_PROT_WAYS) / ML5_SLRU_WAYS;
}

static unsigned slru_layer_prot_cap(int slots) {
  return ((unsigned)slots * ML5_SLRU_PROT_WAYS) / ML5_SLRU_WAYS;
}

static void slru_set_bits(struct ml5_pager* p, struct layer* l, int slot, uint8_t next) {
  const uint8_t prev = l->slru_bits[slot];
  l->slru_bits[slot] = next;
  const unsigned g = (unsigned)slot / ML5_SLRU_WAYS;
  const int was_prot = (prev & ML5_SLRU_PROT_BIT) != 0;
  const int now_prot = (next & ML5_SLRU_PROT_BIT) != 0;
  if (now_prot && !was_prot) {
    ++l->slru_group_prot[g];
    ++l->slru_prot_count;
    atomic_fetch_add_explicit(&p->slru_prot_total, 1, memory_order_relaxed);
  } else if (!now_prot && was_prot) {
    --l->slru_group_prot[g];
    --l->slru_prot_count;
    atomic_fetch_sub_explicit(&p->slru_prot_total, 1, memory_order_relaxed);
  }
}

// Record a decode hit on a resident slot in its 8-way SLRU group (2 Probationary + 6 Protected).
// First hit warms Probationary (T1); second hit promotes into Protected (T2), keeping the layer
// at <= 6/8 Protected (leaving >= 2/8 Probationary) via frequency-guarded Clock demotion.
static void slru_record_decode_hit(struct ml5_pager* p, struct layer* l, int slot) {
  if (!p->slru_enabled || slot < 0 || slot >= p->slots) return;
  const uint8_t cur = l->slru_bits[slot];
  if (cur & ML5_SLRU_PROT_BIT) {
    l->slru_bits[slot] = (uint8_t)(cur | ML5_SLRU_PROT_BIT | ML5_SLRU_PREF_BIT | ML5_SLRU_REF_BIT);
    return;
  }
  if (!(cur & ML5_SLRU_REF_BIT)) {
    l->slru_bits[slot] = ML5_SLRU_REF_BIT;
    return;
  }
  const unsigned g = (unsigned)slot / ML5_SLRU_WAYS;
  const unsigned base = g * ML5_SLRU_WAYS;
  const unsigned ways = slru_group_ways(p->slots, g);
  const unsigned gcap = slru_group_prot_cap(p->slots, g);
  const unsigned lcap = slru_layer_prot_cap(p->slots);
  if (!lcap) return;
  // Promote directly while the layer's 6/8 Protected quota has room, keeping >= 2/8 Probationary.
  if (l->slru_prot_count < lcap) {
    slru_set_bits(p, l, slot, ML5_SLRU_PROT_BIT | ML5_SLRU_PREF_BIT | ML5_SLRU_REF_BIT);
    atomic_fetch_add_explicit(&p->slru_promotions, 1, memory_order_relaxed);
    return;
  }
  // Protected tier is at its 6/8 capacity: first try demoting the coldest Protected way in this
  // 8-way group (O(8) Clock scan) when this group is at/above its 6-way cap; if none in this
  // group is colder than the incoming expert, fall back to any over-subscribed group or global
  // coldest Protected way so slot-index placement never traps a hot expert in Probationary.
  const int e_in = l->expert_in[slot];
  int demote_slot = -1;
  double lowest = INFINITY;
  int demote_pref = 1;
  if (l->slru_group_prot[g] >= gcap && gcap > 0) {
    const unsigned start = l->slru_hand[g] % ways;
    for (unsigned step = 0; step < ways; ++step) {
      const int s = (int)(base + (start + step) % ways);
      if (s == slot || !(l->slru_bits[s] & ML5_SLRU_PROT_BIT)) continue;
      const int e = l->expert_in[s];
      if (e < 0) continue;
      const int pref = (l->slru_bits[s] & ML5_SLRU_PREF_BIT) != 0;
      const double sc = l->score[e];
      if (demote_slot < 0 || sc < lowest ||
          (sc == lowest && (pref < demote_pref || (pref == demote_pref && e > l->expert_in[demote_slot]))))
        lowest = sc, demote_pref = pref, demote_slot = s;
    }
  }
  if (demote_slot < 0 || (e_in >= 0 && l->score[e_in] < lowest)) {
    int global_slot = -1;
    double global_lowest = INFINITY;
    int global_over = 0;
    int global_pref = 1;
    for (int s = 0; s < p->slots; ++s) {
      if (s == slot || !(l->slru_bits[s] & ML5_SLRU_PROT_BIT)) continue;
      const int e = l->expert_in[s];
      if (e < 0) continue;
      const unsigned sg = (unsigned)s / ML5_SLRU_WAYS;
      const int over = l->slru_group_prot[sg] > slru_group_prot_cap(p->slots, sg);
      const int pref = (l->slru_bits[s] & ML5_SLRU_PREF_BIT) != 0;
      const double sc = l->score[e];
      if (global_slot < 0 || sc < global_lowest ||
          (sc == global_lowest && (over > global_over ||
           (over == global_over && (pref < global_pref || (pref == global_pref && e > l->expert_in[global_slot]))))))
        global_lowest = sc, global_over = over, global_pref = pref, global_slot = s;
    }
    if (global_slot >= 0 && (demote_slot < 0 || global_lowest < lowest))
      demote_slot = global_slot, lowest = global_lowest;
  }
  if (demote_slot >= 0 && e_in >= 0 && l->score[e_in] >= lowest) {
    const unsigned dg = (unsigned)demote_slot / ML5_SLRU_WAYS;
    const unsigned dways = slru_group_ways(p->slots, dg);
    slru_set_bits(p, l, demote_slot, 0);
    slru_set_bits(p, l, slot, ML5_SLRU_PROT_BIT | ML5_SLRU_PREF_BIT | ML5_SLRU_REF_BIT);
    l->slru_hand[dg] = (uint8_t)(((unsigned)(demote_slot - (int)(dg * ML5_SLRU_WAYS)) + 1u) % dways);
    atomic_fetch_add_explicit(&p->slru_demotions, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->slru_promotions, 1, memory_order_relaxed);
  } else if (demote_slot >= 0) {
    const unsigned dg = (unsigned)demote_slot / ML5_SLRU_WAYS;
    const unsigned dways = slru_group_ways(p->slots, dg);
    l->slru_bits[demote_slot] &= (uint8_t)~ML5_SLRU_PREF_BIT;
    l->slru_hand[dg] = (uint8_t)(((unsigned)(demote_slot - (int)(dg * ML5_SLRU_WAYS)) + 1u) % dways);
  }
}

// Puts an expert into a slot of the table. Returns the one that was there, or ML5_EXPERTS.
static uint32_t place(struct ml5_pager* p, struct layer* l, int expert, int slot, uint8_t slru_init) {
  const int before = l->expert_in[slot];
  if (before >= 0) l->slot_of[before] = -1;
  l->expert_in[slot] = expert;
  l->slot_of[expert] = slot;
  slru_set_bits(p, l, slot, p->slru_enabled ? slru_init : 0);
  return before < 0 ? ML5_EXPERTS : (uint32_t)before;
}

// Choose an eviction victim outside `keep`.
// When SLRU is enabled:
//   - protect_t2 == 1 (bulk 25K/100K prefill sweeps): STRICTLY evict only Probationary (T1)
//     slots so hot Protected (T2) decode experts are NEVER displaced by cold prefill scans.
//   - protect_t2 == 0 (decode misses / tiny prompts): prefer one-shot Probationary (T1) slots
//     first (even if prefill gave them a high transient score); fall back to lowest-score unkept
//     slot across tiers with T1 and non-ref preferred on ties.
// Among equal-score T1 victims, pick the 8-way group with the fewest Protected ways to keep
// all 8-way groups balanced (2 Probationary + 6 Protected) and deterministic across ranks.
static int slru_victim_slot(const struct ml5_pager* p, const struct layer* l, const uint32_t* keep, int protect_t2) {
  for (int s = 0; s < p->slots; ++s)
    if (l->expert_in[s] < 0) return s;
  if (!p->slru_enabled) {
    int best = -1;
    double lowest = INFINITY;
    for (int s = 0; s < p->slots; ++s) {
      const int e = l->expert_in[s];
      if (!is_wanted(keep, e) && (best < 0 || l->score[e] < lowest ||
          (l->score[e] == lowest && e > l->expert_in[best])))
        lowest = l->score[e], best = s;  // lower expert ID wins equal scores on both ranks
    }
    return best;
  }
  int best = -1;
  double lowest = INFINITY;
  int best_ref = 1;
  unsigned best_gprot = ML5_SLRU_WAYS + 1u;
  if (protect_t2) {
    for (int s = 0; s < p->slots; ++s) {
      const int e = l->expert_in[s];
      if (is_wanted(keep, e) || (l->slru_bits[s] & ML5_SLRU_PROT_BIT)) continue;
      const double sc = l->score[e];
      const int ref = (l->slru_bits[s] & ML5_SLRU_REF_BIT) != 0;
      const unsigned gprot = l->slru_group_prot[(unsigned)s / ML5_SLRU_WAYS];
      if (best < 0 || sc < lowest ||
          (sc == lowest && (ref < best_ref ||
           (ref == best_ref && (gprot < best_gprot || (gprot == best_gprot && e > l->expert_in[best]))))))
        lowest = sc, best_ref = ref, best_gprot = gprot, best = s;
    }
    return best;
  }
  // Decode pass 1: evict one-shot Probationary (T1) slots before touching any Protected (T2) expert.
  const double hot_decode = 1.5 * l->unit;
  for (int s = 0; s < p->slots; ++s) {
    const int e = l->expert_in[s];
    if (is_wanted(keep, e) || (l->slru_bits[s] & ML5_SLRU_PROT_BIT) || l->decode[e] >= hot_decode) continue;
    const double sc = l->score[e];
    const int ref = (l->slru_bits[s] & ML5_SLRU_REF_BIT) != 0;
    const unsigned gprot = l->slru_group_prot[(unsigned)s / ML5_SLRU_WAYS];
    if (best < 0 || sc < lowest ||
        (sc == lowest && (ref < best_ref ||
         (ref == best_ref && (gprot < best_gprot || (gprot == best_gprot && e > l->expert_in[best]))))))
      lowest = sc, best_ref = ref, best_gprot = gprot, best = s;
  }
  if (best >= 0) return best;
  // Decode pass 2: all unkept slots are multi-hit or Protected; pick lowest score (T1 / !PREF on tie).
  int best_prot = 1;
  for (int s = 0; s < p->slots; ++s) {
    const int e = l->expert_in[s];
    if (is_wanted(keep, e)) continue;
    const double sc = l->score[e];
    const int prot = (l->slru_bits[s] & ML5_SLRU_PROT_BIT) != 0;
    const int pref = (l->slru_bits[s] & (prot ? ML5_SLRU_PREF_BIT : ML5_SLRU_REF_BIT)) != 0;
    if (best < 0 || sc < lowest ||
        (sc == lowest && (prot < best_prot ||
         (prot == best_prot && (pref < best_ref || (pref == best_ref && e > l->expert_in[best]))))))
      lowest = sc, best_prot = prot, best_ref = pref, best = s;
  }
  return best;
}

static int cheapest_slot(const struct ml5_pager* p, const struct layer* l, const uint32_t* keep) {
  return slru_victim_slot(p, l, keep, 0);
}

// `steps` more steps make every earlier use worth less.
static void age(struct layer* l, double steps) {
  l->unit *= exp2(steps / HALF_LIFE);
  if (l->unit < 1e100) return;
  for (int e = 0; e < ML5_EXPERTS; ++e) {
    l->score[e] /= l->unit;
    l->decode[e] /= l->unit;
  }
  l->unit = 1;
}

#include "prestage.h"

static void answer(struct ml5_pager* p, uint32_t number) {
  struct ml5_mailbox* m = p->mailbox;
  const int layer = m->layer;
  struct layer* l = &p->layer[layer];
  uint32_t wanted[ML5_EXPERTS / 32], n = 0, uses = 0;
  int32_t missing[ML5_FILLS];
  uint32_t buffer[ML5_FILLS];
  memcpy(wanted, m->wanted, sizeof wanted);
  pthread_mutex_lock(&p->scores);
  age(l, 1);
  for (int e = 0; e < ML5_EXPERTS; ++e) {
    if (!is_wanted(wanted, e)) continue;
    if (++uses > (unsigned)p->slots || uses > ML5_FILLS) abort();  // inconsistent GPU request
    l->score[e] += l->unit;
    l->decode[e] += l->unit;
    if (l->slot_of[e] < 0) missing[n++] = e;
    else slru_record_decode_hit(p, l, l->slot_of[e]);
  }
  pthread_mutex_unlock(&p->scores);
  const uint32_t depth = p->decode_buffers;
  const uint32_t piece = n <= 2 ? p->small_piece : PIECE_BYTES;
  // The missing IDs and staging addresses are final. Kick the first
  // window now, overlapping NVMe with the O(slots * misses) eviction scan.
  // A fast read can beat answered: fill acquires that word before using
  // any slot metadata. Never wait for taken until answered is visible.
  const uint32_t first = n < depth ? n : depth;
  const int spread = !p->standalone && (n > 2 || uses > 20);
  for (uint32_t i = 0; i < n; ++i) buffer[i] = i % depth;
  if (first || p->guesses) {
    pthread_mutex_lock(&p->lock);
    const uint32_t start = p->tail;
    for (uint32_t i = 0; i < first; ++i) {
      const int guessed = take_guess(p, layer, missing[i], word(&m->arrived[i]), number);
      if (guessed >= 0) buffer[i] = guessed;
      else enqueue(p, layer, &missing[i], 1, i, word(&m->arrived[i]), number, piece);
    }
    for (int i = 0; i < p->guesses; ++i) drop_guess(p, i);
    if (p->tail != start) dispatch(p, start, spread, 1);  // which unlocks
    else pthread_mutex_unlock(&p->lock);
  }
  // A stale frequency profile can cycle the same few cold slots
  // between alternating routes. Keep one previous short step through
  // its next opportunity for reuse. Never let a full scan pin the cache.
  uint32_t keep[ML5_EXPERTS / 32];
  const int short_step = uses * 3 <= (unsigned)p->slots;
  for (int w = 0; w < ML5_EXPERTS / 32; ++w) {
    keep[w] = wanted[w] | (short_step ? l->previous[w] : 0);
    l->previous[w] = short_step ? wanted[w] : 0;
  }
  for (uint32_t i = 0; i < n; ++i) {
    const int slot = cheapest_slot(p, l, keep);  // at most one slot per requested route
    m->fill[i] = (struct ml5_fill){missing[i], place(p, l, missing[i], slot, ML5_SLRU_REF_BIT), (uint32_t)slot, buffer[i]};
  }
  atomic_fetch_add(&p->uses[0], uses);
  atomic_fetch_add(&p->misses[0], n);
  atomic_fetch_add_explicit(&p->decode_posts, 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&p->decode_bytes, n * l->bytes, memory_order_relaxed);
  // Snapshot guess metadata before publishing m->answered so GPU ml5_fill wakes
  // immediately without waiting on guess_from()'s mutex/ranking/cond_broadcast.
  const uint32_t guess_layer = m->guess_layer;
  uint32_t guessed[ML5_EXPERTS / 32];
  const int have_guess = p->guesses && guess_layer < (uint32_t)p->layers;
  if (have_guess) memcpy(guessed, m->guessed, sizeof guessed);
  m->count = n;
  atomic_store_explicit(word(&m->answered), number, memory_order_release);
  if (have_guess) guess_from(p, guess_layer, guessed, number);
  atomic_store_explicit(&p->served, number, memory_order_release);
  // Only a split or undersized bank needs to recycle buffers in this step.
  for (uint32_t i = first; i < n;) {
    while (atomic_load_explicit(word(&m->taken[i - depth]), memory_order_acquire) != number)
      if (p->closing) return;
    pthread_mutex_lock(&p->lock);
    const uint32_t start = p->tail;
    do {
      enqueue(p, layer, &missing[i], 1, i % depth, word(&m->arrived[i]), number, piece);
      ++i;
    } while (i < n && atomic_load_explicit(word(&m->taken[i - depth]), memory_order_acquire) == number);
    dispatch(p, start, spread, 1);
  }
}

static void* serve(void* arg) {
  struct ml5_pager* p = arg;
  for (uint32_t number = 1;; ++number) {
    uint64_t since = 0;
    for (uint32_t polls = 1; atomic_load_explicit(word(&p->mailbox->asked), memory_order_acquire) != number; ++polls) {
      if (p->closing) return NULL;
      if (polls % 1024) continue;
      const uint64_t now = now_ns();
      if (!since) since = now;
      const uint64_t idle = now - since;
      if (idle <= SPIN_NS) continue;
      const int active_io = atomic_load_explicit(&p->queued, memory_order_relaxed) != 0 ||
                            atomic_load_explicit(&p->flying, memory_order_relaxed) != 0;
      if (active_io || idle <= IDLE_WARM_NS) pause_ns(50000);
      else if (idle <= IDLE_COOL_NS) pause_ns(250000);
      else pause_ns(1000000);
    }
    answer(p, number);
  }
}

// `staging` holds `buffers` records of up to `stride` bytes. The first `steps_buffers` are for decode
// steps, the others for ml5_read. Returns NULL with errno set if the file cannot be used.
struct ml5_pager* ml5_open(const char* path, int layers, int slots, struct ml5_mailbox* mailbox, char* staging, uint64_t stride,
                           int steps_buffers, int buffers, int threads) {
  if (layers < 1 || slots < 80 || slots > ML5_EXPERTS || steps_buffers < 1 || buffers <= steps_buffers || threads < 1 ||
      threads > 64 || !staging || !stride || (uintptr_t)staging % 4096 || stride % 4096 || buffers * ((stride + PIECE_BYTES - 1) / PIECE_BYTES) > QUEUE) {
    errno = EINVAL;
    return NULL;
  }
  const int wanted = io_wanted();
  if (wanted < 0) {
    errno = EINVAL;
    return NULL;
  }
  const int buffered = open(path, O_RDONLY | O_CLOEXEC);
  if (buffered < 0) return NULL;
#ifdef O_DIRECT
  const int file = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
  if (file < 0 && errno != EINVAL && errno != EOPNOTSUPP) {
    close(buffered);
    return NULL;
  }
#else
  const int file = -1;
  fcntl(buffered, F_NOCACHE, 1);
#endif
  if (file >= 0) {
    struct stat direct, fallback;
    if (fstat(file, &direct) || fstat(buffered, &fallback) ||
        direct.st_dev != fallback.st_dev || direct.st_ino != fallback.st_ino) {
      close(file);
      close(buffered);
      errno = ESTALE;
      return NULL;
    }
  }
  struct ml5_pager* p = calloc(1, sizeof *p);
  if (!p) {
    close(buffered);
    if (file >= 0) close(file);
    return NULL;
  }
  p->buffered = buffered;
  atomic_init(&p->use_buffered, file < 0);
  p->file = file, p->layers = layers, p->slots = slots, p->steps_buffers = steps_buffers, p->buffers = buffers, p->threads = threads;
  p->mailbox = mailbox, p->staging = staging, p->stride = stride;
  p->layer = calloc(layers, sizeof *p->layer);
  p->job = calloc(buffers, sizeof *p->job);
  p->loaded = calloc(buffers, sizeof *p->loaded);
  if (!p->layer || !p->job || !p->loaded) {
    free(p->layer), free(p->job), free(p->loaded), free(p);
    close(buffered);
    if (file >= 0) close(file);
    errno = ENOMEM;
    return NULL;
  }
  const int decode_mib = setting("ML5_PAGER_DECODE_MIB", -2, 0, 512);
  const int prefill_mib = setting("ML5_PAGER_PREFILL_MIB", PREFILL_INFLIGHT_MIB, 0, 1024);
  const int slru = setting("ML5_PAGER_SLRU", 1, 0, 1);
  if (decode_mib == -1 || prefill_mib == -1 || slru == -1) {
    free(p->layer), free(p->job), free(p->loaded), free(p);
    close(buffered);
    if (file >= 0) close(file);
    errno = EINVAL;
    return NULL;
  }
  p->slru_enabled = slru;
  atomic_init(&p->slru_promotions, 0);
  atomic_init(&p->slru_demotions, 0);
  atomic_init(&p->slru_scan_bypasses, 0);
  atomic_init(&p->slru_prot_total, 0);
  p->standalone = setting("ML5_PAGER_STEP_TOKENS", 12, 8, 12) == 8;
  // Opus W11 did not put a second 24 MiB ceiling on the full-width
  // single-drive reader. SQ depth and staging still bound the flight.
  const uint32_t window = p->standalone ? 0 : DECODE_INFLIGHT_PIECES * PIECE_BYTES;
  p->decode_limit_bytes = decode_mib == -2 ? window : ((uint32_t)decode_mib << 20);
  p->prefill_limit_bytes = (uint32_t)prefill_mib << 20;
  atomic_init(&p->decode_inflight_bytes, 0);
  atomic_init(&p->prefill_inflight_bytes, 0);
  atomic_init(&p->queued, 0);
  pthread_mutex_init(&p->lock, NULL);
  pthread_mutex_init(&p->scores, NULL);
  pthread_cond_init(&p->work, NULL);
  pthread_cond_init(&p->done, NULL);
  pthread_cond_init(&p->guessed, NULL);
#ifdef POSIX_FADV_DONTNEED
  pthread_mutex_init(&p->fadv_lock, NULL);
  pthread_cond_init(&p->fadv_work, NULL);
#endif
  if (start_rings(p, wanted)) {
    const int error = errno;
#ifdef POSIX_FADV_DONTNEED
    pthread_cond_destroy(&p->fadv_work);
    pthread_mutex_destroy(&p->fadv_lock);
#endif
    pthread_cond_destroy(&p->work);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->guessed);
    pthread_mutex_destroy(&p->lock);
    pthread_mutex_destroy(&p->scores);
    free(p->layer), free(p->job), free(p->loaded), free(p);
    close(buffered);
    if (file >= 0) close(file);
    errno = error;
    return NULL;
  }
  p->decode_buffers = steps_buffers;
  p->small_piece = PIECE_BYTES;
  // A pair of TP2 misses gives only 12 one-MiB reads. Let one ring
  // issue up to 46 quarter-MiB reads. Preserve the FIFO capacity proof
  // even when an operator increases staging above its normal size.
  const uint32_t small = PIECE_BYTES / 4;
  if (p->rings && small >= 4096 && small % 4096 == 0 &&
      (uint64_t)buffers * ((stride + small - 1) / small) <= QUEUE)
    p->small_piece = small;
  double mass = 0;
  for (int i = 0; i < ML5_EXPERTS; ++i) {
    p->prior[i] = pow(i + 1., -ZIPF_EXPONENT);
    mass += p->prior[i];
  }
  for (int i = 0; i < ML5_EXPERTS; ++i)
    p->prior[i] = -expm1(10 * STEP_TOKENS * log1p(-p->prior[i] / mass));
  memset(mailbox, 0, sizeof *mailbox);
#ifdef POSIX_FADV_DONTNEED
  if (!pthread_create(&p->fadv_thread, NULL, fadvise_worker, p)) p->fadv_started = 1;
#endif
  for (int i = 0; !p->rings && i < threads; ++i)
    if (pthread_create(&p->reader[i], NULL, read_pieces, p)) abort();
  if (pthread_create(&p->server, NULL, serve, p)) abort();
  return p;
}

// Set once before the first post. In unsplit mode the preceding
// prefill's last scatter precedes the post on the model stream, and the
// next prefill's count event follows the last fill. DBO keeps separate banks.
void ml5_lend_lanes(struct ml5_pager* p) {
  p->decode_buffers = p->buffers < ML5_FILLS ? (unsigned)p->buffers : ML5_FILLS;
}

// Adds a layer whose experts have been used as `score` says, and fills `resident` with those that
// belong in the slots: the most used first. Warm-start profiles seed the 6/8 Protected (T2) ways
// across every 8-way SLRU group while leaving 2/8 Probationary (T1) ways for cold scans.
void ml5_add_layer(struct ml5_pager* p, int layer, uint64_t offset, uint64_t bytes, const double* score, int32_t* resident) {
  struct layer* l = &p->layer[layer];
  if (!bytes || bytes > p->stride || bytes % 4096 || offset % 4096) abort();
  l->offset = offset, l->bytes = bytes, l->unit = 1;
  memcpy(l->score, score, sizeof l->score);
  memcpy(l->decode, score, sizeof l->decode);  // warm-start evidence ages with the profile
  memset(l->slru_bits, 0, sizeof l->slru_bits);
  memset(l->slru_hand, 0, sizeof l->slru_hand);
  memset(l->slru_group_prot, 0, sizeof l->slru_group_prot);
  l->slru_prot_count = 0;
  for (int e = 0; e < ML5_EXPERTS; ++e) l->slot_of[e] = l->expert_in[e] = -1;
  int32_t top[ML5_EXPERTS] = {0};
  uint8_t picked[ML5_EXPERTS] = {0};
  for (int i = 0; i < p->slots; ++i) {
    int best = -1;
    for (int e = 0; e < ML5_EXPERTS; ++e)
      if (!picked[e] && (best < 0 || score[e] > score[best])) best = e;
    picked[best] = 1;
    top[i] = best;
  }
  const int warm = p->slru_enabled && score[top[0]] > 0;
  if (!warm) {
    for (int s = 0; s < p->slots; ++s) {
      place(p, l, top[s], s, 0);
      resident[s] = top[s];
    }
    return;
  }
  // Place top warm experts into Protected ways (0..gcap-1) of every 8-way group first,
  // then remaining residents into Probationary ways (gcap..ways-1).
  const unsigned ngroups = ((unsigned)p->slots + ML5_SLRU_WAYS - 1u) / ML5_SLRU_WAYS;
  int cursor = 0;
  for (unsigned g = 0; g < ngroups; ++g) {
    const unsigned base = g * ML5_SLRU_WAYS, gcap = slru_group_prot_cap(p->slots, g);
    for (unsigned w = 0; w < gcap && cursor < p->slots; ++w) {
      const int s = (int)(base + w), e = top[cursor++];
      const uint8_t bits = score[e] > 0 ? (ML5_SLRU_PROT_BIT | ML5_SLRU_PREF_BIT | ML5_SLRU_REF_BIT) : 0;
      place(p, l, e, s, bits);
      resident[s] = e;
    }
  }
  for (unsigned g = 0; g < ngroups; ++g) {
    const unsigned base = g * ML5_SLRU_WAYS, ways = slru_group_ways(p->slots, g);
    const unsigned gcap = slru_group_prot_cap(p->slots, g);
    for (unsigned w = gcap; w < ways && cursor < p->slots; ++w) {
      const int s = (int)(base + w), e = top[cursor++];
      place(p, l, e, s, score[e] > 0 ? ML5_SLRU_REF_BIT : 0);
      resident[s] = e;
    }
  }
}

// Reads an expert into a staging buffer that is not for decode steps.
void ml5_read(struct ml5_pager* p, int layer, int expert, int buffer) {
  if (buffer >= ML5_FILLS) end_guesses(p);
  atomic_store(&p->loaded[buffer], 0);
  pthread_mutex_lock(&p->lock);
  const uint32_t start = p->tail;
  enqueue(p, layer, &expert, 1, buffer, &p->loaded[buffer], 1, PIECE_BYTES);
  dispatch(p, start, 0, 0);
}

// Disjoint staging lanes. Only the first buffer is the completion ticket.
void ml5_read_batch(struct ml5_pager* p, int layer, const int32_t* experts, int count, int buffer) {
  if (count < 1 || buffer < p->steps_buffers || count > p->buffers - buffer) abort();
  for (int i = 0; i < count; ++i)
    if ((unsigned)experts[i] >= ML5_EXPERTS || (i && experts[i] <= experts[i - 1])) abort();
  if (buffer + count > ML5_FILLS) end_guesses(p);
  atomic_store(&p->loaded[buffer], 0);
  pthread_mutex_lock(&p->lock);
  const uint32_t start = p->tail;
  enqueue(p, layer, experts, count, buffer, &p->loaded[buffer], 1, BULK_BYTES);
  dispatch(p, start, count > 2, 0);
}

uint64_t ml5_read_calls(struct ml5_pager* p) { return atomic_load(&p->calls); }

// Keep decode demand separate from boot and prefill traffic. All
// counters are cumulative and do not expose any layer or route IDs.
void ml5_decode_stats(struct ml5_pager* p, uint64_t* stats) {
  stats[0] = atomic_load(&p->decode_posts);
  stats[1] = atomic_load(&p->decode_bytes);
  stats[2] = atomic_load(&p->drops);
  stats[3] = p->decode_limit_bytes;
}

// Aggregate 8-way SLRU counters only (zero route IDs or prompts):
// [promotions, demotions, scan_bypasses, protected_slots, total_slots, enabled].
void ml5_slru_stats(struct ml5_pager* p, uint64_t* stats) {
  stats[0] = atomic_load_explicit(&p->slru_promotions, memory_order_relaxed);
  stats[1] = atomic_load_explicit(&p->slru_demotions, memory_order_relaxed);
  stats[2] = atomic_load_explicit(&p->slru_scan_bypasses, memory_order_relaxed);
  stats[3] = atomic_load_explicit(&p->slru_prot_total, memory_order_relaxed);
  stats[4] = (uint64_t)p->layers * (uint64_t)p->slots;
  stats[5] = (uint64_t)p->slru_enabled;
}

// Aggregate only, no request or route data. Time includes waiting for the
// first completion and can overlap across issuers.
int ml5_ring_stats(struct ml5_pager* p, uint64_t* stats) {
  stats[0] = atomic_load(&p->shared_bursts);
  stats[1] = atomic_load(&p->ring_enters);
  stats[2] = atomic_load(&p->ring_wait_ns);
  for (int i = 0; i < p->rings; ++i) stats[3 + i] = atomic_load(&p->ring_reads[i]);
  return p->rings;
}

// How the pager reads: the reads in flight that its rings allow, 0 with pread readers by request,
// or -errno when io_uring was refused and pread readers took over. `peak` gets the most reads seen in flight.
int ml5_io(struct ml5_pager* p, uint32_t* peak) {
  if (peak) *peak = atomic_load(&p->peak);
  return p->rings ? p->rings * p->depth : -p->refused;
}
int ml5_buffered(struct ml5_pager* p) { return atomic_load(&p->use_buffered); }

// After the stream reaches a prompt a hit-only post may still be aging scores or posting guesses.
void ml5_drain(struct ml5_pager* p) {
  struct ml5_mailbox* m = p->mailbox;
  const uint32_t asked = atomic_load_explicit(word(&m->asked), memory_order_acquire);
  while (atomic_load_explicit(&p->served, memory_order_acquire) != asked) {
    if (p->closing) return;
  }
}

void ml5_wait(struct ml5_pager* p, int buffer) {
  pthread_mutex_lock(&p->lock);
  while (!atomic_load_explicit(&p->loaded[buffer], memory_order_acquire)) pthread_cond_wait(&p->done, &p->lock);
  pthread_mutex_unlock(&p->lock);
}

// Only routed misses, in file order. Called before ml5_plan changes residency.
int ml5_missing(const struct ml5_pager* p, int layer, const int64_t* uses, int32_t* experts) {
  const struct layer* l = &p->layer[layer];
  int n = 0;
  for (int e = 0; e < ML5_EXPERTS; ++e)
    if (uses[e] > 0 && l->slot_of[e] < 0) experts[n++] = e;
  return n;
}

// Two queues. Repeated decode hits enter the protected set. A broad scan
// contributes only the frequency above the uniform background, so seeing
// every expert 100 times has the same admission effect as seeing each once.
// Concentrated prompt traffic can still warm the unprotected slots.
int ml5_plan(struct ml5_pager* p, int layer, int tokens, const int64_t* uses, int32_t* experts, int32_t* slots, int32_t* evicted) {
  struct layer* l = &p->layer[layer];
  if (tokens <= 0) return 0;
  const double steps = fmin(PROMPT_STEPS, tokens / STEP_TOKENS), one = exp2(-1 / HALF_LIFE);
  const double credit = (1 - pow(one, steps)) / (1 - one);
  uint32_t fresh[ML5_EXPERTS / 32] = {0};
  int n = 0, used = 0, missed = 0;
  int64_t total = 0;
  for (int e = 0; e < ML5_EXPERTS; ++e) {
    used += uses[e] > 0, missed += uses[e] > 0 && l->slot_of[e] < 0;
    total += uses[e];
  }
  const int bulk = tokens >= 128;
  const int64_t background = bulk && used >= 3 * ML5_EXPERTS / 4 ? total / ML5_EXPERTS : 0;
  const int64_t minimum = background ? 2 * background + 1 : (bulk ? 2 : 1);
  pthread_mutex_lock(&p->scores);
  age(l, steps);
  for (int e = 0; e < ML5_EXPERTS; ++e) {
    if (bulk && l->decode[e] >= 1.5 * l->unit) fresh[e / 32] |= 1u << (e % 32);
    if (uses[e] < minimum) continue;
    if (background && l->score[e] == 0) {
      // One bounded prior only on first evidence of above-background
      // demand. Use the last rank of each tie. IDs carry no popularity.
      int rank = 0;
      for (int j = 0; j < ML5_EXPERTS; ++j) rank += uses[j] >= uses[e];
      l->score[e] = l->unit * p->prior[rank - 1];
    }
    l->score[e] += l->unit * credit * fmin(1, STEP_TOKENS * (uses[e] - background) / tokens);
  }
  pthread_mutex_unlock(&p->scores);
  const int protect_t2 = bulk && p->slru_enabled;
  while (slots) {  // DBO collects history but retains the entire resident set
    int best = -1;
    for (int e = 0; e < ML5_EXPERTS; ++e)
      if (uses[e] >= minimum && l->slot_of[e] < 0 && (best < 0 || l->score[e] > l->score[best])) best = e;
    const int slot = best < 0 ? -1 : slru_victim_slot(p, l, fresh, protect_t2);
    if (slot < 0) {
      if (best >= 0 && protect_t2)
        atomic_fetch_add_explicit(&p->slru_scan_bypasses, 1, memory_order_relaxed);
      break;
    }
    if (l->score[l->expert_in[slot]] >= l->score[best]) break;
    // Prefill promotions always enter Probationary (T1), never Protected (T2).
    evicted[n] = (int32_t)place(p, l, best, slot, ML5_SLRU_REF_BIT);
    experts[n] = best, slots[n++] = slot;
    fresh[best / 32] |= 1u << best % 32;
  }
  atomic_fetch_add(&p->uses[1], used);
  atomic_fetch_add(&p->misses[1], missed);
  return n;
}

// The scores as numbers of steps, to start the next run with. From any thread.
void ml5_scores(struct ml5_pager* p, int layer, double* score) {
  pthread_mutex_lock(&p->scores);
  for (int e = 0; e < ML5_EXPERTS; ++e) score[e] = p->layer[layer].score[e] / p->layer[layer].unit;
  pthread_mutex_unlock(&p->scores);
}

// Since the start: experts that decode steps asked for, those that were not resident, both for prompts, and bytes read.
void ml5_totals(struct ml5_pager* p, uint64_t* totals) {
  for (int i = 0; i < 2; ++i) totals[2 * i] = atomic_load(&p->uses[i]), totals[2 * i + 1] = atomic_load(&p->misses[i]);
  totals[4] = atomic_load(&p->bytes_read);
}

void ml5_close(struct ml5_pager* p) {
  pthread_mutex_lock(&p->lock);
  p->closing = 1;
  pthread_cond_broadcast(&p->work);
  pthread_cond_broadcast(&p->guessed);
  pthread_mutex_unlock(&p->lock);
  pthread_join(p->server, NULL);
  for (int i = 0; p->guesses && i < GUESS_READERS; ++i) pthread_join(p->guesser[i], NULL);
#ifdef ML5_URING
  for (int i = 0; i < p->rings; ++i) pthread_join(p->ring[i].thread, NULL);
  for (int i = 0; i < p->rings; ++i) ring_free(&p->ring[i]);
  free(p->ring);
#endif
  for (int i = 0; !p->rings && i < p->threads; ++i) pthread_join(p->reader[i], NULL);
#ifdef POSIX_FADV_DONTNEED
  if (p->fadv_started) {
    pthread_mutex_lock(&p->fadv_lock);
    p->fadv_closing = 1;
    pthread_cond_signal(&p->fadv_work);
    pthread_mutex_unlock(&p->fadv_lock);
    pthread_join(p->fadv_thread, NULL);
  }
  pthread_cond_destroy(&p->fadv_work);
  pthread_mutex_destroy(&p->fadv_lock);
#endif
  if (p->file >= 0) close(p->file);
  close(p->buffered);
  pthread_cond_destroy(&p->work);
  pthread_cond_destroy(&p->done);
  pthread_cond_destroy(&p->guessed);
  pthread_mutex_destroy(&p->lock);
  pthread_mutex_destroy(&p->scores);
  free(p->layer), free(p->job), free(p->loaded), free(p);
}

int ml5_mailbox_bytes(void) { return (int)sizeof(struct ml5_mailbox); }
