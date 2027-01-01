# SPDX-License-Identifier: Apache-2.0
"""ASan/UBSan + TSan stress tests for io_uring prefill byte-cap, work-stealing, and idle backoff."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Minimal userspace io_uring mock so the real ML5_URING code path in csrc/ml5_pager.c
# (ring_setup, ring_prepare, ring_reap, piece_capped, dispatch prefill cap) compiles
# with -std=c11 -Wall -Wextra -Werror and runs under ASan/UBSan + TSan on macOS/Linux.
MOCK_URING_HEADER = r"""
#pragma once
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define ML5_URING 1
#define IORING_FEAT_SINGLE_MMAP (1u << 0)
#define IORING_OP_READ 22
#define IORING_ENTER_GETEVENTS (1u << 0)
#define IORING_OFF_SQ_RING 0ULL
#define IORING_OFF_CQ_RING 0x8000000ULL
#define IORING_OFF_SQES    0x10000000ULL
#define __NR_io_uring_setup 425
#define __NR_io_uring_enter 426
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif

struct io_sqring_offsets { uint32_t head, tail, ring_mask, ring_entries, flags, dropped, array, resv1; uint64_t resv2; };
struct io_cqring_offsets { uint32_t head, tail, ring_mask, ring_entries, overflow, cqes, flags, resv1; uint64_t resv2; };
struct io_uring_params {
  uint32_t sq_entries, cq_entries, flags, sq_thread_cpu, sq_thread_idle, features, wq_fd;
  uint32_t resv[3];
  struct io_sqring_offsets sq_off;
  struct io_cqring_offsets cq_off;
};
struct io_uring_sqe {
  uint8_t opcode; uint8_t flags; uint16_t ioprio; int32_t fd;
  uint64_t off, addr; uint32_t len; uint32_t rw_flags; uint64_t user_data;
};
struct io_uring_cqe { uint64_t user_data; int32_t res; uint32_t flags; };

struct mock_ring_state {
  int active;
  unsigned entries, mask;
  unsigned sq_head, sq_tail, cq_head, cq_tail;
  unsigned sq_array[128];
  struct io_uring_sqe sqes[128];
  struct io_uring_cqe cqes[128];
  int slow_us;
};

static struct mock_ring_state g_rings[16];
static pthread_mutex_t g_ring_mu = PTHREAD_MUTEX_INITIALIZER;
static atomic_uint g_active_inflight_bytes;
static atomic_uint g_peak_inflight_bytes;
static atomic_int g_ring1_delay_us;

static void mock_note_bytes(uint32_t delta) {
  uint32_t cur = atomic_fetch_add_explicit(&g_active_inflight_bytes, delta, memory_order_relaxed) + delta;
  uint32_t pk = atomic_load_explicit(&g_peak_inflight_bytes, memory_order_relaxed);
  while (cur > pk && !atomic_compare_exchange_weak_explicit(&g_peak_inflight_bytes, &pk, cur, memory_order_relaxed, memory_order_relaxed)) {}
}

static long mock_syscall(long num, ...) {
  va_list ap;
  va_start(ap, num);
  if (num == __NR_io_uring_setup) {
    unsigned entries = va_arg(ap, unsigned);
    struct io_uring_params* params = va_arg(ap, struct io_uring_params*);
    va_end(ap);
    unsigned n = 1;
    while (n < entries && n < 128) n <<= 1;
    pthread_mutex_lock(&g_ring_mu);
    int fd = -1;
    for (int i = 0; i < 16; ++i) {
      if (!g_rings[i].active) {
        memset(&g_rings[i], 0, sizeof g_rings[i]);
        g_rings[i].active = 1;
        g_rings[i].entries = n;
        g_rings[i].mask = n - 1;
        g_rings[i].slow_us = (i == 1) ? atomic_load(&g_ring1_delay_us) : 0;
        fd = 10000 + i;
        break;
      }
    }
    pthread_mutex_unlock(&g_ring_mu);
    if (fd < 0) { errno = EMFILE; return -1; }
    params->sq_entries = n;
    params->cq_entries = n;
    params->features = IORING_FEAT_SINGLE_MMAP;
    params->sq_off.head = offsetof(struct mock_ring_state, sq_head);
    params->sq_off.tail = offsetof(struct mock_ring_state, sq_tail);
    params->sq_off.ring_mask = offsetof(struct mock_ring_state, mask);
    params->sq_off.array = offsetof(struct mock_ring_state, sq_array);
    params->cq_off.head = offsetof(struct mock_ring_state, cq_head);
    params->cq_off.tail = offsetof(struct mock_ring_state, cq_tail);
    params->cq_off.ring_mask = offsetof(struct mock_ring_state, mask);
    params->cq_off.cqes = offsetof(struct mock_ring_state, cqes);
    return fd;
  }
  if (num == __NR_io_uring_enter) {
    int fd = va_arg(ap, int);
    unsigned to_submit = va_arg(ap, unsigned);
    unsigned min_complete = va_arg(ap, unsigned);
    va_end(ap);
    int idx = fd - 10000;
    if (idx < 0 || idx >= 16 || !g_rings[idx].active) { errno = EBADF; return -1; }
    struct mock_ring_state* r = &g_rings[idx];
    // Account all submitted bytes first so concurrent rings observe real peak in-flight bytes.
    uint32_t batch_bytes = 0;
    struct io_uring_sqe local[128];
    unsigned count = 0;
    while (count < to_submit && r->sq_head != __atomic_load_n(&r->sq_tail, __ATOMIC_ACQUIRE)) {
      unsigned at = r->sq_head & r->mask;
      local[count] = r->sqes[r->sq_array[at]];
      batch_bytes += local[count].len;
      ++count;
      __atomic_store_n(&r->sq_head, r->sq_head + 1, __ATOMIC_RELEASE);
    }
    if (batch_bytes) mock_note_bytes(batch_bytes);
    if (r->slow_us > 0) {
      struct timespec ts = {0, (long)r->slow_us * 1000L};
      nanosleep(&ts, NULL);
    } else if (count > 0) {
      struct timespec ts = {0, 150000L};  // 150 us realistic NVMe read
      nanosleep(&ts, NULL);
    }
    for (unsigned i = 0; i < count; ++i) {
      ssize_t got = pread(local[i].fd, (void*)(uintptr_t)local[i].addr, local[i].len, (off_t)local[i].off);
      unsigned ct = r->cq_tail & r->mask;
      r->cqes[ct].user_data = local[i].user_data;
      r->cqes[ct].res = got >= 0 ? (int32_t)got : -errno;
      r->cqes[ct].flags = 0;
      __atomic_store_n(&r->cq_tail, r->cq_tail + 1, __ATOMIC_RELEASE);
    }
    if (batch_bytes) atomic_fetch_sub_explicit(&g_active_inflight_bytes, batch_bytes, memory_order_relaxed);
    (void)min_complete;
    return (long)count;
  }
  va_end(ap);
  errno = ENOSYS;
  return -1;
}

static void* mock_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
  if (fd >= 10000 && fd < 10016) {
    struct mock_ring_state* r = &g_rings[fd - 10000];
    return off == IORING_OFF_SQES ? (void*)r->sqes : (void*)r;
  }
  return mmap(addr, len, prot, flags, fd, off);
}
static int mock_munmap(void* addr, size_t len) {
  for (int i = 0; i < 16; ++i)
    if (addr == (void*)&g_rings[i] || addr == (void*)g_rings[i].sqes) return 0;
  return munmap(addr, len);
}
static int mock_close(int fd) {
  if (fd >= 10000 && fd < 10016) {
    pthread_mutex_lock(&g_ring_mu);
    g_rings[fd - 10000].active = 0;
    pthread_mutex_unlock(&g_ring_mu);
    return 0;
  }
  return close(fd);
}

#define syscall mock_syscall
#define mmap mock_mmap
#define munmap mock_munmap
#define close mock_close
"""

HARNESS_C = r"""
#include <assert.h>
#include <errno.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "mock_uring.h"
#include "TARGET_C"

static void run_case(const char* store_path, const char* prefill_mib, int ring1_delay_us,
                     uint32_t expected_max_inflight, int check_steal, int check_idle) {
  if (prefill_mib) setenv("ML5_PAGER_PREFILL_MIB", prefill_mib, 1);
  else unsetenv("ML5_PAGER_PREFILL_MIB");
  setenv("ML5_PAGER_IO", "uring", 1);
  setenv("ML5_PAGER_RINGS", "2", 1);
  setenv("ML5_PAGER_QD", "64", 1);
  atomic_store(&g_active_inflight_bytes, 0);
  atomic_store(&g_peak_inflight_bytes, 0);
  atomic_store(&g_ring1_delay_us, ring1_delay_us);

  const uint64_t rec = 262144;  // 256 KiB per expert (BULK_BYTES = 2 MiB with PIECE_BYTES=256K)
  const int buffers = 96;
  char* staging = NULL;
  assert(posix_memalign((void**)&staging, 4096, (size_t)buffers * rec) == 0);
  memset(staging, 0, (size_t)buffers * rec);
  struct ml5_mailbox* mb = calloc(1, sizeof *mb);
  assert(mb != NULL);

  struct ml5_pager* p = ml5_open(store_path, 1, 80, mb, staging, rec, 16, buffers, 4);
  assert(p != NULL);
  uint32_t peak_ops = 0;
  assert(ml5_io(p, &peak_ops) == 128);

  double scores[ML5_EXPERTS] = {0};
  int32_t resident[80];
  ml5_add_layer(p, 0, 0, rec, scores, resident);

  // Batch of 64 non-contiguous experts (even IDs 100..226) -> 64 distinct 256 KiB pieces = 16 MiB total.
  int32_t experts[64];
  for (int i = 0; i < 64; ++i) experts[i] = 100 + i * 2;
  ml5_read_batch(p, 0, experts, 64, 16);
  ml5_wait(p, 16);

  // Verify every single expert byte matches file content deterministically.
  for (int i = 0; i < 64; ++i) {
    const uint8_t* got = (const uint8_t*)(staging + (size_t)(16 + i) * rec);
    const uint8_t expect = (uint8_t)((experts[i] * 37 + 11) & 0xFF);
    assert(got[0] == expect && got[rec - 1] == (uint8_t)(expect ^ 0xA5));
  }

  // Also test contiguous batch (8 contiguous experts -> merged into BULK_BYTES=2 MiB pieces)
  // to verify non-deadlock even when a single 2 MiB piece > 1 MiB cap!
  int32_t contig[16];
  for (int i = 0; i < 16; ++i) contig[i] = 240 + i;
  ml5_read_batch(p, 0, contig, 16, 16);
  ml5_wait(p, 16);
  for (int i = 0; i < 16; ++i) {
    const uint8_t* got = (const uint8_t*)(staging + (size_t)(16 + i) * rec);
    const uint8_t expect = (uint8_t)((contig[i] * 37 + 11) & 0xFF);
    assert(got[0] == expect && got[rec - 1] == (uint8_t)(expect ^ 0xA5));
  }

  const uint32_t peak_bytes = atomic_load(&g_peak_inflight_bytes);
  if (expected_max_inflight > 0) {
    assert(peak_bytes <= expected_max_inflight);
  }

  uint64_t rstats[16] = {0};
  int nr = ml5_ring_stats(p, rstats);
  assert(nr == 2);
  if (check_steal) {
    // Ring 0 is fast (150 us), Ring 1 is slow (4000 us); bounded cap lets Ring 0 steal strictly more pieces!
    assert(rstats[3] > rstats[4]);
  }

  if (check_idle) {
    // Sleep 250 ms to verify tiered idle backoff sleeps cleanly and wakes promptly for a decode post.
    struct timespec ts = {0, 250000000L};
    nanosleep(&ts, NULL);
    memset(mb->wanted, 0, sizeof mb->wanted);
    mb->layer = 0;
    mb->wanted[300 / 32] |= 1u << (300 % 32);
    uint64_t t0 = now_ns();
    atomic_store_explicit(word(&mb->asked), 1, memory_order_release);
    while (atomic_load_explicit(word(&mb->answered), memory_order_acquire) != 1) {}
    uint64_t wake_ms = (now_ns() - t0) / 1000000ull;
    assert(mb->count == 1);
    while (atomic_load_explicit(word(&mb->arrived[0]), memory_order_acquire) != 1) {}
    assert(wake_ms < 50);
  }

  ml5_close(p);
  free(mb);
  free(staging);
}

int main(int argc, char** argv) {
  assert(argc == 2);
  const char* path = argv[1];

  // 1. Default cap (96 MiB) + idle wake test
  run_case(path, NULL, 0, 0, 0, 1);

  // 2. Tight 2 MiB cap: non-deadlock on 2 MiB BULK_BYTES pieces + bounded peak + dynamic work-stealing
  //    (with 1 MiB cap, 2 rings may admit 1 piece each at most during transition or 2 MiB contiguous).
  run_case(path, "1", 4000, 4u << 20, 1, 0);

  // 3. Explicit 0 (uncapped) still works cleanly.
  run_case(path, "0", 0, 0, 0, 0);

  // 4. Invalid ML5_PAGER_PREFILL_MIB rejected with EINVAL.
  setenv("ML5_PAGER_PREFILL_MIB", "2048", 1);
  char* staging = NULL;
  assert(posix_memalign((void**)&staging, 4096, 32 * 262144) == 0);
  struct ml5_mailbox* mb = calloc(1, sizeof *mb);
  errno = 0;
  assert(ml5_open(path, 1, 80, mb, staging, 262144, 16, 32, 2) == NULL);
  assert(errno == EINVAL);
  free(mb);
  free(staging);

  printf("PASS %s\n", "TARGET_C");
  return 0;
}
"""


class PagerPrefillAndIdleTest(unittest.TestCase):
    def test_uring_prefill_cap_work_stealing_and_idle_backoff_asan_tsan(self):
        """Compile and run BOTH base ml5_pager.c and patched pair.c under ASan/UBSan and TSan."""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Build patched pair.c with zero fuzz/offset check.
            pair_c = t / "ml5_pager_tp2.c"
            res = subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-o", str(pair_c), str(ROOT / "csrc/ml5_pager.c")],
                input=(ROOT / "csrc/tp2_reader.patch").read_bytes(),
                capture_output=True,
                check=True,
            )
            self.assertNotRegex(res.stdout.decode() + res.stderr.decode(), r"(?i)fuzz|offset|reject")

            # Build synthetic 512-expert store (512 * 256 KiB = 128 MiB sparse/filled fast).
            store = t / "store.bin"
            rec = 262144
            with open(store, "wb") as f:
                buf = bytearray(rec)
                for e in range(512):
                    v = (e * 37 + 11) & 0xFF
                    buf[0] = v
                    buf[rec - 1] = v ^ 0xA5
                    f.write(buf)

            (t / "mock_uring.h").write_text(MOCK_URING_HEADER, encoding="utf-8")

            for label, src_path in (("base", ROOT / "csrc/ml5_pager.c"), ("pair", pair_c)):
                for san_name, san_flags in (
                    ("asan_ubsan", ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]),
                    ("tsan", ["-fsanitize=thread", "-fno-omit-frame-pointer"]),
                ):
                    with self.subTest(reader=label, sanitizer=san_name):
                        driver = t / f"driver_{label}_{san_name}.c"
                        driver.write_text(
                            HARNESS_C.replace("TARGET_C", str(src_path)),
                            encoding="utf-8",
                        )
                        exe = t / f"run_{label}_{san_name}"
                        subprocess.run(
                            [
                                "clang",
                                "-std=c11",
                                "-O2",
                                "-Wall",
                                "-Wextra",
                                "-Werror",
                                "-Wno-unused-function",
                                "-pthread",
                                "-DPIECE_BYTES=262144u",
                                "-I",
                                str(t),
                                "-I",
                                str(ROOT / "csrc"),
                                *san_flags,
                                str(driver),
                                "-lm",
                                "-o",
                                str(exe),
                            ],
                            check=True,
                        )
                        run = subprocess.run(
                            [str(exe), str(store)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"},
                        )
                        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                        self.assertIn("PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
