// Plays the GPU for the host reader (test_wave18.py): posts requests with guesses for the next one, and checks every
// byte of what arrives, twice, as the GPU copies it at some time before its next request. Built with -Dpread=drive.
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#undef pread
#include <unistd.h>

#include "ml5_pager.h"

struct ml5_pager;
struct ml5_pager* ml5_open(const char*, int, int, struct ml5_mailbox*, char*, uint64_t, int, int, int);
void ml5_add_layer(struct ml5_pager*, int, uint64_t, uint64_t, const double*, int32_t*);
void ml5_lend_lanes(struct ml5_pager*);
int ml5_prestage(struct ml5_pager*);
void ml5_prestage_stats(struct ml5_pager*, uint64_t*);
void ml5_read_batch(struct ml5_pager*, int, const int32_t*, int, int);
void ml5_wait(struct ml5_pager*, int);
void ml5_drain(struct ml5_pager*);
void ml5_close(struct ml5_pager*);

enum { LAYERS = 3, WORDS = ML5_EXPERTS / 32, BUFFERS = 144, RECORD = 3 * 4096 };  // three reads of a record

// The drive: `held` keeps the reads of one layer waiting, `slow` takes 5 ms for them, `reads` counts those of each layer.
static atomic_int held = -1, slow = -1, reads[LAYERS], uneven;
static void nap(long us) { nanosleep(&(struct timespec){0, us * 1000}, NULL); }
ssize_t drive(int file, void* to, size_t bytes, off_t offset) {
  const int layer = (int)(offset / (ML5_EXPERTS * (off_t)RECORD));
  atomic_fetch_add(&reads[layer], 1);
  while (atomic_load(&held) == layer) nap(50);
  if (atomic_load(&slow) == layer) nap(5000);
  if (atomic_load(&uneven) && offset / 4096 % 7 == 0) nap(300);
  return pread(file, to, bytes, offset);
}

static uint64_t content(int layer, int expert, int word) { return ((uint64_t)layer << 40 | (uint64_t)expert << 20 | word) * 0x9e3779b97f4a7c15u; }
static unsigned random_state = 18;
static unsigned any(unsigned below) { return (random_state = random_state * 1103515245u + 12345u) / 65536u % below; }

struct rank {
  struct ml5_pager* pager;
  struct ml5_mailbox* m;
  char* staging;
  uint32_t number;
  int layer;
};

static struct rank start(const char* path, int slots, int guesses) {
  struct rank r = {0};
  assert(!posix_memalign((void**)&r.m, 4096, sizeof *r.m) && !posix_memalign((void**)&r.staging, 4096, BUFFERS * RECORD));
  assert((r.pager = ml5_open(path, LAYERS, slots, r.m, r.staging, RECORD, 16, BUFFERS, 16)));
  ml5_lend_lanes(r.pager);
  if (guesses) assert(ml5_prestage(r.pager) == BUFFERS - ML5_FILLS);
  double score[ML5_EXPERTS] = {0};
  int32_t resident[ML5_EXPERTS];
  for (int l = 0; l < LAYERS; ++l) ml5_add_layer(r.pager, l, (uint64_t)l * ML5_EXPERTS * RECORD, RECORD, score, resident);
  return r;
}

static void stop(struct rank* r) {
  ml5_drain(r->pager);
  ml5_close(r->pager);
  free(r->m), free(r->staging);
}

static void check(const struct rank* r, int layer, int expert, uint32_t buffer) {
  const uint64_t* got = (const uint64_t*)(r->staging + (size_t)buffer * RECORD);
  for (int w = 0; w < RECORD / 8; ++w) assert(got[w] == content(layer, expert, w));
}

static void post(struct rank* r, int layer, const uint32_t* wanted, int guess_layer, const uint32_t* guessed) {
  for (uint32_t i = 0; r->number && i < r->m->count; ++i) check(r, r->layer, (int)r->m->fill[i].expert, r->m->fill[i].buffer);
  memcpy(r->m->wanted, wanted, sizeof r->m->wanted);
  if (guessed) memcpy(r->m->guessed, guessed, sizeof r->m->guessed);
  r->m->layer = (uint32_t)(r->layer = layer), r->m->guess_layer = guessed ? (uint32_t)guess_layer : ML5_NO_GUESS;
  atomic_store_explicit((_Atomic uint32_t*)&r->m->asked, ++r->number, memory_order_release);
}

static void receive(struct rank* r) {
  while (atomic_load_explicit((_Atomic uint32_t*)&r->m->answered, memory_order_acquire) != r->number) {}
  for (uint32_t i = 0; i < r->m->count; ++i) {
    while (atomic_load_explicit((_Atomic uint32_t*)&r->m->arrived[i], memory_order_acquire) != r->number) {}
    check(r, r->layer, (int)r->m->fill[i].expert, r->m->fill[i].buffer);
    atomic_store_explicit((_Atomic uint32_t*)&r->m->taken[i], r->number, memory_order_release);
  }
}

static void some(uint32_t* set, int count, unsigned among) {
  memset(set, 0, WORDS * sizeof *set);
  for (int i = 0; i < count; ++i) {
    const unsigned e = any(3) ? any(among) : any(ML5_EXPERTS);
    set[e / 32] |= 1u << e % 32;
  }
}

// Guesses of any quality, on an uneven drive: the same slots and victims as without, and each byte right.
static void same_slots(const char* path, int requests) {
  uint32_t set[2][WORDS], guessed[WORDS];
  struct rank with = start(path, 156, 1), without = start(path, 156, 0);
  atomic_store(&uneven, 1);
  some(set[0], 20, 200);
  for (int n = 0; n < requests; ++n) {
    const uint32_t* wanted = set[n % 2];
    some(set[(n + 1) % 2], 1 + (int)any(40), 200);
    some(guessed, (int)any(12), ML5_EXPERTS);  // wrong ones, beside three in four of the right ones, or none
    for (int w = 0; w < WORDS; ++w) guessed[w] |= any(4) ? set[(n + 1) % 2][w] : 0;
    post(&with, n % LAYERS, wanted, (n + 1) % LAYERS, n % 11 ? guessed : NULL);
    post(&without, n % LAYERS, wanted, 0, NULL);
    if (any(2)) nap(any(400));  // the mixer
    receive(&with), receive(&without);
    assert(with.m->count == without.m->count);
    for (uint32_t i = 0; i < with.m->count; ++i) {
      const struct ml5_fill *a = &with.m->fill[i], *b = &without.m->fill[i];
      assert(a->expert == b->expert && a->evicted == b->evicted && a->slot == b->slot && b->buffer < ML5_FILLS);
    }
  }
  uint64_t stats[4];
  ml5_prestage_stats(with.pager, stats);
  printf("%llu begun, %llu used, %llu complete\n", (unsigned long long)stats[0], (unsigned long long)stats[1], (unsigned long long)stats[2]);
  assert(stats[0] > stats[1] && stats[1] > stats[2] && stats[2] > 0);
  atomic_store(&uneven, 0);
  stop(&with), stop(&without);
}

static void settle(int layer, int count) {
  for (int i = 0; i < 100000 && atomic_load(&reads[layer]) < count; ++i) nap(100);
  assert(atomic_load(&reads[layer]) == count);
}

// While a request waits for the drive, no guess is read. One that was begun is finished for the request that wants it.
static void requests_first(const char* path) {
  uint32_t mine[WORDS] = {0}, next[WORDS] = {0}, none[WORDS] = {0};
  struct rank r = start(path, 156, 1);
  mine[511 / 32] = 1u << 31, next[500 / 32] = 1u << 500 % 32;  // neither is resident
  for (int l = 0; l < LAYERS; ++l) atomic_store(&reads[l], 0);
  atomic_store(&held, 0);
  post(&r, 0, mine, 1, next);
  settle(0, 3);
  nap(20000);
  assert(!atomic_load(&reads[1]));
  atomic_store(&held, 1);
  receive(&r);
  settle(1, 3);  // begun, and stuck
  post(&r, 1, next, 2, none);
  while (atomic_load_explicit((_Atomic uint32_t*)&r.m->answered, memory_order_acquire) != r.number) {}
  assert(r.m->count == 1 && r.m->fill[0].buffer >= ML5_FILLS);
  assert(atomic_load_explicit((_Atomic uint32_t*)&r.m->arrived[0], memory_order_acquire) != r.number);
  atomic_store(&held, -1);
  receive(&r);
  settle(1, 3);  // not once more
  stop(&r);
}

// A prompt's lane covers the second bank: nothing guessed may land in it afterwards, however late the drive is.
static void prompt_after_guesses(const char* path) {
  uint32_t hits[WORDS] = {1}, guessed[WORDS];
  struct rank r = start(path, 156, 1);
  int32_t lane[64];
  atomic_store(&slow, 1);
  for (int n = 0; n < 20; ++n) {
    memset(guessed, 0xff, sizeof guessed);
    post(&r, 0, hits, 1, guessed);
    receive(&r);
    nap(any(300));
    for (int i = 0; i < 64; ++i) lane[i] = 200 + 2 * i + n;
    ml5_drain(r.pager);
    ml5_read_batch(r.pager, 2, lane, 64, 80);
    ml5_wait(r.pager, 80);
    for (int again = 0; again < 2; ++again, nap(10000))
      for (int i = 0; i < 64; ++i) check(&r, 2, lane[i], 80 + (uint32_t)i);
  }
  atomic_store(&slow, -1);
  stop(&r);
}

// Nothing is ever right: the drive is left alone but for a trial now and then.
static void useless_guesses(const char* path) {
  uint32_t hits[WORDS] = {1}, guessed[WORDS];
  struct rank r = start(path, 156, 1);
  uint64_t stats[4], first = 0;
  memset(guessed, 0xff, sizeof guessed);
  for (int n = 0; n < 3000; ++n) {
    post(&r, 0, hits, 1, guessed);
    receive(&r);
    ml5_prestage_stats(r.pager, stats);
    if (!stats[3]) nap(200);
    else if (!first) first = stats[0];
  }
  printf("%llu begun of 72000, %llu before the first pause\n", (unsigned long long)stats[0], (unsigned long long)first);
  assert(!stats[1] && first >= 64 && first <= 64 + 24 && stats[0] >= 2 * 64 && stats[0] <= 3 * (64 + 24));
  stop(&r);
}

int main(int argc, char** argv) {
  assert(argc == 3);
  FILE* store = fopen(argv[1], "wb");
  for (int l = 0; l < LAYERS; ++l)
    for (int e = 0; e < ML5_EXPERTS; ++e)
      for (int w = 0; w < RECORD / 8; ++w) {
        const uint64_t v = content(l, e, w);
        assert(fwrite(&v, 8, 1, store) == 1);
      }
  assert(!fclose(store));
  same_slots(argv[1], atoi(argv[2]));
  requests_first(argv[1]);
  prompt_after_guesses(argv[1]);
  useless_guesses(argv[1]);
  return 0;
}
