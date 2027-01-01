// SPDX-License-Identifier: Apache-2.0
// Reads the experts that the next MoE layer will probably ask for, before it does.
//
// The GPU guesses that layer's routes from the residual streams at the start of the block before it,
// and posts them beside its own request. What is missing of them goes to a second bank of staging
// buffers, which decode steps leave alone, from readers of its own that only touch the drive while
// no request waits for it. The next request takes the buffers that were guessed right: with nothing
// left to read, or only the rest of the pieces, which then have the priority of any request. The
// others are dropped. Slots, victims and scores follow from requests alone, so a guess can change
// when bytes arrive, but not what is computed, nor the tables on which every rank must agree.
#pragma once

#define GUESS_TRIAL 64      // guessed records after which their use is judged
#define GUESS_WORTH 4       // one in so many has to be used [E]: a wasted one costs a request 0.1-0.2 ms, a right one saves 0.5
#define GUESS_PAUSE 1024    // requests without guesses before the next trial, some 30 steps

static struct piece guess_piece(struct ml5_pager* p, int i, uint32_t number) {
  struct job* job = &p->job[ML5_FILLS + i];
  const uint64_t at = (uint64_t)number * PIECE_BYTES, left = p->layer[p->guess_layer].bytes - at;
  return (struct piece){p->staging + (ML5_FILLS + i) * p->stride + at, job->offset + at,
                        left < PIECE_BYTES ? (uint32_t)left : PIECE_BYTES, job};
}

static void* read_guesses(void* arg) {
  struct ml5_pager* p = arg;
  pthread_mutex_lock(&p->lock);
  while (!p->closing) {
    int i = 0;
    while (i < p->guesses && p->guess[i].next == p->guess[i].pieces) ++i;
    if (i == p->guesses) {
      pthread_cond_wait(&p->guessed, &p->lock);
      continue;
    }
    if (p->head != p->tail || (int)atomic_load(&p->flying) > p->guessing) {  // requests first
      pthread_mutex_unlock(&p->lock);
      pause_ns(20000);
      pthread_mutex_lock(&p->lock);
      continue;
    }
    const struct piece piece = guess_piece(p, i, p->guess[i].next++);
    ++p->guessing;
    note_flying(p, 1);
    pthread_mutex_unlock(&p->lock);
    read_piece(p, &piece);
    finish_piece(p, &piece);
    pthread_mutex_lock(&p->lock);
    --p->guessing;
  }
  pthread_mutex_unlock(&p->lock);
  return NULL;
}

// Under the lock, like take_guess. What is being read into the buffer now still has to end.
static void drop_guess(struct ml5_pager* p, int i) {
  struct guess* g = &p->guess[i];
  if (g->expert < 0) return;
  p->guess_begun += g->next > 0;
  atomic_fetch_add_explicit(&p->guess_stats[0], g->next > 0, memory_order_relaxed);
  atomic_fetch_sub_explicit(&p->job[ML5_FILLS + i].left, g->pieces - g->next, memory_order_acq_rel);
  g->expert = -1, g->next = g->pieces;
}

// The buffer that holds `expert`, or will: `ready` gets `number` then. Or -1.
static int take_guess(struct ml5_pager* p, int layer, int expert, _Atomic uint32_t* ready, uint32_t number) {
  for (int i = 0; i < p->guesses && layer == p->guess_layer; ++i) {
    struct guess* g = &p->guess[i];
    if (g->expert != expert) continue;
    struct job* job = &p->job[ML5_FILLS + i];
    const uint32_t rest = g->pieces - g->next;
    p->guess_begun += g->next > 0, p->guess_used += g->next > 0;
    atomic_fetch_add_explicit(&p->guess_stats[0], g->next > 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->guess_stats[1], g->next > 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->guess_stats[2], atomic_load_explicit(&job->left, memory_order_relaxed) == 1, memory_order_relaxed);
    job->ready = ready, job->number = number;
    for (; g->next < g->pieces; ++g->next) p->queue[p->tail++ % QUEUE] = guess_piece(p, i, g->next);
    atomic_fetch_add_explicit(&p->queued, rest, memory_order_relaxed);
    g->expert = -1, g->taken = number;
    // This reference kept the job open until somebody wanted it.
    if (atomic_fetch_sub_explicit(&job->left, 1, memory_order_acq_rel) == 1) publish(ready, number);
    return ML5_FILLS + i;
  }
  return -1;
}

// What request `number` guesses for the next one, from a stack snapshot taken before m->answered.
// Rank missing candidates by descending heat score (tie-break: lower expert ID) so C4 truncation
// (>24 missing guesses) and NVMe reader order both prioritize the highest-probability experts first.
static void guess_from(struct ml5_pager* p, uint32_t guess_layer, const uint32_t* guessed, uint32_t number) {
  if (!p->guesses || guess_layer >= (uint32_t)p->layers) return;
  if (p->guess_pause) {
    --p->guess_pause;
    atomic_store_explicit(&p->guess_stats[3], 1, memory_order_relaxed);
    return;
  }
  const struct layer* l = &p->layer[guess_layer];
  int32_t cands[ML5_EXPERTS];
  int ncands = 0;
  for (int w = 0; w < ML5_EXPERTS / 32; ++w) {
    for (uint32_t bits = guessed[w]; bits; bits &= bits - 1) {
      const int e = w * 32 + __builtin_ctz(bits);
      if (l->slot_of[e] < 0) cands[ncands++] = e;
    }
  }
  if (ncands > 1) {
    double sc[ML5_EXPERTS];
    // Never nest p->scores inside p->lock: snapshot scores first under p->scores alone.
    pthread_mutex_lock(&p->scores);
    for (int k = 0; k < ncands; ++k) sc[k] = l->score[cands[k]];
    pthread_mutex_unlock(&p->scores);
    const int limit = ncands < p->guesses ? ncands : p->guesses;
    for (int a = 0; a < limit; ++a) {
      int best = a;
      for (int b = a + 1; b < ncands; ++b) {
        if (sc[b] > sc[best] || (sc[b] == sc[best] && cands[b] < cands[best])) best = b;
      }
      if (best != a) {
        const int32_t te = cands[a];
        cands[a] = cands[best], cands[best] = te;
        const double ts = sc[a];
        sc[a] = sc[best], sc[best] = ts;
      }
    }
    ncands = limit;
  }
  pthread_mutex_lock(&p->lock);
  if (p->guess_begun >= GUESS_TRIAL) {
    if (p->guess_used * GUESS_WORTH < p->guess_begun) p->guess_pause = GUESS_PAUSE;
    p->guess_begun = p->guess_used = 0;
  }
  atomic_store_explicit(&p->guess_stats[3], p->guess_pause > 0, memory_order_relaxed);
  if (p->guess_pause) {
    --p->guess_pause;
    pthread_mutex_unlock(&p->lock);
    return;
  }
  p->guess_layer = (int)guess_layer;
  int i = 0;
  for (int k = 0; k < ncands; ++k) {
    const int e = cands[k];
    // The GPU may still be copying what this request took. One that was dropped may still be read.
    while (i < p->guesses && (p->guess[i].taken == number || atomic_load_explicit(&p->job[ML5_FILLS + i].left, memory_order_acquire) > 1)) ++i;
    if (i == p->guesses) break;
    struct job* job = &p->job[ML5_FILLS + i];
    job->notify = 0, job->bytes = 0, job->offset = l->offset + e * l->bytes;
    p->guess[i].expert = e, p->guess[i].next = 0;
    p->guess[i].pieces = (uint32_t)((l->bytes + PIECE_BYTES - 1) / PIECE_BYTES);
    atomic_store_explicit(&job->left, p->guess[i++].pieces + 1, memory_order_relaxed);
  }
  if (i) pthread_cond_broadcast(&p->guessed);
  pthread_mutex_unlock(&p->lock);
}

void ml5_drain(struct ml5_pager* p);

// A prompt's second lane covers these buffers. No request can guess before its first decode step.
static void end_guesses(struct ml5_pager* p) {
  ml5_drain(p);
  pthread_mutex_lock(&p->lock);
  for (int i = 0; i < p->guesses; ++i) drop_guess(p, i);
  while (p->guessing) {
    pthread_mutex_unlock(&p->lock);
    pause_ns(20000);
    pthread_mutex_lock(&p->lock);
  }
  pthread_mutex_unlock(&p->lock);
}

// Once, before the first request, and only when steps and prompts share one bank (ml5_lend_lanes).
// Returns how many records can be read early, 0 if decode steps need every buffer.
int ml5_prestage(struct ml5_pager* p) {
  if (p->buffers <= ML5_FILLS || atomic_load(&p->decode_buffers) != ML5_FILLS) return 0;
  p->guesses = p->buffers - ML5_FILLS < GUESSES ? p->buffers - ML5_FILLS : GUESSES;
  for (int i = 0; i < p->guesses; ++i) p->guess[i].expert = -1;
  for (int i = 0; i < GUESS_READERS; ++i)
    if (pthread_create(&p->guesser[i], NULL, read_guesses, p)) abort();
  return p->guesses;
}

// Guessed records on which reading began, those that a request then used, those that were complete by then,
// and whether guesses rest because too few were right.
void ml5_prestage_stats(struct ml5_pager* p, uint64_t* stats) {
  for (int i = 0; i < 4; ++i) stats[i] = atomic_load_explicit(&p->guess_stats[i], memory_order_relaxed);
}
