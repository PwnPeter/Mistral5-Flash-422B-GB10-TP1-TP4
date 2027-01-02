# SPDX-License-Identifier: Apache-2.0 AND MIT
"""ML5 adaptation of NemoChonk-Engine's nc_fused_multi.h, GDP conv ring, and
rename-aware suffix drafting adapted from jesdga95/basalt
(commits b964be0f90..450076d75e).

RenameSuffixTracker is adapted from jesdga95/basalt under the MIT License:

    MIT License

    Copyright (c) 2026 Jesús Gulfo

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from __future__ import annotations

import os
from array import array
from dataclasses import dataclass

DRAFT_MAX_K = 6
GDP_RING_SLOTS = 8
assert GDP_RING_SLOTS >= DRAFT_MAX_K + 1
COPY_SUFFIX = int(os.getenv("VLLM_ML5_COPY_SUFFIX", "1"))
COPY_RENAME = int(os.getenv("VLLM_ML5_COPY_RENAME", "1"))
MAX_ROWS = min(32, int(os.getenv("ML5_PAGER_STEP_TOKENS", "32")))

# Rename-aware suffix tracker constants (exact basalt 5-commit parity).
K_RENAMES = 8
K_RENAME_LEN = 8
K_RESYNC = 3
_LONG_ORDER = 6
_SLOT_DEPTH = 4
_DEFAULT_RENAME_LOCK_MATCH = 3
_DEFAULT_RENAME_PROPOSE_MATCH = 3
_MAX_INDEX_TOKENS = 16384


def _never_fill(dtype) -> float:
    """Finite background logit for point-mass draft distributions, safe for FP16/BF16/FP32."""
    import torch

    if dtype == torch.float16:
        return -65504.0
    return -float(1 << 20)


@dataclass
class DeepCopyPromoLane:
    used_k: int
    copy_k: int
    match_len: int
    kv_headroom: int
    tool_or_close: bool = False


def multi_r_cap(B: int) -> int:
    return max(0, min(32, B * (7 if B <= 3 else 5)))


def deep_copy_promotion_target(B: int, match_len: int, copy_k: int, kv_headroom: int) -> int:
    k = min(copy_k, DRAFT_MAX_K, kv_headroom)
    return k if 1 <= B <= 6 and match_len >= 6 and k >= 4 else 0


def plan_deep_copy_promotions(lanes: list[DeepCopyPromoLane], planned_rcap: int, max_packed_rows: int) -> int:
    """Promote in place, strongest match first. Ties keep scheduler order."""
    active = [lane for lane in lanes if not lane.tool_or_close]
    copies = [lane for lane in active if lane.used_k > 0 and lane.copy_k > 0]
    rows = len(lanes) + sum(lane.used_k for lane in active)
    cap = min(max_packed_rows, 32)
    if len(copies) != len(active):
        cap = min(cap, planned_rcap)
    for lane in sorted(copies, key=lambda lane: -lane.match_len):
        target = deep_copy_promotion_target(len(lanes), lane.match_len, lane.copy_k, lane.kv_headroom)
        extra = target - lane.used_k
        if extra > 0 and rows + extra <= cap:
            lane.used_k = target
            rows += extra
    return rows


def _suffix(tokens, minimum):
    """Longest, then most recent, aligned int32 match, capped like ml5_copy_suffix."""
    if len(tokens) <= minimum or minimum > 32:
        return 0, 0
    data = tokens.tobytes() if isinstance(tokens, array) else array("i", tokens).tobytes()
    length, period, stop = minimum, 0, len(data) - 4
    while length <= 32:
        at = data.rfind(data[-4 * length:], 0, stop)
        if at < 0:
            break
        if at % 4:
            stop = at + 4 * length - 1
            continue
        period = len(tokens) - at // 4 - length
        while length < 32 and length + period < len(tokens) and tokens[-1 - length] == tokens[-1 - length - period]:
            length += 1
        length += 1
        stop = len(data) - 4
    return (length - 1, period) if period else (0, 0)


# --- Rename-aware CopySuffix tracker (MIT port of jesdga95/basalt b964be0f90..450076d75e) ---


@dataclass
class _Cursor:
    next: int = 0
    match: int = 0
    rename: int = -1
    written: int = 0
    crossed_rename: bool = False

    def copy(self) -> _Cursor:
        return _Cursor(self.next, self.match, self.rename, self.written, self.crossed_rename)

    def reset(self) -> None:
        self.next = 0
        self.match = 0
        self.rename = -1
        self.written = 0
        self.crossed_rename = False


@dataclass
class _Rename:
    from_tokens: tuple[int, ...] = ()
    to_tokens: tuple[int, ...] = ()


class _Renames:
    __slots__ = ("kept", "evict", "prompt", "source", "reply")

    def __init__(self, prompt: int = 0) -> None:
        self.kept: list[_Rename] = [_Rename() for _ in range(K_RENAMES)]
        self.evict: int = 0
        self.prompt: int = prompt
        self.source: int = 0
        self.reply: int = 0

    def copy(self) -> _Renames:
        out = _Renames(self.prompt)
        out.kept = [_Rename(x.from_tokens, x.to_tokens) for x in self.kept]
        out.evict = self.evict
        out.source = self.source
        out.reply = self.reply
        return out


class RenameSuffixTracker:
    """Per-request rename-aware suffix drafter (MIT port of jesdga95/basalt).

    Learns up to ``K_RENAMES`` (8) token-sequence renames (each side ``<= 8`` tokens)
    when a reply breaks away from a prompt copy and resyncs for ``K_RESYNC`` (3)
    tokens. Only sources strictly inside the prompt can have renames; when multiple
    old names share a prefix, the longest match wins; when a reply keeps the old
    name, the rename is forgotten and the copy continues seamlessly.

    Cursor acquisition runs identically per reply token inside ``_append_one`` and
    ``propose_after`` so state evolution is strictly invariant to speculative
    commit grouping and lookahead matches committed replay bit-for-bit.
    """

    def __init__(
        self,
        min_match: int = _DEFAULT_RENAME_LOCK_MATCH,
        max_match: int = 64,
        max_index_tokens: int = _MAX_INDEX_TOKENS,
        *,
        max_prompt_index: int | None = None,
    ) -> None:
        self.min_match = max(3, int(min_match))
        self.max_match = max(self.min_match, int(max_match))
        limit = max_index_tokens if max_prompt_index is None else max_prompt_index
        self.max_index_tokens = max(16, int(limit))
        self.hist: list[int] = []
        self._tri: dict[tuple[int, int, int], list[int]] = {}
        self._long: dict[tuple[int, ...], list[int]] = {}
        self.cursor = _Cursor()
        self.renames = _Renames(0)
        self.last_match: int = 0
        self._orig_prompt_len: int = 0
        self._base_offset: int = 0
        self._total_seen: int = 0
        self._source_ref = None
        self._prompt_sig: int = 0

    @property
    def size(self) -> int:
        return len(self.hist)

    @property
    def active_renames(self) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
        return [(x.from_tokens, x.to_tokens) for x in self.renames.kept if x.from_tokens]

    @property
    def break_open(self) -> bool:
        return self.renames.source != 0

    def sync_committed(self, tokens, prompt_len: int | None = None) -> None:
        """Incrementally synchronize committed history, resetting on prompt change or shrink."""
        self.sync_prefix(tokens, prompt_len, extend=bool(self._total_seen or self.hist))

    def reset(self) -> None:
        self.hist.clear()
        self._tri.clear()
        self._long.clear()
        self.cursor = _Cursor()
        self.renames = _Renames(0)
        self.last_match = 0
        self._orig_prompt_len = 0
        self._base_offset = 0
        self._total_seen = 0
        self._source_ref = None
        self._prompt_sig = 0

    @staticmethod
    def _prefix_signature(tokens, start: int, stop: int) -> int:
        """Fast authoritative prefix digest over ``tokens[start:stop]``."""
        if stop <= start:
            return 0
        return hash(tuple(tokens[start:stop]))

    def sync_prefix(self, tokens, prompt_len: int | None = None, *, extend: bool = False) -> None:
        """Synchronize with committed history ``tokens`` where ``prompt_len`` marks the
        end of the prompt (default: ``len(tokens)``). Rebuilds cleanly on prompt change,
        history shrinkage, or prefix mutation (preemption / session reset)."""
        total = len(tokens)
        p_len = total if prompt_len is None else min(max(0, int(prompt_len)), total)
        if not extend:
            self.reset()
            self._orig_prompt_len = p_len
            self._base_offset = max(0, p_len - self.max_index_tokens)
            self.renames.prompt = p_len - self._base_offset
            self._total_seen = self._base_offset
            self._source_ref = tokens
            self._prompt_sig = self._prefix_signature(tokens, self._base_offset, p_len)
            if total > self._base_offset:
                if p_len > self._base_offset:
                    self._append_prompt_fast(tokens, self._base_offset, p_len)
                if total > p_len:
                    self._append_slice(tokens, p_len, total)
            return

        # Incremental extend: always verify the authoritative prompt prefix digest
        # (< 0.09 ms even at 16K tokens, catching in-place mutations at any length),
        # and verify previously ingested reply tokens if the backing object changed,
        # then refresh `_source_ref` so subsequent steps stay O(1) on the reply.
        same_obj = tokens is self._source_ref
        changed = (
            p_len != self._orig_prompt_len
            or total < self._total_seen
            or self._total_seen < self._base_offset
            or (
                self.hist
                and self._total_seen > self._base_offset
                and tokens[self._total_seen - 1] != self.hist[-1]
            )
            or self._prefix_signature(tokens, self._base_offset, p_len) != self._prompt_sig
        )
        if not changed and not same_obj and self._total_seen > p_len:
            off = p_len - self._base_offset
            if any(
                int(tokens[p_len + i]) != self.hist[off + i]
                for i in range(self._total_seen - p_len)
            ):
                changed = True
        if changed:
            self.sync_prefix(tokens, p_len, extend=False)
            return
        if not same_obj:
            self._source_ref = tokens

        if total > self._total_seen:
            self._append_slice(tokens, self._total_seen, total)

    def sync(self, tokens) -> None:
        """Reset and ingest a prompt sequence (exact basalt ``sync`` helper semantics)."""
        self.sync_prefix(tokens, len(tokens), extend=False)

    def append(self, tokens) -> None:
        """Append one token (int) or a sequence of tokens."""
        if isinstance(tokens, int):
            self._append_one(tokens)
            self._total_seen += 1
        else:
            self._append_slice(tokens, 0, len(tokens))

    def _append_prompt_fast(self, tokens, start: int, stop: int) -> None:
        """Fast path for initial prompt ingestion (cursor is always 0, no renames yet)."""
        hist = self.hist
        tri = self._tri
        long_idx = self._long
        slot_depth = _SLOT_DEPTH
        t0 = t1 = t2 = t3 = t4 = 0
        for end, raw in enumerate(tokens[start:stop]):
            t5 = int(raw)
            hist.append(t5)
            if end >= 2:
                k3 = (t3, t4, t5)
                slot = tri.get(k3)
                if slot is None:
                    tri[k3] = [end]
                else:
                    if len(slot) >= slot_depth:
                        slot.pop(0)
                    slot.append(end)
                if end >= 5:
                    k6 = (t0, t1, t2, t3, t4, t5)
                    slot6 = long_idx.get(k6)
                    if slot6 is None:
                        long_idx[k6] = [end]
                    else:
                        if len(slot6) >= slot_depth:
                            slot6.pop(0)
                        slot6.append(end)
            t0, t1, t2, t3, t4 = t1, t2, t3, t4, t5
        self._total_seen += stop - start

    def _index_pos(self, end: int) -> None:
        # Bound index growth strictly: renames only match inside the prompt, so cap
        # reply-side indexing to `prompt + max_index_tokens` (O(1) memory on 100K replies).
        if end >= self.renames.prompt + self.max_index_tokens:
            return
        hist = self.hist
        if end >= 2:
            key3 = (hist[end - 2], hist[end - 1], hist[end])
            slot = self._tri.get(key3)
            if slot is None:
                self._tri[key3] = [end]
            else:
                if len(slot) >= _SLOT_DEPTH:
                    slot.pop(0)
                slot.append(end)
        if end >= _LONG_ORDER - 1:
            key6 = tuple(hist[end - _LONG_ORDER + 1 : end + 1])
            slot = self._long.get(key6)
            if slot is None:
                self._long[key6] = [end]
            else:
                if len(slot) >= _SLOT_DEPTH:
                    slot.pop(0)
                slot.append(end)

    @staticmethod
    def _expect(c: _Cursor, r: _Renames, at, end: int) -> int:
        stop = end if end < r.prompt else r.prompt  # an old name stands whole in the prompt
        if c.rename < 0 and c.next < stop:
            longest = 0
            for i in range(K_RENAMES):
                x = r.kept[i]
                n_from = len(x.from_tokens)
                if n_from <= longest or c.next + n_from > stop:
                    continue  # of old names that start alike, the longest
                k = 0
                while k < n_from and at(c.next + k) == x.from_tokens[k]:
                    k += 1
                if k == n_from:
                    c.rename = i
                    longest = n_from
        return at(c.next) if c.rename < 0 else r.kept[c.rename].to_tokens[c.written]

    @classmethod
    def _follow(cls, c: _Cursor, r: _Renames, token: int, at, end: int) -> bool:
        if c.next >= end or cls._expect(c, r, at, end) != token:
            return False
        c.match += 1
        if c.rename < 0:
            c.next += 1
        else:
            c.crossed_rename = True
            c.written += 1
            x = r.kept[c.rename]
            if c.written == len(x.to_tokens):
                c.next += len(x.from_tokens)
                c.rename = -1
                c.written = 0
        return True

    @classmethod
    def _read(cls, c: _Cursor, r: _Renames, at, end: int, max_k: int) -> tuple[list[int], bool]:
        cur = c.copy()
        out: list[int] = []
        used_rename = False
        while len(out) < max_k and cur.next < end:
            tok = cls._expect(cur, r, at, end)
            if cur.rename >= 0:
                used_rename = True
            out.append(tok)
            cls._follow(cur, r, tok, at, end)
        return out, used_rename

    @staticmethod
    def _learn_rename(c: _Cursor, r: _Renames, at, end: int) -> None:
        # Three tokens of the source standing in the reply again end the break.
        n_to = (end - r.reply) - K_RESYNC
        if n_to < 0:
            return
        max_from = min(K_RENAME_LEN, (r.prompt - r.source) - K_RESYNC)
        n_from = 0
        while n_from <= max_from:
            k = 0
            while k < K_RESYNC and at(r.reply + n_to + k) == at(r.source + n_from + k):
                k += 1
            if k == K_RESYNC:
                break
            n_from += 1
        if n_from > max_from and n_to < K_RENAME_LEN:
            return  # break still open
        source = r.source
        r.source = 0
        if n_from == 0 or n_from > max_from or n_to == 0:
            return
        found_from = tuple(at(source + i) for i in range(n_from))
        found_to = tuple(at(r.reply + i) for i in range(n_to))
        slot_idx = -1
        for i, x in enumerate(r.kept):
            if not x.from_tokens or x.from_tokens == found_from:
                slot_idx = i
                break
        if slot_idx < 0:
            slot_idx = r.evict
            r.evict = (r.evict + 1) % K_RENAMES
        if c.rename == slot_idx:
            c.reset()
        r.kept[slot_idx] = _Rename(found_from, found_to)

    @classmethod
    def _advance(cls, c: _Cursor, r: _Renames, at, end: int) -> None:
        token = at(end)
        while c.next != 0 and not cls._follow(c, r, token, at, end):
            if c.rename >= 0:
                r.kept[c.rename] = _Rename()
                c.rename = -1
                if c.written == 0:
                    continue  # reply kept the old name: continue copy seamlessly
            r.source = c.next if c.next < r.prompt else 0
            r.reply = end - c.written
            c.reset()
        if r.source != 0:
            cls._learn_rename(c, r, at, end + 1)

    @staticmethod
    def _merged_slot(base_slot: list[int] | None, extra_slot: list[int] | None) -> list[int]:
        """Return the exact newest ``_SLOT_DEPTH`` positions across committed and lookahead indexes."""
        if not extra_slot:
            return base_slot or []
        if not base_slot:
            return extra_slot[-_SLOT_DEPTH:]
        merged = base_slot + extra_slot
        return merged[-_SLOT_DEPTH:]

    def _search(self, at, cur: int, extra_tri=None, extra_long=None) -> tuple[int, int]:
        if cur < 3:
            return 0, 0
        best_len, best_end = 0, 0
        # Long-order (6-gram) matches first, then trigram; merged to exact _SLOT_DEPTH
        # so lookahead and committed append evaluate the exact same candidate set.
        candidates: list[list[int]] = []
        if cur >= _LONG_ORDER - 1:
            key6 = tuple(at(cur - _LONG_ORDER + 1 + i) for i in range(_LONG_ORDER))
            slot6 = self._merged_slot(self._long.get(key6), extra_long.get(key6) if extra_long else None)
            if slot6:
                candidates.append(slot6)
        key3 = (at(cur - 2), at(cur - 1), at(cur))
        slot3 = self._merged_slot(self._tri.get(key3), extra_tri.get(key3) if extra_tri else None)
        if slot3:
            candidates.append(slot3)
        for slot in candidates:
            for p in reversed(slot):
                if p >= cur or p < 2:
                    continue
                length = 0
                limit = min(self.max_match, p + 1)
                while length < limit and at(p - length) == at(cur - length):
                    length += 1
                if length > best_len:
                    best_len, best_end = length, p
        return best_len, best_end

    def _maybe_acquire_cursor(self, c: _Cursor, r: _Renames, at, end: int, extra_tri=None, extra_long=None) -> None:
        """Acquire a cursor identically for every reply token (independent of commit grouping
        or whether ``propose()`` was called between tokens)."""
        if c.next != 0 or end < r.prompt or end < 3:
            return
        best_len, best_end = self._search(at, end, extra_tri, extra_long)
        if best_len >= self.min_match:
            c.next = best_end + 1
            c.match = best_len
            c.rename = -1
            c.written = 0
            c.crossed_rename = False

    def _append_one(self, token: int) -> None:
        hist = self.hist
        hist.append(token)
        end = len(hist) - 1
        at = hist.__getitem__
        self._advance(self.cursor, self.renames, at, end)
        self._maybe_acquire_cursor(self.cursor, self.renames, at, end)
        self._index_pos(end)

    def _append_slice(self, tokens, start: int, stop: int) -> None:
        for idx in range(start, stop):
            self._append_one(int(tokens[idx]))
        self._total_seen += stop - start

    def propose(self, max_k: int) -> tuple[list[int], int, bool]:
        """Return ``(tokens, match_len, used_rename)`` without moving the live cursor."""
        n = len(self.hist)
        if n < 4 or max_k <= 0:
            return [], 0, False
        cur = n - 1
        at = self.hist.__getitem__
        if self.cursor.next != 0 and self.cursor.next <= cur:
            self.last_match = min(self.cursor.match, self.max_match)
            out, used_rename = self._read(self.cursor, self.renames, at, n, max_k)
            return out, self.last_match, used_rename
        best_len, best_end = self._search(at, cur)
        self.cursor.reset()
        if best_len < self.min_match:
            return [], 0, False
        self.last_match = best_len
        self.cursor.next = best_end + 1
        self.cursor.match = best_len
        out, used_rename = self._read(self.cursor, self.renames, at, n, max_k)
        return out, best_len, used_rename

    def propose_after(self, extra, max_k: int) -> tuple[list[int], int, bool]:
        """Hypothetically advance by ``extra`` tokens without mutating tracker state.
        Matches ``append(extra); propose(max_k)`` identically."""
        extra_list = [int(t) for t in extra]
        base_n = len(self.hist)
        tot = base_n + len(extra_list)
        if tot < 4 or max_k <= 0:
            return [], 0, False
        hist = self.hist

        def at(q: int) -> int:
            return hist[q] if q < base_n else extra_list[q - base_n]

        look = self.cursor.copy()
        renames = self.renames.copy()
        extra_tri: dict[tuple[int, int, int], list[int]] = {}
        extra_long: dict[tuple[int, ...], list[int]] = {}
        index_cap = renames.prompt + self.max_index_tokens
        for i in range(len(extra_list)):
            end = base_n + i
            self._advance(look, renames, at, end)
            self._maybe_acquire_cursor(look, renames, at, end, extra_tri, extra_long)
            if end < index_cap:
                if end >= 2:
                    k3 = (at(end - 2), at(end - 1), at(end))
                    slot = extra_tri.setdefault(k3, [])
                    if len(slot) >= _SLOT_DEPTH:
                        slot.pop(0)
                    slot.append(end)
                if end >= _LONG_ORDER - 1:
                    k6 = tuple(at(end - _LONG_ORDER + 1 + j) for j in range(_LONG_ORDER))
                    slot = extra_long.setdefault(k6, [])
                    if len(slot) >= _SLOT_DEPTH:
                        slot.pop(0)
                    slot.append(end)

        cur = tot - 1
        if look.next != 0 and look.next <= cur:
            match_len = min(look.match, self.max_match)
            out, used_rename = self._read(look, renames, at, tot, max_k)
            return out, match_len, used_rename
        best_len, best_end = self._search(at, cur, extra_tri, extra_long)
        if best_len < self.min_match:
            return [], 0, False
        look.reset()
        look.next = best_end + 1
        look.match = best_len
        out, used_rename = self._read(look, renames, at, tot, max_k)
        return out, best_len, used_rename


# --- Scheduler planning & GPU installation ---


def copy_windows(running, max_spec_tokens, max_model_len, budget, trim):
    """Plan verification from committed histories only, before vLLM budgets KV.

    The scheduler broadcasts periods, never rank-local guesses. A worker advances
    the copy source by exactly the tokens accepted by any in-flight async step.
    """
    B = len(running)
    if COPY_SUFFIX <= 0 or not 1 <= B <= 6 or not 4 <= max_spec_tokens <= DRAFT_MAX_K:
        return {}
    lanes, periods = [], []
    for req in running:
        k = len(req.spec_token_ids)
        if req.is_prefill_chunk or req.num_tokens + req.num_output_placeholders - req.num_computed_tokens != 1:
            return {}
        room = min(max_model_len - req.num_computed_tokens - 2,
                   req.max_tokens - req.num_output_tokens - req.num_output_placeholders - 1)
        match = period = 0
        if (0 < k < max_spec_tokens and room >= 4 and req.request_id not in trim
                and not req.use_structured_output and not req.mm_features and req.prompt_embeds is None):
            match, period = _suffix(req.prefill_token_ids, max(6, COPY_SUFFIX))
        lanes.append(DeepCopyPromoLane(k, max_spec_tokens if period else 0, match, room, k == 0))
        periods.append(period)
    plan_deep_copy_promotions(lanes, multi_r_cap(B), min(MAX_ROWS, budget))
    return {req.request_id: (lane.used_k, period, req.sampling_params.temperature != 0)
            for req, lane, period in zip(running, lanes, periods) if lane.used_k > len(req.spec_token_ids)}


def copy_streams(running, exact_windows, max_spec_tokens, max_model_len, budget, trim):
    """Plan lockstep rename-tracked copy proposals on rank 0, mutually exclusive
    with ``exact_windows``.

    Returns ``{req_id: (used_k, committed_len, max_placeholders, stream_tokens, sampled)}``.
    - On TP4 (``4 <= max_spec_tokens <= 6``):
      - If ``exact_windows`` already granted a depth (e.g. >= 16 literal tokens
        intervened between renamed identifiers) and the tracker proposes a
        confirmed rename substitution, this takes over the already-granted depth
        (popping the request from ``exact_windows`` so the new identifier name is
        proposed instead of the stale old name, using zero extra budget).
      - Otherwise promotes up to ``K <= 6`` into existing deterministic
        FULL-graphs while respecting ``multi_r_cap`` and ``budget``, or emits at
        the existing ``k`` if promotion budget is tight.
    - On TP3/TP2 (``2 <= max_spec_tokens < 4``): emits at the existing ``k`` only
      when a rename actually contributed (zero extra KV/Mamba blocks, zero new
      graph shapes).
    """
    B = len(running)
    if (
        COPY_SUFFIX <= 0
        or COPY_RENAME <= 0
        or not 1 <= B <= 6
        or not 2 <= max_spec_tokens <= DRAFT_MAX_K
    ):
        return {}
    exact_windows = exact_windows if exact_windows is not None else {}
    can_promote = 4 <= max_spec_tokens <= DRAFT_MAX_K
    lanes: list[DeepCopyPromoLane] = []
    candidates: list[tuple[int, int, tuple[int, ...], bool] | None] = []
    for req in running:
        k = len(req.spec_token_ids)
        if req.is_prefill_chunk or req.num_tokens + req.num_output_placeholders - req.num_computed_tokens != 1:
            return {}
        granted = exact_windows[req.request_id][0] if req.request_id in exact_windows else 0
        room = min(
            max_model_len - req.num_computed_tokens - 2,
            req.max_tokens - req.num_output_tokens - req.num_output_placeholders - 1,
        )
        max_p = max(0, int(req.num_output_placeholders))
        eligible = (
            k >= 2
            and room >= (granted or k)
            and req.num_output_tokens > 0
            and req.request_id not in trim
            and not req.use_structured_output
            and not req.mm_features
            and req.prompt_embeds is None
        )
        if not eligible:
            used_now = granted or k
            lanes.append(DeepCopyPromoLane(used_now, 0, 0, room, used_now == 0))
            candidates.append(None)
            continue

        tracker: RenameSuffixTracker | None = getattr(req, "_ml5_rename_tracker", None)
        if tracker is None:
            tracker = RenameSuffixTracker(min_match=_DEFAULT_RENAME_LOCK_MATCH)
            req._ml5_rename_tracker = tracker
        tokens = req.prefill_token_ids
        tracker.sync_prefix(tokens, req.num_prompt_tokens, extend=bool(tracker._total_seen or tracker.hist))

        # When exact_windows already claimed this lane (e.g. >= 16 literal tokens
        # between renamed identifiers), stage a handover to the rename stream ONLY
        # if a confirmed rename actually substitutes inside the proposed continuation.
        # Actual removal from exact_windows is deferred until output construction so
        # an early `return {}` on a mixed batch never mutates exact_windows.
        if granted:
            stream, match_len, used_rename = tracker.propose(max_p + granted)
            if (
                used_rename
                and not tracker.break_open
                and match_len >= _DEFAULT_RENAME_PROPOSE_MATCH
                and len(stream) >= max_p + granted
                and min(stream) >= 0
            ):
                candidates.append((len(tokens), max_p, tuple(stream), req.sampling_params.temperature != 0, True))
            else:
                candidates.append(None)
            lanes.append(DeepCopyPromoLane(granted, 0, 0, 0, False))
            continue

        want_k = min(max_spec_tokens, DRAFT_MAX_K, room) if can_promote and k < max_spec_tokens else k
        stream, match_len, used_rename = tracker.propose(max_p + want_k)
        # Emit ONLY when a learned rename actually contributed (or cursor crossed a
        # rename recently where exact CopySuffix could not yet match) AND the stream
        # is long enough for every possible async delta in [0..max_p] and has valid IDs.
        rename_active = (not tracker.break_open) and (
            used_rename or (tracker.cursor.crossed_rename and bool(tracker.active_renames))
        )
        avail_k = len(stream) - max_p
        if (
            not rename_active
            or match_len < _DEFAULT_RENAME_PROPOSE_MATCH
            or avail_k < k
            or any(t < 0 for t in stream)
        ):
            lanes.append(DeepCopyPromoLane(k, 0, 0, room, k == 0))
            candidates.append(None)
            continue

        max_copy_k = min(want_k, avail_k) if can_promote and k < max_spec_tokens else 0
        lanes.append(DeepCopyPromoLane(k, max_copy_k, match_len, room, k == 0))
        candidates.append((len(tokens), max_p, tuple(stream), req.sampling_params.temperature != 0, False))

    if can_promote and any(c is not None for c in candidates):
        plan_deep_copy_promotions(lanes, multi_r_cap(B), min(MAX_ROWS, budget))

    out: dict[str, tuple[int, int, int, tuple[int, ...], bool]] = {}
    for req, lane, cand in zip(running, lanes, candidates):
        if cand is None:
            continue
        base_len, max_p, stream, sampled, took_exact = cand
        used_k = lane.used_k
        if len(stream) < max_p + used_k:
            used_k = len(req.spec_token_ids)
        if used_k <= 0 or len(stream) < max_p + used_k:
            continue
        if took_exact:
            exact_windows.pop(req.request_id, None)
        out[req.request_id] = (used_k, base_len, max_p, stream[: max_p + used_k], sampled)
    return out


class _PinnedRing:
    """Event-guarded ring of pinned host buffers for race-free non-blocking H2D transfer.

    Every slot carries a completion event; a slot is reused ONLY after
    ``event.query()`` confirms its prior H2D copy finished. If every slot in the
    ring is still in flight (e.g. deep async queues), a fresh one-shot pinned
    buffer is used instead of overwriting live staging memory — zero ``synchronize()``.
    """

    def __init__(self, slots: int = 8, *, event_factory=None) -> None:
        self._slots = max(2, int(slots))
        self._buffers: list = [None] * self._slots
        self._events: list = [None] * self._slots
        self._cursor = 0
        self._event_factory = event_factory

    def _new_event(self):
        if self._event_factory is not None:
            return self._event_factory()
        import torch

        return torch.cuda.Event(enable_timing=False)

    def _acquire_slot(self, n: int, *, pin: bool):
        import torch

        for offset in range(self._slots):
            idx = (self._cursor + offset) % self._slots
            ev = self._events[idx]
            if ev is not None and not ev.query():
                continue
            buf = self._buffers[idx]
            if buf is None or buf.numel() < n:
                cap = max(64, 1 << (n - 1).bit_length())
                buf = torch.empty(cap, dtype=torch.int32, device="cpu", pin_memory=pin)
                self._buffers[idx] = buf
            if ev is None:
                ev = self._new_event()
                self._events[idx] = ev
            self._cursor = (idx + 1) % self._slots
            return buf[:n], ev
        # All ring slots are still busy: allocate an independent staging buffer so
        # no in-flight transfer is ever overwritten.
        return torch.empty(n, dtype=torch.int32, device="cpu", pin_memory=pin), None

    def to_device(self, values: list[int], device):
        import torch

        if device.type != "cuda" and self._event_factory is None:
            return torch.tensor(values, dtype=torch.int32, device=device)
        use_pin = device.type == "cuda"
        view, ev = self._acquire_slot(len(values), pin=use_pin)
        view.copy_(torch.tensor(values, dtype=torch.int32))
        out = view.to(device=device, non_blocking=use_pin)
        if ev is not None:
            ev.record()
        return out


_STREAM_RING = _PinnedRing()


def install_copies(windows, scheduled, states, cache):
    """Install pure copy proposals and their point masses before the verifier reads them.

    The period comes from the committed history. If the tokens accepted since then broke the
    repetition, the drafts that are there stay, and the copy only fills the rows that have none.
    """
    import torch

    for request, (_, period, sampled) in windows.items():
        k = len(scheduled.get(request, ()))
        if not k:  # preempted or no remaining row budget
            continue
        slot = states.req_id_to_index[request]
        drafts = states.draft_tokens[slot]
        history, end = states.all_token_ids.gpu[slot], states.total_len.gpu[slot]
        tokens = history.gather(0, end - period + torch.arange(k, device=drafts.device) % period).long()
        recent = end - 1 - torch.arange(max(6, COPY_SUFFIX), device=drafts.device)
        repeats = (history.gather(0, recent) == history.gather(0, recent - period)).all()
        copied = repeats | (drafts[:k] < 0)
        drafts[:k] = torch.where(copied, tokens, drafts[:k])
        drafts[k:].fill_(-1)
        if not sampled or cache is None:
            continue
        if cache.row_mapping is None:
            row = slice(slot, slot + 1)
        elif cache.shard_mapping_np[slot] == cache._shard_idx:
            # A skipped lane may have lost its row. Preserve its new owner's logits.
            row = cache.row_mapping[slot:slot + 1].long()  # not a scalar, which the host would have to wait for
            copied = copied & (cache.inverse_row_mapping[row] == slot)
        else:
            continue
        logits = cache.values[row, :k]
        certain = torch.full_like(logits, _never_fill(logits.dtype)).scatter_(2, tokens[None, :, None], 0)
        cache.values[row, :k] = torch.where(copied[None, :, None], certain, logits)


def install_copy_streams(streams, scheduled, states, cache):
    """Install broadcast rename-tracked proposals on GPU with zero host sync.

    Verifies async in-flight token alignment on GPU using clamped gathers (zero
    ``.item()``, zero OOB reads). Validates tokens against vocabulary bounds even
    when ``cache`` is absent (via ``states.vocab_size``). On divergence, existing
    non-negative MTP/GPU drafts stay untouched, promoted ``-1`` tail slots ALWAYS
    receive valid in-vocabulary deterministic tokens, and ``cache.values`` is
    updated under the exact same mask with a dtype-safe finite background fill.
    """
    import torch

    active = []
    flat: list[int] = []
    for request, (_, base_len, max_p, stream_tokens, sampled) in streams.items():
        k = len(scheduled.get(request, ()))
        if not k or len(stream_tokens) < max_p + k:
            continue
        slot = states.req_id_to_index.get(request)
        if slot is None:
            continue
        start = len(flat)
        flat.extend(stream_tokens)
        active.append((slot, k, base_len, max_p, start, len(stream_tokens), sampled))
    if not active:
        return

    device = states.draft_tokens.device
    packed = _STREAM_RING.to_device(flat, device)
    state_vocab = getattr(states, "vocab_size", None)
    for slot, k, base_len, max_p, start, n_stream, sampled in active:
        drafts = states.draft_tokens[slot]
        history = states.all_token_ids.gpu[slot]
        end = states.total_len.gpu[slot]
        hist_len = int(history.shape[0])
        stream_t = packed[start : start + n_stream]

        delta = end.long() - int(base_len)
        min_delta = 1 if max_p > 0 else 0
        ok = (delta >= min_delta) & (delta <= max_p) & ((int(base_len) + delta) <= hist_len)
        if max_p > 0:
            i = torch.arange(max_p, device=device, dtype=torch.long)
            hist_idx = (int(base_len) + i).clamp(0, hist_len - 1)
            prefix_ok = ((i >= delta) | (history.gather(0, hist_idx).long() == stream_t[:max_p].long())).all()
            ok = ok & prefix_ok

        j = torch.arange(k, device=device, dtype=torch.long)
        pos = (delta + j).clamp(0, n_stream - 1)
        tokens = stream_t.gather(0, pos).long()

        # Resolve vocabulary ceiling independently of cache presence.
        vocab = None
        if cache is not None:
            vocab = int(cache.values.shape[-1])
        elif isinstance(state_vocab, int) and state_vocab > 0:
            vocab = state_vocab
        token_valid = (tokens >= 0) & (tokens < vocab) if vocab is not None else (tokens >= 0)

        holes = drafts[:k] < 0
        # Valid aligned proposals replace any slot; promoted holes (< 0) ALWAYS get
        # a valid in-vocabulary deterministic token (never leaving -1 in live rows).
        safe_tokens = tokens.clamp(0, vocab - 1) if vocab is not None else tokens.clamp(min=0)
        use_proposal = ok & token_valid
        fill_hole = holes & (~use_proposal)
        use = use_proposal | fill_hole
        replacement = torch.where(use_proposal, tokens, safe_tokens)
        drafts[:k] = torch.where(use, replacement, drafts[:k])
        drafts[k:].fill_(-1)

        if not sampled or cache is None:
            continue
        if cache.row_mapping is None:
            row = slice(slot, slot + 1)
            row_ok = use
        elif cache.shard_mapping_np[slot] == cache._shard_idx:
            row = cache.row_mapping[slot : slot + 1].long()
            row_ok = use & (cache.inverse_row_mapping[row] == slot)
        else:
            continue
        logits = cache.values[row, :k]
        cache_vocab = int(logits.shape[-1])
        scatter_tokens = replacement.clamp(0, cache_vocab - 1)
        certain = torch.full_like(logits, _never_fill(logits.dtype)).scatter_(
            2, scatter_tokens[None, :, None], 0
        )
        cache.values[row, :k] = torch.where(row_ok[None, :, None], certain, logits)


class GdpConvRing:
    """Width-four BF16 histories. Slot head+1 is the anchor, head+1+k follows draft k."""

    def __init__(self, initial):
        import torch
        from .ring_kernels import kernels

        if initial.ndim != 3 or initial.shape[-1] != 3 or initial.dtype != torch.bfloat16 or not initial.numel():
            raise ValueError("expected BF16 [lanes, channels, 3] conv histories")
        self.lib = kernels(initial)
        if self.lib is None:
            raise RuntimeError("GDP ring requires the ML5 ring kernels")
        lanes, channels, _ = initial.shape
        self.states = initial.new_empty(lanes, GDP_RING_SLOTS, channels, 3)
        self.states[:, 0].copy_(initial)
        self.heads = torch.zeros(lanes, device=initial.device, dtype=torch.int32)
        self.pending = 0

    def step(self, inputs):
        """Write all possible next histories once, retaining the current head."""
        from .ring_kernels import check, stream

        lanes, _, channels, _ = self.states.shape
        if (self.pending or inputs.ndim != 3 or inputs.shape[0] != lanes or inputs.shape[2] != channels
                or not 1 <= inputs.shape[1] <= DRAFT_MAX_K + 1 or inputs.device != self.states.device
                or inputs.dtype != self.states.dtype or not inputs.is_contiguous()):
            raise ValueError("expected one new contiguous [lanes, 1+K, channels] window")
        check(self.lib.ml5_gdp_conv_ring_step(stream(inputs), self.states.data_ptr(), self.heads.data_ptr(),
                                             inputs.data_ptr(), lanes, inputs.shape[1], channels))
        self.pending = inputs.shape[1]

    def rollback(self, accepted):
        """Select one slot per lane, without touching any BF16 data."""
        import torch
        from .ring_kernels import check, stream

        if isinstance(accepted, int):
            accepted = [accepted] * len(self.heads)
        if not isinstance(accepted, torch.Tensor):
            accepted = torch.tensor(accepted, dtype=torch.int32, device=self.heads.device)
        if (not self.pending or accepted.shape != self.heads.shape or accepted.dtype != self.heads.dtype
                or accepted.device != self.heads.device or not accepted.is_contiguous()):
            raise ValueError("expected one accepted draft count per pending window")
        torch._assert_async(((accepted >= 0) & (accepted < self.pending)).all(), "invalid accepted draft count")
        check(self.lib.ml5_gdp_conv_ring_rollback(stream(self.heads), self.heads.data_ptr(),
                                                 accepted.data_ptr(), len(self.heads)))
        self.pending = 0
