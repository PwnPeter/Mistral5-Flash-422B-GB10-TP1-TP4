"""Model-independent slot selection and bounded, asynchronous exact reads."""

import os
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import EXPERTS


@dataclass
class Batch:
    hits: dict[int, int]
    misses: list[int]
    # Working-set IDs in GPU memory. Broad batches run directly in global order.
    lookup: dict[int, int]
    overflow: bool


class HotSet:
    def __init__(self, capacity):
        if not 0 < capacity <= EXPERTS:
            raise ValueError("invalid capacity")
        self.capacity = capacity
        self.slots = {}
        self.score = {}
        self.last = {}
        self.step = 0

    def select(self, ids):
        counts = Counter(ids)
        counts.pop(-1, None)  # vLLM padding
        if any(e < 0 or e >= EXPERTS for e in counts):
            raise ValueError("expert ID outside router")
        self.step += 1
        hits = {e: self.slots[e] for e in counts if e in self.slots}
        misses = sorted(counts.keys() - hits.keys())
        for e, n in counts.items():
            self.last[e] = self.step
            # One long prompt should not freeze a frequency ranking forever.
            self.score[e] = self.score.get(e, 0) + n.bit_length()
        if self.step % 64 == 0:
            self.score = {e: n // 2 for e, n in self.score.items()}
        if not misses:
            return Batch(hits, [], hits, False)
        overflow = len(counts) > self.capacity
        candidates = set(self.slots).union(counts)
        winners = sorted(candidates, key=lambda e: (
            not overflow and e in counts, self.score[e], self.last[e], -e
        ), reverse=True)[:self.capacity]
        slots = {e: self.slots[e] for e in winners if e in self.slots}
        free = iter(sorted(set(range(self.capacity)) - set(slots.values())))
        for e in winners:
            if e not in slots:
                slots[e] = next(free)
        self.slots = slots
        lookup = {e: e if overflow else slots[e] for e in counts}
        return Batch(hits, misses, lookup, overflow)


def read_record(fd, buffer, index, crc):
    offset = index * len(buffer)
    done = 0
    while done < len(buffer):
        n = os.preadv(fd, [buffer[done:]], offset + done)
        if not n:
            raise EOFError(f"short expert record {index}")
        done += n
    if zlib.crc32(buffer) != crc:
        raise ValueError(f"corrupt expert record {index}")


class Reader:
    """One bounded reader per rank. Each slot is fenced after its last H2D."""

    def __init__(self, path, checksums, buffers, *, direct=True):
        self.buffers = buffers
        self.checksums = checksums
        self.fences = [None] * len(buffers)
        self.fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
        if os.fstat(self.fd).st_size != len(checksums) * len(buffers[0]):
            os.close(self.fd)
            raise ValueError(f"wrong expert file length {path}")
        self.pool = ThreadPoolExecutor(min(8, len(buffers)), "astra-read")

    def _read(self, i, record):
        if self.fences[i] is not None:
            self.fences[i].synchronize()
        read_record(self.fd, self.buffers[i], record, self.checksums[record])

    def start(self, base, misses):
        rest, pending = iter(misses), deque()

        def schedule(i):
            e = next(rest, None)
            if e is not None:
                pending.append((i, e, self.pool.submit(self._read, i, base + e)))

        for i in range(len(self.buffers)):
            schedule(i)

        def finish(consume):
            while pending:
                i, e, future = pending.popleft()
                future.result()
                self.fences[i] = consume(i, e)
                schedule(i)

        return finish

    def close(self):
        self.pool.shutdown(wait=True)
        os.close(self.fd)
