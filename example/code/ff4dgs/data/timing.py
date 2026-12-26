"""Consumer-side batch wait statistics, owned by the training thread."""

from collections.abc import Callable, Iterator
from time import perf_counter
from typing import Generic, TypeVar

T = TypeVar("T")


class BatchWaitStats:
    """Accumulate successful next(batch) calls until the callback resets the window."""

    def __init__(self) -> None:
        self._count = 0
        self._total_s = 0.0
        self._max_s = 0.0

    def snapshot(self) -> tuple[int, float, float]:
        return self._count, self._total_s, self._max_s

    def reset(self) -> None:
        self._count = 0
        self._total_s = 0.0
        self._max_s = 0.0

    def measure_next(self, next_batch: Callable[[], T]) -> T:
        started = perf_counter()
        batch = next_batch()  # END and exceptions leave the statistics unchanged.
        elapsed = perf_counter() - started
        self._count += 1
        self._total_s += elapsed
        self._max_s = max(self._max_s, elapsed)
        return batch


class TimedBatchIterator(Iterator[T], Generic[T]):
    """Time consumer next() calls without changing the source iterator or batch objects."""

    def __init__(self, source: Iterator[T], stats: BatchWaitStats) -> None:
        self._source = source
        self._stats = stats

    def __next__(self) -> T:
        return self._stats.measure_next(self._source.__next__)
