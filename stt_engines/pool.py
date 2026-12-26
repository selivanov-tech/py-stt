from __future__ import annotations

import contextlib
import queue
from collections.abc import Iterator
from contextlib import AbstractContextManager

from .base import STTEngine


class EnginePool:
    """Loaded instances of one engine; each serves one request at a time.

    A request leases a free instance and waits while all are busy. `guard` is held for
    the whole lease as well: engines that must not run next to each other share one."""

    def __init__(self, engines: list[STTEngine], guard: AbstractContextManager | None = None):
        if not engines:
            raise ValueError("a pool needs at least one engine")
        self.instances = len(engines)
        self.pooled = engines[0].pooled
        self._guard = guard or contextlib.nullcontext()
        self._free: queue.Queue[STTEngine] = queue.Queue()
        for engine in engines:
            self._free.put(engine)

    @property
    def busy(self) -> int:
        return self.instances - self._free.qsize()

    @contextlib.contextmanager
    def lease(self) -> Iterator[STTEngine]:
        engine = self._free.get()
        try:
            with self._guard:
                yield engine
        finally:
            self._free.put(engine)
