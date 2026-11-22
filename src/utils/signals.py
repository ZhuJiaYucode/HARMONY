from __future__ import annotations

import signal
from types import FrameType
from typing import Callable


class InterruptState:
    def __init__(self) -> None:
        self.requested = False
        self.signum: int | None = None
        self._previous: dict[int, Callable | int | None] = {}

    def _handler(self, signum: int, frame: FrameType | None) -> None:
        del frame
        self.requested = True
        self.signum = int(signum)
        print(f"[interrupt] signal={signum} received, finishing current step before stop", flush=True)

    def __enter__(self) -> "InterruptState":
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handler)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        for signum, previous in self._previous.items():
            signal.signal(signum, previous)
        self._previous.clear()
