"""Whose turn the one GPU is: the signal the online worker raises and every
batch job looks at.

The worker holds an exclusive ``flock`` on one file from the moment it claims
a GPU job until its queues are empty. A batch calls ``wanted()`` and steps
aside while it is true. The kernel drops the lock when its holder dies, so a
crashed worker can never keep the batches waiting.

Three more locks beside it order everything else (``gpu_run`` takes them; the
worker never looks at them): an urgent run goes before the batches, one urgent
run and one batch at a time, and only the holder of the running lock works on
the GPU.

Two things keep that true:

- Only the worker claims the signal. Another holder would read as online work
  to every batch, and the worker could not raise its own signal.
- A holder starts its children with exec (``subprocess``, the ``spawn``
  context). A plain ``os.fork`` child shares the lock and would hold it past
  the holder's death.
"""

from __future__ import annotations

import fcntl
import logging
import os
import time
from pathlib import Path

log = logging.getLogger(__name__)

#: One fixed file for the whole machine, outside any release. Never derived
#: from ``YP_VIDEOS_DIR``: production and development set that differently and
#: would each watch a lock the other never touches.
LOCK_PATH = Path("/home/jason-wang/volleyiq-production/data/gpu-turn.lock")
#: Held by an urgent run from its wait to its end, paused or not.
URGENT_PATH = LOCK_PATH.with_name("gpu-urgent.lock")
#: The same for a batch or a training.
BATCH_PATH = LOCK_PATH.with_name("gpu-batch.lock")
#: Held only while a run works on the GPU, and dropped once it is paused. Its
#: content says who that is.
RUNNING_PATH = LOCK_PATH.with_name("gpu-running.lock")

#: How long a claim retries: a batch's probe holds the lock for microseconds,
#: so anything that outlasts this is another holder.
_CLAIM_SECONDS = 1.0


def _open(path: Path) -> int:
    # Not inherited across exec (PEP 446), so the worker's subprocesses never
    # hold the lock.
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o664)


def held(path: Path) -> bool:
    """Whether someone holds the lock ``path``.

    Probes with a shared lock, so probes at the same time never read each
    other as a holder. Raises ``OSError`` when the lock cannot be read: a
    batch must not run blind.
    """
    fd = _open(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def wanted() -> bool:
    """Whether online work is running or waiting for the GPU."""
    return held(LOCK_PATH)


class Lock:
    """One of the locks above. A process that is passed ``fileno`` shares it:
    the lock then outlives this one until that process ends too."""

    def __init__(self, path: Path) -> None:
        self._fd = _open(path)

    def fileno(self) -> int:
        return self._fd

    def try_take(self) -> bool:
        """Take the lock if it is free; a probe may make a free one look taken
        for a moment, so callers try again."""
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def write(self, text: str) -> None:
        """Say who holds it; only meaningful to readers while it is held."""
        self.clear()
        os.pwrite(self._fd, text.encode(), 0)

    def clear(self) -> None:
        os.ftruncate(self._fd, 0)

    def drop(self) -> None:
        fcntl.flock(self._fd, fcntl.LOCK_UN)


class OnlineTurn:
    """The worker's side of the signal. ``claim`` and ``release`` may repeat.

    Never raises: without the signal the batches do not step aside, but the
    user's job still runs once there is room.
    """

    def __init__(self) -> None:
        self._fd: int | None = None

    def claim(self) -> bool:
        """Raise the signal; whether it is up."""
        if self._fd is not None:
            return True
        try:
            fd = _open(LOCK_PATH)
        except OSError:
            log.exception("cannot open the GPU turn lock %s; batches will not step aside", LOCK_PATH)
            return False
        deadline = time.monotonic() + _CLAIM_SECONDS
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if time.monotonic() < deadline:
                    time.sleep(0.01)
                    continue
                log.error("another process holds the GPU turn lock %s", LOCK_PATH)
            except OSError:
                log.exception("cannot take the GPU turn lock %s", LOCK_PATH)
            else:
                self._fd = fd
                return True
            os.close(fd)
            return False

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
