"""Whose turn the one GPU is: the signal the online worker raises and every
batch job looks at.

The worker holds an exclusive ``flock`` on one file from the moment it claims
a GPU job until its queues are empty. A batch calls ``wanted()`` and steps
aside while it is true. The kernel drops the lock when its holder dies, so a
crashed worker can never keep the batches waiting.

Two things keep that true:

- Only the worker claims. Another holder would read as online work to every
  batch, and the worker could not raise its own signal.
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

#: How long a claim retries: a batch's probe holds the lock for microseconds,
#: so anything that outlasts this is another holder.
_CLAIM_SECONDS = 1.0


def _open() -> int:
    # Not inherited across exec (PEP 446), so the worker's subprocesses never
    # hold the lock.
    return os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o664)


def wanted() -> bool:
    """Whether online work is running or waiting for the GPU.

    Probes with a shared lock, so batches probing at the same time never read
    each other as online work. Raises ``OSError`` when the lock cannot be
    read: a batch must not run blind.
    """
    fd = _open()
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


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
            fd = _open()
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
