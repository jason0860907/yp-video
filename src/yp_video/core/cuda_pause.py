"""Move another process's GPU memory to host memory and back, without its help:
the driver's checkpoint calls (Linux, driver 570+; ``cuCheckpointProcess*`` in
cuda.h). The process blocks at its next CUDA call until it is resumed.

Not for a process using UVM (managed) memory or CUDA IPC: the driver refuses,
and may leave it unusable.
"""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

#: How long a process may take to finish the GPU work it already submitted.
_LOCK_TIMEOUT_MS = 30_000

_LOCKED, _CHECKPOINTED, _DEAD = 1, 2, 3  # CUprocessState
_ERROR_NOT_INITIALIZED = 3
_ERROR_OPERATING_SYSTEM = 304
_ERROR_NOT_READY = 600


class NotNow(Exception):
    """Nothing changed; the same call may work in a moment."""


class PauseFailed(Exception):
    """The driver cannot do it. ``usable``: the process works on as before."""

    def __init__(self, message: str, *, usable: bool) -> None:
        super().__init__(message)
        self.usable = usable


@cache
def _cuda() -> ctypes.CDLL:
    lib = ctypes.CDLL("libcuda.so.1")
    if code := lib.cuInit(0):  # restoring needs it
        raise PauseFailed(f"cuInit: {_name(lib, code)}", usable=True)
    return lib


def _name(lib: ctypes.CDLL, code: int) -> str:
    name = ctypes.c_char_p()
    lib.cuGetErrorName(code, ctypes.byref(name))
    return (name.value or str(code).encode()).decode()


def _call(step: str, pid: int, timeout_ms: int = 0) -> int:
    # Every argument struct is 64 zeroed bytes; only Lock's has a field we set.
    args = (ctypes.c_uint32 * 16)(timeout_ms)
    return getattr(_cuda(), f"cuCheckpointProcess{step}")(pid, ctypes.byref(args))


def _state(pid: int) -> int:
    state = ctypes.c_int(-1)
    _cuda().cuCheckpointProcessGetState(pid, ctypes.byref(state))
    return state.value


def alive(pid: int) -> bool:
    """Whether ``pid`` still runs; one that ended but was not collected by its
    parent does not."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (FileNotFoundError, ProcessLookupError):
        return False


def suspend(pid: int) -> None:
    """Free all of ``pid``'s GPU memory. ``NotNow`` when it is gone, has not
    started CUDA yet, or is still busy."""
    code = _call("Lock", pid, _LOCK_TIMEOUT_MS)
    if code in (_ERROR_NOT_INITIALIZED, _ERROR_OPERATING_SYSTEM, _ERROR_NOT_READY):
        raise NotNow(_name(_cuda(), code))
    if code:
        raise PauseFailed(f"lock: {_name(_cuda(), code)}", usable=_state(pid) != _DEAD)
    if code := _call("Checkpoint", pid):
        if not alive(pid):
            raise NotNow("it ended")
        usable = _state(pid) == _LOCKED and _call("Unlock", pid) == 0
        raise PauseFailed(f"checkpoint: {_name(_cuda(), code)}", usable=usable)


def resume(pid: int) -> None:
    """Put the memory back and let ``pid`` go on. ``NotNow`` when there was no
    room and it is still suspended, or it ended."""
    code = _call("Restore", pid)
    if code and (_state(pid) == _CHECKPOINTED or not alive(pid)):
        raise NotNow(_name(_cuda(), code))
    if code or (code := _call("Unlock", pid)):
        raise PauseFailed(f"restore: {_name(_cuda(), code)}", usable=False)
