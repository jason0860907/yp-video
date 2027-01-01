"""What the driver's answers mean to the run being paused."""

import subprocess
from types import SimpleNamespace

import pytest

from yp_video.core import cuda_pause

NOT_INITIALIZED, OPERATING_SYSTEM, ILLEGAL_STATE, NOT_READY, NOT_SUPPORTED = 3, 304, 401, 600, 801
RUNNING, LOCKED, CHECKPOINTED, FAILED = range(4)


@pytest.fixture
def process():
    with subprocess.Popen(["sleep", "60"]) as p:
        yield p
        p.kill()


def _driver(monkeypatch, state=RUNNING, **codes):
    calls = []

    def call(step):
        def run(pid, _args):
            calls.append(step)
            return codes.get(step, 0)
        return run

    def get_state(_pid, out):
        out._obj.value = state
        return 0

    lib = SimpleNamespace(cuCheckpointProcessGetState=get_state, cuGetErrorName=lambda *_: 0,
                          **{f"cuCheckpointProcess{s}": call(s) for s in ("Lock", "Checkpoint", "Restore", "Unlock")})
    monkeypatch.setattr(cuda_pause, "_cuda", lambda: lib)
    return calls


def test_suspend_and_resume(monkeypatch, process):
    calls = _driver(monkeypatch)
    cuda_pause.suspend(process.pid)
    cuda_pause.resume(process.pid)
    assert calls == ["Lock", "Checkpoint", "Restore", "Unlock"]


@pytest.mark.parametrize("code", [NOT_INITIALIZED, OPERATING_SYSTEM, NOT_READY])
def test_a_process_that_cannot_be_locked_yet_is_left_alone(monkeypatch, process, code):
    calls = _driver(monkeypatch, Lock=code)
    with pytest.raises(cuda_pause.NotNow):
        cuda_pause.suspend(process.pid)
    assert calls == ["Lock"]


def test_a_refused_checkpoint_gives_the_process_back(monkeypatch, process):
    calls = _driver(monkeypatch, LOCKED, Checkpoint=NOT_SUPPORTED)
    with pytest.raises(cuda_pause.PauseFailed) as failure:
        cuda_pause.suspend(process.pid)
    assert failure.value.usable and calls[-1] == "Unlock"


def test_a_checkpoint_that_broke_the_process_says_so(monkeypatch, process):
    _driver(monkeypatch, FAILED, Checkpoint=NOT_SUPPORTED)
    with pytest.raises(cuda_pause.PauseFailed) as failure:
        cuda_pause.suspend(process.pid)
    assert not failure.value.usable


def test_a_process_that_ends_while_it_is_suspended_is_no_failure(monkeypatch, process):
    _driver(monkeypatch, -1, Checkpoint=OPERATING_SYSTEM)
    process.kill()
    while cuda_pause.alive(process.pid):  # stays a zombie: nobody has waited for it
        pass
    with pytest.raises(cuda_pause.NotNow):
        cuda_pause.suspend(process.pid)


def test_a_restore_without_room_can_be_tried_again(monkeypatch, process):
    _driver(monkeypatch, CHECKPOINTED, Restore=2)
    with pytest.raises(cuda_pause.NotNow):
        cuda_pause.resume(process.pid)


def test_a_restore_that_broke_the_process_says_so(monkeypatch, process):
    _driver(monkeypatch, FAILED, Restore=2)
    with pytest.raises(cuda_pause.PauseFailed) as failure:
        cuda_pause.resume(process.pid)
    assert not failure.value.usable
