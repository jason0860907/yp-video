"""The online GPU signal: who sees it, and that a dead holder never leaves it up."""

import os
import subprocess
import sys
import time

import pytest

from yp_video.core import gpu_turn


@pytest.fixture(autouse=True)
def lock_path(tmp_path, monkeypatch):
    path = tmp_path / "gpu-turn.lock"
    monkeypatch.setattr(gpu_turn, "LOCK_PATH", path)
    return path


def _python(code: str, path, **kwargs) -> subprocess.Popen:
    setup = "from pathlib import Path; from yp_video.core import gpu_turn; gpu_turn.LOCK_PATH = Path(%r)\n" % str(path)
    process = subprocess.Popen([sys.executable, "-c", setup + code], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True, **kwargs)
    return process


def test_wanted_follows_the_claim():
    turn = gpu_turn.OnlineTurn()
    assert not gpu_turn.wanted()
    assert turn.claim()
    assert gpu_turn.wanted()
    turn.release()
    assert not gpu_turn.wanted()


def test_claim_and_release_repeat_harmlessly():
    turn = gpu_turn.OnlineTurn()
    turn.release()
    assert turn.claim() and turn.claim()
    turn.release()
    assert not gpu_turn.wanted()
    assert turn.claim()
    assert gpu_turn.wanted()
    turn.release()


def test_a_second_holder_is_refused_and_does_not_disturb_the_first(monkeypatch):
    monkeypatch.setattr(gpu_turn, "_CLAIM_SECONDS", 0.05)
    first, second = gpu_turn.OnlineTurn(), gpu_turn.OnlineTurn()
    assert first.claim()
    assert not second.claim()
    second.release()
    assert gpu_turn.wanted()
    first.release()
    assert second.claim()
    second.release()


def test_probes_never_see_each_other_nor_block_a_claim(lock_path):
    """Two batches probing at once must not read each other as online work."""
    prober = _python(
        "import sys\nprint('up', flush=True)\n"
        "import time; end = time.monotonic() + 1.5; seen = 0\n"
        "while time.monotonic() < end: seen += gpu_turn.wanted()\n"
        "print(seen, flush=True)", lock_path)
    assert prober.stdout.readline().strip() == "up"
    end = time.monotonic() + 0.8
    while time.monotonic() < end:
        assert not gpu_turn.wanted()
    assert prober.communicate(timeout=20)[0].strip() == "0"

    prober = _python(
        "print('up', flush=True)\n"
        "import time; end = time.monotonic() + 1.0\n"
        "while time.monotonic() < end: gpu_turn.wanted()", lock_path)
    prober.stdout.readline()
    turn = gpu_turn.OnlineTurn()
    for _ in range(50):
        assert turn.claim()
        turn.release()
    prober.wait(timeout=20)


def test_a_killed_holder_frees_the_signal_even_with_its_child_alive(lock_path):
    holder = _python(
        "import subprocess, sys\n"
        "turn = gpu_turn.OnlineTurn(); assert turn.claim()\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "print(child.pid, flush=True)\nsys.stdin.read()", lock_path)
    child = int(holder.stdout.readline())
    try:
        assert gpu_turn.wanted()
        holder.kill()
        holder.wait(timeout=10)
        os.kill(child, 0)  # still running
        assert not gpu_turn.wanted()
    finally:
        os.kill(child, 9)


def test_an_unusable_lock_stops_a_batch_but_not_the_worker(monkeypatch, tmp_path):
    """A batch that cannot read the signal must not run blind; a worker that
    cannot raise it must still serve users."""
    monkeypatch.setattr(gpu_turn, "LOCK_PATH", tmp_path / "missing" / "gpu-turn.lock")
    with pytest.raises(OSError):
        gpu_turn.wanted()
    turn = gpu_turn.OnlineTurn()
    assert not turn.claim()
    turn.release()
