"""gpu_run with a pretend GPU, for test_gpu_run: a "GPU process" is one whose
file sits in $FAKE_GPU/apps, and suspending it is SIGSTOP."""

import os
import signal
import subprocess
import sys
from pathlib import Path

from yp_video.core import cuda_pause, gpu_run, gpu_turn

ROOT = Path(os.environ["FAKE_GPU"])
gpu_turn.LOCK_PATH = ROOT / "gpu-turn.lock"
gpu_turn.URGENT_PATH = ROOT / "gpu-urgent.lock"
gpu_turn.BATCH_PATH = ROOT / "gpu-batch.lock"
gpu_turn.RUNNING_PATH = ROOT / "gpu-running.lock"
gpu_run.POLL_SECONDS = 0.05
gpu_run.STOP_GRACE_SECONDS = 0.5
gpu_run.RETRY_SECONDS = 0.2
gpu_run.MAX_BLIND_LOOKS = 10
gpu_run.PAUSE_AGAIN_SECONDS = float(os.environ.get("PAUSE_AGAIN", "300"))


def number(name: str, default: float) -> float:
    path = ROOT / name
    return float(path.read_text()) if path.exists() else default


def smi(result):
    if (ROOT / "smi-broken").exists():
        raise subprocess.CalledProcessError(18, "nvidia-smi")
    return result


def held(path: Path, _real=gpu_turn.held) -> bool:
    if (ROOT / "locks-broken").exists():
        raise OSError(23, "Too many open files in system")
    return _real(path)


def write(lock, text: str, _real=gpu_turn.Lock.write) -> None:
    if (ROOT / "disk-full").exists():
        raise OSError(28, "No space left on device")
    _real(lock, text)


def apps() -> dict[int, float]:
    return {int(p.name): 2.0 for p in (ROOT / "apps").iterdir()
            if Path(f"/proc/{p.name}").exists() and not (ROOT / "suspended" / p.name).exists()}


def suspend(pid: int) -> None:
    if (ROOT / "broken").exists() and ((ROOT / "broken").read_text() != "second" or any((ROOT / "suspended").iterdir())):
        raise cuda_pause.PauseFailed("no can do", usable=(ROOT / "broken").read_text() != "dead")
    os.kill(pid, signal.SIGSTOP)
    (ROOT / "suspended" / str(pid)).touch()


def resume(pid: int) -> None:
    if (ROOT / "no-room").exists() and len(list((ROOT / "suspended").iterdir())) < number("no-room", 2):
        (ROOT / "refused").touch()
        raise cuda_pause.NotNow("no room")
    (ROOT / "suspended" / str(pid)).unlink(missing_ok=True)
    os.kill(pid, signal.SIGCONT)


gpu_turn.held = held
gpu_turn.Lock.write = write
gpu_run.gpu_apps = lambda: smi(apps())
gpu_run.free_gib = lambda: smi(number("free", 20.0))
gpu_run.host_free_gib = lambda: number("host", 50.0)
cuda_pause.suspend = suspend
cuda_pause.resume = resume

if __name__ == "__main__":
    sys.exit(gpu_run.main(sys.argv[1:]))
