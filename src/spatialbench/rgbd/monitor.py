"""Linux/WSL subprocess supervision. Time only the driver process tree."""

import os
import signal
import subprocess
import time
from contextlib import suppress

import psutil


def monitor(command, folder, env, timeout):
    cpu = {}
    peak = 0
    expired = False
    start = time.monotonic()
    with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
        proc = subprocess.Popen(
            command, env=env, stdout=stdout, stderr=stderr, start_new_session=True, cwd=folder
        )
        try:
            parent = psutil.Process(proc.pid)
            while proc.poll() is None:
                rss = 0
                with suppress(psutil.Error):
                    for p in [parent, *parent.children(recursive=True)]:
                        with suppress(psutil.Error):
                            rss += p.memory_info().rss
                            t = p.cpu_times()
                            cpu[p.pid] = max(cpu.get(p.pid, 0), t.user + t.system)
                peak = max(peak, rss)
                if time.monotonic() - start >= timeout:
                    expired = True
                    break
                time.sleep(0.05)
        except psutil.NoSuchProcess:
            pass
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    seconds = time.monotonic() - start
    return dict(
        seconds=seconds,
        cpu_pct=100 * sum(cpu.values()) / seconds,
        peak_mib=peak / 1024**2,
        returncode=proc.returncode,
        timeout=expired,
    )
