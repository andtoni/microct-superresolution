"""Hard memory bound: an up-front estimate plus a watchdog on anonymous RSS.

File-backed pages of memory-mapped inputs are page cache and are not counted (RssAnon only),
so streaming a 16 GB LR through a memmap does not trip the guard. On breach the watchdog
writes ``ALIGN_FAILED`` (when an output folder is known), prints the reason and exits with
status 4 -- a clear failure instead of driving the machine into swap or the OOM killer.
"""
from __future__ import annotations

import os
import sys
import threading


class MemoryLimitError(RuntimeError):
    pass


def rss_anon_bytes() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class MemGuard:
    def __init__(self, max_bytes: int | None, out_dir: str | None = None, interval=0.25):
        self.max = max_bytes
        self.out_dir = out_dir
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._t = None

    def check_estimate(self, what: str, nbytes: float):
        if self.max and nbytes > self.max:
            raise MemoryLimitError(
                f"{what} needs ~{nbytes / 2**30:.1f} GiB > --max-mem {self.max / 2**30:.1f} GiB "
                f"(lower --max-work-voxels / --slab, or raise --max-mem)")

    def _run(self):
        while not self._stop.wait(self.interval):
            r = rss_anon_bytes()
            self.peak = max(self.peak, r)
            if self.max and r > self.max:
                msg = (f"FAIL: memory guard: anonymous RSS {r / 2**30:.2f} GiB exceeded "
                       f"--max-mem {self.max / 2**30:.2f} GiB; aborted before exhausting RAM")
                print(f"[memguard] {msg}", flush=True)
                if self.out_dir:
                    try:
                        os.makedirs(self.out_dir, exist_ok=True)
                        with open(os.path.join(self.out_dir, "ALIGN_FAILED"), "w") as f:
                            f.write(msg + "\n")
                    except OSError:
                        pass
                sys.stdout.flush()
                os._exit(4)

    def __enter__(self):
        self.peak = rss_anon_bytes()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.peak = max(self.peak, rss_anon_bytes())
        return False


def parse_size(s) -> int | None:
    if s in (None, "", "0", 0):
        return None
    s = str(s).strip().upper().rstrip("B").rstrip("I")
    mult = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}
    if s and s[-1] in mult:
        return int(float(s[:-1]) * mult[s[-1]])
    return int(float(s))
