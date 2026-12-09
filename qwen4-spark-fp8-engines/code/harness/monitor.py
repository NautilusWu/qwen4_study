"""Background sampling during a block, written to one CSV:

- GPU power, temperature, SM clock and utilization from `nvidia-smi -lms 1000` (one line a second);
- host `MemAvailable` (the GB10 GPU allocates from host memory) once a second;
- the display state once a minute from X on DISPLAY=:1 (`xrandr --listactivemonitors`, `xset q`).
  The sysfs connector status is not used: on this machine it always reads "on".

Each row carries the wall time and a perf_counter time, so request windows (perf_counter) can be matched.
A memory guard calls `on_low_memory` once if MemAvailable drops below `floor_gib`.
"""
import bisect
import csv
import os
import subprocess
import threading
import time

FIELDS = ['wall', 'mono', 'kind', 'power_w', 'temp_c', 'sm_mhz', 'util_pct', 'mem_avail_gib', 'monitors', 'dpms']


def mem_avail_gib():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2**20
    return None


def display_state():
    env = {**os.environ, 'DISPLAY': ':1'}
    try:
        a = subprocess.run(['xrandr', '--listactivemonitors'], capture_output=True, text=True, env=env, timeout=10).stdout
        b = subprocess.run(['xset', 'q'], capture_output=True, text=True, env=env, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return '?', '?'
    n = next((l.split(':', 1)[1].strip() for l in a.splitlines() if l.startswith('Monitors:')), '?')
    s = next((l.split('Monitor is', 1)[1].strip() for l in b.splitlines() if 'Monitor is' in l), '?')
    return n, s


class Monitor:
    def __init__(self, path, floor_gib=12.0, on_low_memory=None):
        self.path, self.floor, self.on_low = path, floor_gib, on_low_memory
        self.stop_ev, self.lock = threading.Event(), threading.Lock()
        self.power = []          # (mono, watts)
        self.mem = []            # (mono, GiB)
        self.util = []           # (mono, percent)
        self.guard_fired = False
        self.f = open(path, 'w', newline='')
        self.w = csv.DictWriter(self.f, FIELDS)
        self.w.writeheader()
        self.smi = subprocess.Popen(['nvidia-smi', '--query-gpu=power.draw,temperature.gpu,clocks.sm,utilization.gpu',
                                     '--format=csv,noheader,nounits', '-lms', '1000'],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.threads = [threading.Thread(target=t, daemon=True) for t in (self._gpu, self._host, self._display)]
        for t in self.threads:
            t.start()

    def _row(self, **kw):
        with self.lock:
            if not self.f.closed:
                self.w.writerow({'wall': f'{time.time():.3f}', 'mono': f'{time.perf_counter():.3f}', **kw})

    def _gpu(self):
        for line in self.smi.stdout:
            if self.stop_ev.is_set():
                break
            parts = [p.strip() for p in line.split(',')]
            if len(parts) != 4:
                continue
            now = time.perf_counter()
            try:
                watts = float(parts[0])
            except ValueError:
                watts = None
            if watts is not None:
                with self.lock:
                    self.power.append((now, watts))
            if parts[3].isdigit():
                with self.lock:
                    self.util.append((now, int(parts[3])))
            self._row(kind='gpu', power_w=parts[0], temp_c=parts[1], sm_mhz=parts[2], util_pct=parts[3])

    def _host(self):
        while not self.stop_ev.wait(1.0):
            g = mem_avail_gib()
            now = time.perf_counter()
            with self.lock:
                self.mem.append((now, g))
            self._row(kind='mem', mem_avail_gib=f'{g:.2f}')
            if g is not None and g < self.floor and not self.guard_fired:
                self.guard_fired = True
                if self.on_low:
                    self.on_low()

    def _display(self):
        while True:
            n, s = display_state()
            self._row(kind='display', monitors=n, dpms=s)
            if self.stop_ev.wait(60):
                break

    # --- queries over a perf_counter window -------------------------------------------------------------------

    def energy_j(self, t0, t1):
        """Trapezoidal integral of GPU power over [t0, t1] (perf_counter seconds); None if too few samples."""
        with self.lock:
            pts = list(self.power)
        if len(pts) < 2 or t1 <= t0:
            return None
        ts = [p[0] for p in pts]
        i0 = max(bisect.bisect_left(ts, t0) - 1, 0)
        i1 = min(bisect.bisect_right(ts, t1), len(pts) - 1)
        sel = pts[i0:i1 + 1]
        if len(sel) < 2 or sel[0][0] > t0 + 2 or sel[-1][0] < t1 - 2:
            return None

        def at(t):
            j = bisect.bisect_left(ts, t)
            if j <= 0:
                return pts[0][1]
            if j >= len(pts):
                return pts[-1][1]
            (ta, wa), (tb, wb) = pts[j - 1], pts[j]
            return wa + (wb - wa) * (t - ta) / (tb - ta) if tb > ta else wb

        grid = [t0] + [t for t, _ in sel if t0 < t < t1] + [t1]
        return sum((grid[k + 1] - grid[k]) * (at(grid[k]) + at(grid[k + 1])) / 2 for k in range(len(grid) - 1))

    def mean_power_w(self, t0, t1):
        e = self.energy_j(t0, t1)
        return e / (t1 - t0) if e is not None and t1 > t0 else None

    def min_mem_gib(self, t0, t1):
        with self.lock:
            vals = [g for t, g in self.mem if t0 <= t <= t1 and g is not None]
        return min(vals) if vals else None

    def samples(self, t0, t1):
        with self.lock:
            return sum(1 for t, _ in self.power if t0 <= t <= t1)

    def wait_gpu_idle(self, max_util=5, consecutive=5, max_s=300):
        """Block until the last `consecutive` utilization samples are all <= max_util (or max_s passed).
        Returns (seconds waited, settled?)."""
        t0 = time.perf_counter()
        while True:
            with self.lock:
                recent = [u for t, u in self.util if t > t0][-consecutive:]
            if len(recent) == consecutive and max(recent) <= max_util:
                return round(time.perf_counter() - t0, 1), True
            if time.perf_counter() - t0 > max_s:
                return round(time.perf_counter() - t0, 1), False
            time.sleep(0.5)

    def close(self):
        self.stop_ev.set()
        self.smi.terminate()
        try:
            self.smi.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.smi.kill()
        for t in self.threads:
            t.join(timeout=5)
        with self.lock:
            self.f.close()
