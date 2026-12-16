# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Busy-interval ledger and stop control for the A2 GPU window.

Piotr's approval is 16-24 busy GPU-hours over 3-4 working days. This module enforces the upper
bounds: the run stops at ``A2_MAX_BUSY_HOURS`` (default 24) of busy time or at the end of the fourth
working day, whichever comes first.

A *busy interval* is wall time during which this suite holds the GPU: every ``a2_gpu`` test, and
every server it starts (a server sits on GPU memory between tests, so its whole lifetime counts).
Overlapping intervals are merged, so nested ones are not counted twice. Events go to an append-only
JSON-lines ledger (``A2_BUDGET_FILE``, default ``<artifact dir>/budget.jsonl``) that survives
restarts: a later run replays it, and an interval left open by a crash is closed at its last
heartbeat. Utilization is recorded as evidence but is never part of the budget or of the idle check.

The idle predicate (``gpu_idle``) is: no compute process on any GPU and memory in use at most
``A2_IDLE_MEM_MIB`` (default 512). A process-free GPU showing utilization (for example 24% from
another tenant's driver activity) is idle; a GPU process, or memory held without one, is not.

Day boundaries are UTC and working days are Monday-Friday (no holiday calendar); set
``A2_DEADLINE_UTC`` (ISO 8601) to override the computed deadline.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

HEARTBEAT_S = 30.0
UTC = dt.UTC


_active = 0
_active_lock = threading.Lock()


def active_intervals() -> int:
    """Busy intervals currently open in this process (a running server counts)."""
    return _active


class BudgetExhausted(RuntimeError):
    pass


class GpuNotIdle(RuntimeError):
    pass


def ledger_path() -> Path:
    return Path(os.environ.get("A2_BUDGET_FILE", "a2-artifacts/budget.jsonl"))


def max_busy_seconds() -> float:
    return float(os.environ.get("A2_MAX_BUSY_HOURS", "24")) * 3600.0


def _append(event: dict) -> None:
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"t": time.time(), **event}, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_events() -> list[dict]:
    p = ledger_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):  # a torn last line is ignored
            out.append(json.loads(line))
    return out


def intervals(events: list[dict], now: float) -> list[tuple[float, float, str]]:
    """(start, stop, name) per interval; an open one ends at its last heartbeat (or start)."""
    open_: dict[str, tuple[float, float]] = {}
    done: list[tuple[float, float, str]] = []
    for e in events:
        k = e.get("id")
        if e["ev"] == "start":
            open_[k] = (e["t"], e["t"])
        elif e["ev"] == "beat" and k in open_:
            open_[k] = (open_[k][0], e["t"])
        elif e["ev"] == "stop" and k in open_:
            done.append((open_.pop(k)[0], e["t"], e.get("name", k)))
    done += [(s, last, k) for k, (s, last) in open_.items()]
    return done


def busy_seconds(events: list[dict], now: float | None = None) -> float:
    """Length of the union of all busy intervals."""
    now = time.time() if now is None else now
    merged: list[list[float]] = []
    for s, e, _ in sorted(intervals(events, now)):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return sum(e - s for s, e in merged)


def _is_working_day(d: dt.date) -> bool:
    return d.weekday() < 5


def fourth_working_day_end(start: dt.datetime) -> dt.datetime:
    """End (23:59:59 UTC) of the fourth working day; day 1 is the start day, or the next
    working day when the window opens on a weekend."""
    d = start.astimezone(UTC).date()
    while not _is_working_day(d):
        d += dt.timedelta(days=1)
    n = 1
    while n < 4:
        d += dt.timedelta(days=1)
        if _is_working_day(d):
            n += 1
    return dt.datetime.combine(d, dt.time(23, 59, 59), tzinfo=UTC)


def ensure_window() -> None:
    """The first busy interval opens the window; it is recorded once and never moved."""
    if not any(e["ev"] == "window" for e in read_events()):
        _append({"ev": "window"})


def deadline(events: list[dict], now: float | None = None) -> dt.datetime:
    """End of the fourth working day after the window opened (before any interval: counted from now)."""
    override = os.environ.get("A2_DEADLINE_UTC")
    if override:
        return dt.datetime.fromisoformat(override.replace("Z", "+00:00")).astimezone(
            UTC
        )
    opened = next((e["t"] for e in events if e["ev"] == "window"), now or time.time())
    return fourth_working_day_end(dt.datetime.fromtimestamp(opened, UTC))


def status(now: float | None = None) -> dict:
    now = time.time() if now is None else now
    ev = read_events()
    used = busy_seconds(ev, now)
    dl = deadline(ev, now)
    return {
        "busy_hours": round(used / 3600, 4),
        "max_busy_hours": max_busy_seconds() / 3600,
        "deadline_utc": dl.isoformat(),
        "seconds_to_deadline": round(dl.timestamp() - now),
        "exhausted": used >= max_busy_seconds() or now >= dl.timestamp(),
        "intervals": len(intervals(ev, now)),
    }


def check() -> dict:
    s = status()
    if s["exhausted"]:
        raise BudgetExhausted(f"A2 budget exhausted: {s}")
    return s


@contextlib.contextmanager
def interval(
    name: str,
    on_exhausted: Callable[[], None] | None = None,
    idle_check: bool = False,
) -> Iterator[None]:
    """Record a busy interval. Refuses to start when the budget is spent; a watchdog thread
    heartbeats and, when the budget runs out mid-interval, calls ``on_exhausted`` (which must
    release the GPU, for example by killing the server) and records the stop."""
    check()
    if idle_check:
        require_idle()
    ensure_window()
    global _active
    with _active_lock:
        _active += 1
    iid = f"{os.getpid()}-{time.time_ns()}"
    _append({"ev": "start", "id": iid, "name": name})
    stop = threading.Event()
    tripped: list[bool] = []

    def watch() -> None:
        while not stop.wait(HEARTBEAT_S):
            _append({"ev": "beat", "id": iid})
            if status()["exhausted"] and not tripped:
                tripped.append(True)
                _append({"ev": "budget_stop", "id": iid, "name": name})
                if on_exhausted:
                    on_exhausted()

    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join(timeout=5)
        _append({"ev": "stop", "id": iid, "name": name})
        with _active_lock:
            _active -= 1
    if tripped:
        raise BudgetExhausted(f"A2 budget exhausted during {name}")


def _smi(query: str) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", *query.split(), "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [
        [c.strip() for c in line.split(",")]
        for line in out.splitlines()
        if line.strip()
    ]


def parse_gpu_state(gpus: list[list[str]], apps: list[list[str]]) -> dict:
    return {
        "mem_used_mib": [int(g[0]) for g in gpus],
        "util_percent": [int(g[1]) for g in gpus],
        "compute_processes": [{"pid": a[0], "name": a[1]} for a in apps if a and a[0]],
    }


def gpu_state() -> dict:
    return parse_gpu_state(
        _smi("--query-gpu=memory.used,utilization.gpu"),
        _smi("--query-compute-apps=pid,process_name"),
    )


def is_idle(
    state: dict, mem_limit_mib: int, allow_pids: frozenset = frozenset()
) -> bool:
    """Idle: no compute process outside ``allow_pids`` and memory in use <= the limit.

    ``allow_pids`` (``A2_IDLE_ALLOW_PIDS``) is for a shared box whose resident service is drained and
    baselined: those pids are expected, and ``A2_IDLE_MEM_MIB`` is set to their baseline.
    """
    others = [p for p in state["compute_processes"] if p["pid"] not in allow_pids]
    return not others and max(state["mem_used_mib"], default=0) <= mem_limit_mib


def without_own_process(state: dict, own_pid: str, own_mib: int) -> dict:
    """``state`` as seen by a case that runs in this process: its own CUDA context (an op test) is not
    another owner's work, so neither its pid nor its memory counts against the idle gate."""
    procs = [p for p in state["compute_processes"] if p["pid"] != own_pid]
    if len(procs) == len(state["compute_processes"]):
        return state
    return {
        **state,
        "compute_processes": procs,
        "mem_used_mib": [max(m - own_mib, 0) for m in state["mem_used_mib"]],
        "own_pid_excluded": own_pid,
    }


def gpu_idle() -> tuple[bool, dict]:
    """Idle = no compute process other than this one and memory in use beyond this process's own
    <= A2_IDLE_MEM_MIB (default 512). Utilization is recorded only."""
    state, own = gpu_state(), str(os.getpid())
    if any(p["pid"] == own for p in state["compute_processes"]):
        mib = sum(
            int(float(m))
            for p, m in _smi("--query-compute-apps=pid,used_memory")
            if p == own
        )
        state = without_own_process(state, own, mib)
    allow = frozenset(filter(None, os.environ.get("A2_IDLE_ALLOW_PIDS", "").split(",")))
    return is_idle(state, int(os.environ.get("A2_IDLE_MEM_MIB", "512")), allow), state


def require_idle(wait_s: float | None = None) -> dict:
    """Wait up to ``wait_s`` (``A2_IDLE_WAIT_S``, default 90) for the GPU to be idle, for example while a
    previous server releases its memory, else raise."""
    wait_s = float(os.environ.get("A2_IDLE_WAIT_S", "90")) if wait_s is None else wait_s
    end = time.time() + wait_s
    while True:
        ok, state = gpu_idle()
        if ok:
            _append({"ev": "idle_ok", "state": state})
            return state
        if time.time() >= end:
            _append({"ev": "idle_refused", "state": state})
            raise GpuNotIdle(f"GPU is not idle: {state}")
        time.sleep(3)


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1))
    elif (
        cmd == "report"
    ):  # per-interval evidence: one line per busy interval, with the merged total
        now = time.time()
        ev = read_events()
        rows = [
            {"name": n, "start": s0, "stop": s1, "seconds": round(s1 - s0, 3)}
            for s0, s1, n in sorted(intervals(ev, now))
        ]
        stops = [e["name"] for e in ev if e["ev"] == "budget_stop"]
        print(
            json.dumps(
                {**status(now), "busy_intervals": rows, "budget_stops": stops}, indent=1
            )
        )
    elif cmd == "check":  # exit 0 while budget remains, 4 when spent
        s = status()
        print(json.dumps(s))
        sys.exit(4 if s["exhausted"] else 0)
    elif cmd == "idle":  # exit 0 when idle, 5 when not
        ok, state = gpu_idle()
        print(json.dumps({"idle": ok, **state}))
        sys.exit(0 if ok else 5)
    elif (
        cmd == "hold"
    ):  # budget.py hold NAME -- COMMAND ...: run a command as a busy interval
        import signal

        name, argv = sys.argv[2], sys.argv[4:]
        if sys.argv[3] != "--" or not argv:
            sys.exit("usage: budget.py hold NAME -- COMMAND [ARGS...]")
        try:
            require_idle()
        except GpuNotIdle as e:
            print(e)
            sys.exit(5)
        proc = subprocess.Popen(argv, start_new_session=True)

        def release() -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)

        try:
            with interval(f"hold:{name}", on_exhausted=release):
                rc = proc.wait()
        except BudgetExhausted as e:
            print(e)
            sys.exit(4)
        sys.exit(rc)
    else:
        sys.exit(f"unknown command {cmd}")
