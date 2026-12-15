# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the A2 busy-interval ledger, idle predicate and stop control."""

from __future__ import annotations

import datetime as dt
import json
import threading
import time

import pytest

from tests.a2_parity import budget

UTC = dt.UTC


def ts(y, m, d, h=12):
    return dt.datetime(y, m, d, h, tzinfo=UTC)


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("A2_BUDGET_FILE", str(tmp_path / "budget.jsonl"))
    monkeypatch.delenv("A2_DEADLINE_UTC", raising=False)
    monkeypatch.delenv("A2_MAX_BUSY_HOURS", raising=False)


def test_overlapping_intervals_are_counted_once():
    ev = [
        {"ev": "start", "id": "a", "t": 0},
        {"ev": "start", "id": "b", "t": 10},
        {"ev": "stop", "id": "b", "t": 20},
        {"ev": "stop", "id": "a", "t": 100},
        {"ev": "start", "id": "c", "t": 200},
        {"ev": "stop", "id": "c", "t": 250},
    ]
    assert budget.busy_seconds(ev) == 150


def test_an_interval_left_open_by_a_crash_ends_at_its_last_heartbeat():
    ev = [
        {"ev": "start", "id": "a", "t": 0},
        {"ev": "beat", "id": "a", "t": 30},
        {"ev": "beat", "id": "a", "t": 60},
    ]
    assert budget.busy_seconds(ev, now=10_000) == 60


@pytest.mark.parametrize(
    "start,end",
    [
        (ts(2026, 12, 7), ts(2026, 12, 10)),  # Monday: Mon, Tue, Wed, Thu
        (ts(2026, 12, 9), ts(2026, 12, 14)),  # Wednesday: Wed, Thu, Fri, Mon
        (ts(2026, 12, 6), ts(2026, 12, 10)),  # Sunday opens on Monday
        (ts(2026, 12, 11), ts(2026, 12, 16)),  # Friday: Fri, Mon, Tue, Wed
    ],
)
def test_the_deadline_is_the_end_of_the_fourth_working_day(start, end):
    got = budget.fourth_working_day_end(start)
    assert got.date() == end.date() and (got.hour, got.minute) == (23, 59)


def test_the_window_opens_at_the_first_interval_and_is_not_moved():
    assert budget.status()["intervals"] == 0
    with budget.interval("first"):
        pass
    opened = [e["t"] for e in budget.read_events() if e["ev"] == "window"]
    with budget.interval("second"):
        pass
    assert [e["t"] for e in budget.read_events() if e["ev"] == "window"] == opened


def test_the_busy_hour_cap_refuses_a_new_interval(monkeypatch):
    budget._append({"ev": "window"})
    budget._append({"ev": "start", "id": "x", "name": "x"})
    time.sleep(0.05)
    budget._append({"ev": "stop", "id": "x", "name": "x"})
    monkeypatch.setenv("A2_MAX_BUSY_HOURS", str(0.01 / 3600))  # 10 ms
    with pytest.raises(budget.BudgetExhausted):
        budget.check()
    with pytest.raises(budget.BudgetExhausted), budget.interval("late"):
        pass


def test_the_deadline_refuses_a_new_interval(monkeypatch):
    monkeypatch.setenv("A2_DEADLINE_UTC", "2020-01-01T00:00:00Z")
    with pytest.raises(budget.BudgetExhausted):
        budget.check()


def test_the_watchdog_releases_the_gpu_when_the_budget_runs_out(monkeypatch):
    monkeypatch.setattr(budget, "HEARTBEAT_S", 0.05)
    monkeypatch.setenv("A2_MAX_BUSY_HOURS", str(0.2 / 3600))  # 200 ms
    released = threading.Event()
    with (
        pytest.raises(budget.BudgetExhausted),
        budget.interval("long", on_exhausted=released.set),
    ):
        assert released.wait(5), "the watchdog never called on_exhausted"
    assert any(e["ev"] == "budget_stop" for e in budget.read_events())


def test_a_process_free_gpu_showing_utilization_is_idle():
    state = budget.parse_gpu_state([["300", "24"]], [])
    assert budget.is_idle(state, 512)
    assert state["util_percent"] == [24]


def test_a_gpu_process_or_held_memory_is_not_idle():
    assert not budget.is_idle(
        budget.parse_gpu_state([["300", "0"]], [["1234", "python"]]), 512
    )
    assert not budget.is_idle(budget.parse_gpu_state([["9000", "0"]], []), 512)


def test_this_process_own_cuda_context_does_not_make_the_gpu_busy():
    held = budget.parse_gpu_state([["522", "0"]], [["276872", "python"]])
    mine = budget.without_own_process(held, "276872", 522)
    assert budget.is_idle(mine, 512) and mine["own_pid_excluded"] == "276872"
    other = budget.without_own_process(held, "1", 522)
    assert other is held and not budget.is_idle(other, 512)
    both = budget.parse_gpu_state(
        [["40522", "0"]], [["276872", "python"], ["9", "VLLM"]]
    )
    assert not budget.is_idle(budget.without_own_process(both, "276872", 522), 512)


def test_a_case_without_a_server_refuses_a_busy_gpu(monkeypatch):
    busy = budget.parse_gpu_state([["40000", "0"]], [["1", "python"]])
    monkeypatch.setattr(budget, "gpu_state", lambda: busy)
    monkeypatch.setenv("A2_IDLE_WAIT_S", "0")
    with pytest.raises(budget.GpuNotIdle), budget.interval("op test", idle_check=True):
        pass
    assert budget.active_intervals() == 0
    assert any(e["ev"] == "idle_refused" for e in budget.read_events())


def test_nested_intervals_track_the_active_count():
    with budget.interval("server"):
        assert budget.active_intervals() == 1
        with budget.interval("case"):
            assert budget.active_intervals() == 2
    assert budget.active_intervals() == 0


def test_hold_records_a_command_as_a_busy_interval(monkeypatch):
    import subprocess
    import sys

    if subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode != 0:
        pytest.skip("this host has no working nvidia-smi; hold shells out to it")
    monkeypatch.setattr(
        budget, "gpu_state", lambda: budget.parse_gpu_state([["0", "0"]], [])
    )
    out = subprocess.run(
        [
            sys.executable,
            "-P",
            budget.__file__,
            "hold",
            "arm",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        env={
            **__import__("os").environ,
            "A2_BUDGET_FILE": str(budget.ledger_path()),
            "A2_IDLE_WAIT_S": "0",
        },
        capture_output=True,
        text=True,
    )
    # real nvidia-smi: a busy shared GPU refuses (5), an idle one runs (0)
    assert out.returncode in (0, 5), out.stderr
    if out.returncode == 0:
        assert any(
            e["ev"] == "start" and e["name"] == "hold:arm" for e in budget.read_events()
        )


def test_report_lists_each_interval_with_its_duration(capsys, monkeypatch):
    import runpy
    import sys

    with budget.interval("tests/a2_parity/test_capture_gpu.py::test_c3"):
        time.sleep(0.05)
    monkeypatch.setattr(sys, "argv", [budget.__file__, "report"])
    runpy.run_path(budget.__file__, run_name="__main__")
    out = json.loads(capsys.readouterr().out)
    (row,) = out["busy_intervals"]
    assert row["name"].endswith("test_c3") and row["seconds"] >= 0.05
    assert out["budget_stops"] == [] and out["max_busy_hours"] == 24.0
