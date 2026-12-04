from __future__ import annotations

import errno
import json
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from local_rag_backend.core.errors import WriteLockTimeoutError
from local_rag_backend.infrastructure.concurrency.locks import write_lock
from local_rag_backend.infrastructure.concurrency.locks.file_lock import exclusive_file_lock
from local_rag_backend.infrastructure.concurrency.locks.write_lock import _exclusive_file_lock


def test_exclusive_file_lock_fails_closed_when_os_locking_is_unavailable(tmp_path, monkeypatch):
    def _raise_lock_error(*_args, **_kwargs):
        raise OSError("locking unavailable")

    monkeypatch.setitem(
        sys.modules,
        "fcntl",
        SimpleNamespace(LOCK_EX=1, LOCK_UN=2, flock=_raise_lock_error),
    )
    monkeypatch.setitem(
        sys.modules,
        "msvcrt",
        SimpleNamespace(LK_LOCK=1, LK_UNLCK=0, locking=_raise_lock_error),
    )

    with (
        pytest.raises(RuntimeError, match="Unable to acquire multi-store write lock"),
        _exclusive_file_lock(tmp_path / "write.lock"),
    ):
        pass


def _windows_lock_modules(monkeypatch, *, busy_attempts: int) -> list[int]:
    """Simulate a Windows runtime: no fcntl, and msvcrt reports EACCES while the lock is held."""
    calls: list[int] = []

    def _locking(_fd, mode, _nbytes):
        calls.append(mode)
        if mode == 2 and len([m for m in calls if m == 2]) <= busy_attempts:
            raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setitem(
        sys.modules,
        "msvcrt",
        SimpleNamespace(LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=0, locking=_locking),
    )
    return calls


def test_exclusive_file_lock_waits_for_windows_contention(tmp_path, monkeypatch):
    calls = _windows_lock_modules(monkeypatch, busy_attempts=3)

    with exclusive_file_lock(
        tmp_path / "write.lock", error_message="lock unavailable", timeout_s=5.0, poll_s=0.001
    ):
        pass

    assert calls.count(2) == 4
    assert calls[-1] == 0


def test_exclusive_file_lock_times_out_on_persistent_windows_contention(tmp_path, monkeypatch):
    _windows_lock_modules(monkeypatch, busy_attempts=10**9)

    with (
        pytest.raises(WriteLockTimeoutError, match="lock unavailable"),
        exclusive_file_lock(
            tmp_path / "write.lock", error_message="lock unavailable", timeout_s=0.05, poll_s=0.001
        ),
    ):
        pass


def test_multi_store_write_lock_uses_coordination_dir(tmp_path, monkeypatch):
    captured: list[object] = []

    @contextmanager
    def _fake_lock(path, *, timeout_s: float = 30.0, poll_s: float = 0.05):
        captured.append(path)
        yield

    monkeypatch.setattr(write_lock, "_exclusive_file_lock", _fake_lock, raising=True)

    with write_lock.multi_store_write_lock(coordination_dir=tmp_path):
        pass

    assert captured == [tmp_path / ".rag_multi_store_write.lock"]


def test_multi_store_write_lock_records_wait_and_hold_metrics(tmp_path, monkeypatch):
    metrics_path = tmp_path / "lock_metrics.ndjson"

    @contextmanager
    def _fake_lock(path, *, timeout_s: float = 30.0, poll_s: float = 0.05):
        _ = path, timeout_s, poll_s
        yield

    mono = iter([10.0, 10.0, 10.0, 10.2, 10.2, 10.7])
    monkeypatch.setattr(write_lock, "_exclusive_file_lock", _fake_lock, raising=True)
    monkeypatch.setattr(write_lock.time, "monotonic", lambda: next(mono), raising=True)
    monkeypatch.setattr(write_lock.time, "time", lambda: 123.0, raising=True)

    with write_lock.multi_store_write_lock(coordination_dir=tmp_path, metrics_path=metrics_path):
        pass

    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["acquired", "released"]
    assert rows[0]["wait_ms"] == pytest.approx(200.0, abs=0.001)
    assert rows[1]["hold_ms"] == pytest.approx(500.0, abs=0.001)


def test_multi_store_write_lock_records_released_and_failed_on_exception(tmp_path, monkeypatch):
    metrics_path = tmp_path / "lock_metrics_error.ndjson"

    @contextmanager
    def _fake_lock(path, *, timeout_s: float = 30.0, poll_s: float = 0.05):
        _ = path, timeout_s, poll_s
        yield

    mono = iter([1.0, 1.0, 1.0, 1.1, 1.1, 1.6, 1.8])
    monkeypatch.setattr(write_lock, "_exclusive_file_lock", _fake_lock, raising=True)
    monkeypatch.setattr(write_lock.time, "monotonic", lambda: next(mono), raising=True)
    monkeypatch.setattr(write_lock.time, "time", lambda: 321.0, raising=True)

    with (
        pytest.raises(RuntimeError, match="boom"),
        write_lock.multi_store_write_lock(coordination_dir=tmp_path, metrics_path=metrics_path),
    ):
        raise RuntimeError("boom")

    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["acquired", "released", "failed"]
    assert rows[1]["hold_ms"] == pytest.approx(500.0, abs=0.001)
    assert rows[2]["wait_ms"] == pytest.approx(800.0, abs=0.001)


def test_multi_store_write_lock_times_out_while_waiting_for_local_lock(tmp_path):
    holder_ready = threading.Event()
    release_holder = threading.Event()

    def _hold_lock() -> None:
        with write_lock.multi_store_write_lock(coordination_dir=tmp_path):
            holder_ready.set()
            release_holder.wait(timeout=1)

    holder = threading.Thread(target=_hold_lock, daemon=True)
    holder.start()
    assert holder_ready.wait(timeout=1)
    started = time.monotonic()
    try:
        with (
            pytest.raises(WriteLockTimeoutError),
            write_lock.multi_store_write_lock(coordination_dir=tmp_path, timeout_s=0.05),
        ):
            pass
        assert time.monotonic() - started < 0.2
    finally:
        release_holder.set()
        holder.join(timeout=1)
    assert not holder.is_alive()


def test_multi_store_write_lock_passes_remaining_budget_to_file_lock(tmp_path, monkeypatch):
    remaining: list[float] = []

    class _SlowLocalLock:
        def acquire(self, *, timeout: float) -> bool:
            assert timeout <= 0.2
            time.sleep(0.06)
            return True

        def release(self) -> None:
            return None

    @contextmanager
    def _fake_file_lock(path, *, timeout_s: float, poll_s: float):
        _ = path, poll_s
        remaining.append(timeout_s)
        yield

    monkeypatch.setattr(write_lock, "_LOCAL_WRITE_LOCK", _SlowLocalLock())
    monkeypatch.setattr(write_lock, "_exclusive_file_lock", _fake_file_lock)
    with write_lock.multi_store_write_lock(coordination_dir=tmp_path, timeout_s=0.2):
        pass

    assert len(remaining) == 1
    assert 0.05 < remaining[0] < 0.17
