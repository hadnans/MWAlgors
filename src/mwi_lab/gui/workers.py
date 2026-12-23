"""Thread-safe background task infrastructure for the PySide6 GUI.

Design rules (see docs/AI_PROJECT_REVIEW.md):
- Worker code never touches widgets. It only calls the engine and returns a value.
- Results, errors and progress are delivered on the GUI thread through
  :class:`TaskDispatcher`, a QObject that lives in the main thread. Signals emitted
  from the pool thread therefore arrive via queued connections.
- Workers and their signal objects are kept alive in ``_workers`` with
  ``setAutoDelete(False)`` until ``_finish`` completes on the GUI thread,
  so neither Python GC nor Qt C++ destroys a worker mid-emit.
- Triggering widgets (buttons) are disabled on submit and re-enabled in ``_finish``.
- Optional generation checking discards stale results if a newer dataset was loaded
  while the worker was running.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence
import inspect
import itertools
import threading
import time
import traceback

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import QWidget

from mwi_lab.logging_config import get_logger

_log = get_logger("gui.workers")


class TaskCancelled(Exception):
    """Raised inside a task when its cancel flag has been set."""


@dataclass
class TaskContext:
    """Handed to task functions that accept a ``task_context`` keyword argument."""

    task_id: int
    cancel_event: threading.Event
    _progress: Callable[[int, str], None]

    def progress(self, percent: int, message: str = "") -> None:
        """Report progress (0-100). Thread-safe: forwarded through a Qt signal."""
        self._progress(int(percent), str(message))

    def check_cancelled(self) -> None:
        """Raise :class:`TaskCancelled` if the user requested cancellation."""
        if self.cancel_event.is_set():
            raise TaskCancelled()


class WorkerSignals(QObject):
    started = Signal()
    finished = Signal(object)
    error = Signal(str)
    progress = Signal(int, str)
    # Internal: carry the task id so the dispatcher can route on the GUI thread.
    routed_finished = Signal(int, object)
    routed_error = Signal(int, str)
    routed_progress = Signal(int, int, str)


class TaskWorker(QRunnable):
    """Execute a scientific callable in a pool thread. Never touches widgets."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        self.task_id: int = -1
        self.cancel_event = threading.Event()
        # Keep lifetime controlled strictly by TaskDispatcher._workers on the GUI thread
        self.setAutoDelete(False)

    def _accepts_context(self) -> bool:
        try:
            return "task_context" in inspect.signature(self.fn).parameters
        except (TypeError, ValueError):
            return False

    @Slot()
    def run(self) -> None:
        self.signals.started.emit()
        try:
            kwargs = dict(self.kwargs)
            if self._accepts_context():
                kwargs["task_context"] = TaskContext(
                    task_id=self.task_id,
                    cancel_event=self.cancel_event,
                    _progress=lambda p, m: (
                        self.signals.progress.emit(p, m),
                        self.signals.routed_progress.emit(self.task_id, p, m),
                    ),
                )
            res = self.fn(*self.args, **kwargs)
            if self.cancel_event.is_set():  # most tasks cannot stop midway: drop the late result
                raise TaskCancelled()
            self.signals.finished.emit(res)
            self.signals.routed_finished.emit(self.task_id, res)
        except TaskCancelled:
            self.signals.error.emit("Cancelled")
            self.signals.routed_error.emit(self.task_id, "__cancelled__")
        except Exception as exc:  # noqa: BLE001 - every failure must reach the GUI, never crash the pool
            tb = traceback.format_exc()
            msg = f"{exc}\n\n{tb}"
            self.signals.error.emit(msg)
            self.signals.routed_error.emit(self.task_id, msg)


@dataclass
class TaskRecord:
    """Book-keeping for one submitted task (feeds the Task Manager dock)."""

    task_id: int
    label: str
    status: str = "running"  # running | done | error | cancelled | stale
    progress: int = 0
    message: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    error: str = ""


class TaskDispatcher(QObject):
    """GUI-thread owner of all background tasks. Create it on the main thread."""

    task_started = Signal(int, str)
    task_progress = Signal(int, int, str)
    task_finished = Signal(int, str)  # (task_id, final status)

    def __init__(self, pool: Optional[QThreadPool] = None, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.pool = pool or QThreadPool.globalInstance()
        self._ids = itertools.count(1)
        self._workers: dict[int, TaskWorker] = {}
        self._callbacks: dict[
            int,
            tuple[
                Optional[Callable[[Any], None]],
                Optional[Callable[[str], None]],
                Optional[Callable[[int, str], None]],
            ],
        ] = {}
        self._disabled_widgets: dict[int, list[QWidget]] = {}
        self._generation_guards: dict[int, tuple[Callable[[], int], int]] = {}
        self.records: dict[int, TaskRecord] = {}

    def submit(
        self,
        fn: Callable[..., Any],
        on_done: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[int, str], None]] = None,
        label: str = "task",
        trigger_widgets: Optional[Sequence[QWidget]] = None,
        generation_fn: Optional[Callable[[], int]] = None,
        expected_generation: Optional[int] = None,
    ) -> int:
        """Run ``fn`` in the pool. Callbacks are invoked on the GUI thread."""
        worker = TaskWorker(fn)
        tid = next(self._ids)
        worker.task_id = tid
        worker.signals.routed_finished.connect(self._on_finished)
        worker.signals.routed_error.connect(self._on_error)
        worker.signals.routed_progress.connect(self._on_progress)
        self._workers[tid] = worker
        self._callbacks[tid] = (on_done, on_error, on_progress)

        disabled: list[QWidget] = []
        for w in trigger_widgets or ():
            if w is not None and w.isEnabled():
                w.setEnabled(False)
                disabled.append(w)
        if disabled:
            self._disabled_widgets[tid] = disabled

        if generation_fn is not None and expected_generation is not None:
            self._generation_guards[tid] = (generation_fn, int(expected_generation))

        self.records[tid] = TaskRecord(task_id=tid, label=label)
        _log.info("task %d started: %s", tid, label)
        self.task_started.emit(tid, label)
        self.pool.start(worker)
        return tid

    def cancel(self, task_id: int) -> None:
        w = self._workers.get(task_id)
        if w is not None:
            w.cancel_event.set()

    def cancel_all(self) -> None:
        for w in self._workers.values():
            w.cancel_event.set()

    def active_count(self) -> int:
        return len(self._workers)

    def wait_all(self, timeout_s: float = 60.0) -> bool:
        """Block (processing events) until all tasks finished. For tests and shutdown."""
        from PySide6.QtCore import QCoreApplication

        t0 = time.time()
        while self._workers and time.time() - t0 < timeout_s:
            QCoreApplication.processEvents()
            time.sleep(0.005)
        QCoreApplication.processEvents()
        return not self._workers

    def _finish(self, tid: int, status: str) -> tuple[Any, Any, Any]:
        self._workers.pop(tid, None)
        cbs = self._callbacks.pop(tid, (None, None, None))
        for w in self._disabled_widgets.pop(tid, []):
            try:
                w.setEnabled(True)
            except RuntimeError:
                pass
        rec = self.records.get(tid)
        if rec is not None:
            rec.status = status
            rec.finished_at = time.time()
            if status == "done":
                rec.progress = 100
        return cbs

    def _is_stale(self, tid: int) -> bool:
        guard = self._generation_guards.pop(tid, None)
        if guard is None:
            return False
        fn, expected = guard
        try:
            return int(fn()) != expected
        except Exception:  # noqa: BLE001
            return False

    @Slot(int, object)
    def _on_finished(self, tid: int, result: Any) -> None:
        stale = self._is_stale(tid)
        status = "stale" if stale else "done"
        on_done, _, _ = self._finish(tid, status)
        if stale:
            _log.info("task %d discarded (stale dataset generation)", tid)
            self.task_finished.emit(tid, "stale")
            return
        _log.info("task %d finished", tid)
        try:
            if on_done is not None:
                on_done(result)
        finally:
            self.task_finished.emit(tid, "done")

    @Slot(int, str)
    def _on_error(self, tid: int, msg: str) -> None:
        self._generation_guards.pop(tid, None)
        status = "cancelled" if msg == "__cancelled__" else "error"
        _, on_error, _ = self._finish(tid, status)
        rec = self.records.get(tid)
        if rec is not None:
            rec.error = "" if status == "cancelled" else msg
        if status == "error":
            _log.error("task %d failed: %s", tid, msg)
        else:
            _log.info("task %d cancelled", tid)
        try:
            if on_error is not None:
                on_error("Cancelled by user." if status == "cancelled" else msg)
        finally:
            self.task_finished.emit(tid, status)

    @Slot(int, int, str)
    def _on_progress(self, tid: int, pct: int, msg: str) -> None:
        rec = self.records.get(tid)
        if rec is not None:
            rec.progress, rec.message = pct, msg
        cb = self._callbacks.get(tid, (None, None, None))[2]
        if cb is not None:
            cb(pct, msg)
        self.task_progress.emit(tid, pct, msg)
