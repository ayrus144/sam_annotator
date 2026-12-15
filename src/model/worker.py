"""Background inference thread. The GUI thread never runs the model.

Jobs are queued with a *generation* token chosen by the UI (bumped on image switch
or a new prompt); results carry it back so the UI can drop stale ones. A job
submitted on a *channel* replaces any not-yet-started job of the same channel
(rapid re-prompting). Prefetch jobs (encode the next image) run only when nothing
else is waiting.

This module does not import torch: the engine is built by a factory inside the
``load`` job, so the slow torch import runs on the worker thread, never on the
GUI thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from PyQt5.QtCore import QThread, pyqtSignal

from ..core.dataset import load_rgb

if TYPE_CHECKING:
    from .sam3_engine import Sam3Engine

BUSY_TEXT = {
    "load": "Loading SAM3...",
    "encode": "Reading image...",
    "auto_label": "Auto labelling...",
    "detect": "Finding objects...",
    "track": "Segmenting...",
}
STOP_TIMEOUT_MS = 30000
log = logging.getLogger(__name__)


@dataclass
class Job:
    """One queued request.

    Attributes:
        kind: ``load``, ``encode``, ``auto_label``, ``detect`` or ``track``.
        gen: Generation token echoed in the result.
        channel: Jobs on the same channel replace each other while queued.
        prefetch: Low-priority job without result or busy signals.
        args: Job arguments.
    """

    kind: str
    gen: int = 0
    channel: str | None = None
    prefetch: bool = False
    args: dict[str, Any] = field(default_factory=dict)


class ModelWorker(QThread):
    """Runs a ``Sam3Engine`` on its own thread; talks to the UI through signals.

    The first job must be ``load``: it builds the engine with ``engine_factory``
    (which imports torch), loads the weights and caches the prompt features.

    Signals:
        loaded(DeviceInfo): The model is ready.
        load_failed(str): The model (or torch itself) could not be loaded.
        result(str, int, dict): ``kind``, ``gen`` and the payload of a job.
        failed(str, int, str): ``kind``, ``gen`` and an error message.
        busy(bool, str): Whether a foreground job runs, and what it does.
        notice(str): A message for the user, e.g. the CPU fallback.
        progress(str): Progress text of a long job (also the load stages).

    Args:
        engine_factory: Builds the engine; called on the worker thread.
        parent: Optional Qt parent.
    """

    loaded = pyqtSignal(object)
    load_failed = pyqtSignal(str)
    result = pyqtSignal(str, int, object)
    failed = pyqtSignal(str, int, str)
    busy = pyqtSignal(bool, str)
    notice = pyqtSignal(str)
    progress = pyqtSignal(str)

    def __init__(self, engine_factory: Callable[[], Sam3Engine], parent=None):
        super().__init__(parent)
        self.engine_factory = engine_factory
        self.engine: Sam3Engine | None = None
        self.ready = False
        self._jobs: deque[Job] = deque()
        self._prefetch: deque[Job] = deque()
        self._condition = threading.Condition()
        self._stopping = False
        self._handlers = {
            "load": self._load,
            "encode": self._encode,
            "auto_label": self._auto_label,
            "detect": self._detect,
            "track": self._track,
        }

    # ------------------------------------------------------------------ GUI-thread API
    def submit(
        self,
        kind: str,
        gen: int = 0,
        channel: str | None = None,
        prefetch: bool = False,
        **args,
    ) -> None:
        """Queue a job.

        Args:
            kind: The job kind.
            gen: Generation token echoed in the result.
            channel: Replace queued jobs of this channel.
            prefetch: Run only when idle; only the latest prefetch is kept.
            **args: Job arguments (``key``, ``rgb``, prompts, ...).
        """
        job = Job(kind, gen, channel, prefetch, args)
        with self._condition:
            if prefetch:
                self._prefetch.clear()
                self._prefetch.append(job)
            else:
                self._drop_channel(channel)
                self._jobs.append(job)
            self._condition.notify()

    def cancel(self, channel: str) -> None:
        """Drop the queued (not yet started) jobs of ``channel``."""
        with self._condition:
            self._drop_channel(channel)

    def _drop_channel(self, channel: str | None) -> None:
        """Remove queued jobs of ``channel``; caller holds the lock."""
        if channel is not None:
            self._jobs = deque(job for job in self._jobs if job.channel != channel)

    def stop(self) -> None:
        """Drop all queued jobs and wait for the running one to finish."""
        with self._condition:
            self._stopping = True
            self._jobs.clear()
            self._prefetch.clear()
            self._condition.notify()
        self.wait(STOP_TIMEOUT_MS)

    # ------------------------------------------------------------------ worker thread
    def run(self) -> None:
        """Thread loop: run jobs until ``stop``."""
        while job := self._next_job():
            if not job.prefetch:
                self.busy.emit(True, BUSY_TEXT.get(job.kind, "Working..."))
            try:
                self._run_job(job)
            finally:
                with self._condition:
                    idle = not self._jobs
                if not job.prefetch and idle:
                    self.busy.emit(False, "")

    def _next_job(self) -> Job | None:
        """Block until a job is queued; None once stopping."""
        with self._condition:
            while not self._stopping and not self._jobs and not self._prefetch:
                self._condition.wait()
            if self._stopping:
                return None
            return self._jobs.popleft() if self._jobs else self._prefetch.popleft()

    def _run_job(self, job: Job) -> None:
        """Run one job and report its outcome; never raises."""
        start = time.perf_counter()
        try:
            if job.kind != "load" and not self.ready:
                raise RuntimeError("model not loaded")
            handler = self._handlers.get(job.kind)
            if handler is None:
                raise ValueError(f"unknown job {job.kind}")
            payload = handler(job)
        except Exception as exc:  # report, keep the thread alive
            if job.kind == "load":  # a missing torch DLL, bad weights...
                log.exception("SAM3 could not be loaded")
                self.load_failed.emit(_load_error_text(exc))
                return
            log.exception("%s job failed", job.kind)
            if not job.prefetch:
                self.failed.emit(job.kind, job.gen, f"{type(exc).__name__}: {exc}")
            return
        if payload is None:
            return
        payload["seconds"] = time.perf_counter() - start
        log.info("%s done in %.2f s", job.kind, payload["seconds"])
        self.result.emit(job.kind, job.gen, payload)

    def _notice(self, message: str) -> None:
        """Engine notice (e.g. the CPU fallback): log it and tell the UI."""
        log.warning(message)
        self.notice.emit(message)

    # ------------------------------------------------------------------ job handlers
    def _load(self, job: Job) -> None:
        """Build the engine, load the model and cache the class prompt features."""
        self.progress.emit("Importing PyTorch...")
        self.engine = self.engine_factory()
        self.engine.on_notice = self._notice
        self.progress.emit("Loading the SAM3 weights...")
        start = time.perf_counter()
        info = self.engine.load()
        self.progress.emit("Preparing the class prompts...")
        self.engine.prepare_texts(job.args.get("prompts", []))
        load_seconds = info.timings.get("load_s", 0)
        info.timings["text_features_s"] = time.perf_counter() - start - load_seconds
        self.ready = True
        log.info(
            "SAM3 ready on %s (%s); timings: %s",
            info.device,
            info.name,
            {name: round(seconds, 2) for name, seconds in info.timings.items()},
        )
        if info.note:
            log.warning(info.note)
        self.loaded.emit(info)

    def _encode(self, job: Job) -> dict[str, Any] | None:
        """Encode an image given as ``rgb`` or ``path``."""
        key = job.args["key"]
        if not self.engine.has_image(key):
            rgb = job.args.get("rgb")
            self.engine.encode(
                key, rgb if rgb is not None else load_rgb(job.args["path"])
            )
        return None if job.prefetch else {"key": key}

    def _auto_label(self, job: Job) -> dict[str, Any]:
        """Disjoint mask of every class; ``classes`` are plain dicts from the UI."""
        from .sam3_engine import ClassPrompt  # torch is loaded by now

        key = self._ensure_encoded(job)
        classes = [ClassPrompt(**c) for c in job.args["classes"]]
        masks = self.engine.auto_label(
            key,
            classes,
            progress=lambda index, total, name: self.progress.emit(
                f"Auto label: {name} ({index + 1}/{total})"
            ),
        )
        return {"key": key, "masks": masks}

    def _detect(self, job: Job) -> dict[str, Any]:
        """Text or exemplar query."""
        key = self._ensure_encoded(job)
        result = self.engine.detect(
            key,
            text=job.args.get("text"),
            box=job.args.get("box"),
            det_threshold=job.args["det_threshold"],
            mask_threshold=job.args["mask_threshold"],
        )
        return {"key": key, "result": result, "request": _request(job)}

    def _track(self, job: Job) -> dict[str, Any]:
        """Point/box query."""
        key = self._ensure_encoded(job)
        result = self.engine.track(
            key, points=job.args.get("points", ()), box=job.args.get("box")
        )
        return {"key": key, "result": result, "request": _request(job)}

    def _ensure_encoded(self, job: Job) -> str:
        """Encode the job's image if needed (e.g. after an OOM fallback)."""
        key = job.args["key"]
        self.engine.encode(key, job.args["rgb"])
        return key


def _load_error_text(exc: Exception) -> str:
    """Message for a failed ``load`` job.

    ``ModelLoadError`` messages are written for the user. It is matched by name
    because importing ``sam3_engine`` here would import torch, which may be the
    very thing that failed.
    """
    if type(exc).__name__ == "ModelLoadError":
        return str(exc)
    return f"The model runtime could not be started:\n{type(exc).__name__}: {exc}"


def _request(job: Job) -> dict[str, Any]:
    """The job arguments echoed to the UI, without the image."""
    return {k: v for k, v in job.args.items() if k != "rgb"}
