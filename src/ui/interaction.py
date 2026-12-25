"""Edit-mode prompting: the tool, the prompts, the worker requests, the preview.

The user picks a tool (Point, Box or Text). Point: a left click adds a point or
cycles the point under it. Box: a right drag draws the box. Text: a query typed
in the side panel. Points and the box form one tracker request; a text query
or "Find similar" (the box as an exemplar) is a detector request.

Requests go to the model worker on the ``prompt`` channel, so a newer request
replaces a queued one. Each carries a token; a result whose token is not the
latest is dropped (after a new prompt, Esc, or a class or image change). The
shown preview stays until the new one arrives and keeps its own prompt, so an
accepted area is recorded with the prompt that produced it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PyQt5.QtCore import QRectF

from ..core.prompts import (
    EXEMPLAR,
    TEXT,
    PromptPreview,
    Prompts,
    detect_preview,
    track_preview,
)

if TYPE_CHECKING:
    from .main_window import MainWindow

POINT, BOX, TEXT_TOOL = "point", "box", "text"
TOOLS = (POINT, BOX, TEXT_TOOL)
HIT_RADIUS_PX = 10  # screen pixels, matches the drawn ring
CHANNEL = "prompt"


class PromptController:
    """Prompting state of the window's edit mode.

    Args:
        window: The main window (session, worker, config, view, status bar).
    """

    def __init__(self, window: MainWindow):
        self.window = window
        self.tool = POINT
        self.prompts = Prompts()
        self.preview: PromptPreview | None = None
        self.token = 0

    # ------------------------------------------------------------------ state
    def clear(self) -> None:
        """Forget the prompts and the preview; drop pending results."""
        self.prompts.clear()
        self.preview = None
        self._new_token()

    def _new_token(self) -> None:
        """Invalidate every pending request."""
        self.token += 1
        if self.window.worker is not None:
            self.window.worker.cancel(CHANNEL)

    def has_state(self) -> bool:
        """True if there are prompts or a preview (what Esc clears)."""
        return self.preview is not None or not self.prompts.is_empty()

    def cycle(self, step: int) -> bool:
        """Show the next or previous preview variant; False without a preview."""
        if self.preview is None:
            return False
        self.preview.cycle(step)
        return True

    def drop(self, decided) -> None:
        """Remove decided areas; clear everything when none is left."""
        if self.preview is None:
            return
        self.preview.drop(decided)
        if not self.preview.areas:
            self.clear()

    # ------------------------------------------------------------------ gestures
    def click(self, x: float, y: float) -> None:
        """Point tool: add a point at ``(x, y)`` or cycle the one under it."""
        if not self._can_prompt(x, y):
            return
        self.prompts.click(x, y, HIT_RADIUS_PX / self.window.view.zoom())
        self.request_track()

    def set_box(self, rect: QRectF) -> None:
        """Box tool: the box from a right drag, clipped to the image."""
        session = self.window.session
        height, width = session.shape
        x1, y1 = max(rect.left(), 0.0), max(rect.top(), 0.0)
        x2, y2 = min(rect.right(), float(width)), min(rect.bottom(), float(height))
        if x2 - x1 < 1 or y2 - y1 < 1:
            return
        window = np.s_[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))]
        if session.layers.ignore_artifact[window].all():
            self.window.notify("The box is inside the ignored-artifact region")
            return
        if not self._model_ready():
            return
        self.prompts.box = (x1, y1, x2, y2)
        self.request_track()

    def remove_box(self) -> None:
        """Forget the box (the points stay)."""
        self.prompts.box = None
        self.request_track()

    def request_track(self) -> None:
        """Ask the tracker for the current points and box (or clear the preview)."""
        self._new_token()
        if not self.prompts.is_ready():
            self.preview = None
            return
        request = self.prompts.request()
        self._submit("track", request, points=request["points"], box=request["box"])

    def run_text(self, text: str) -> None:
        """Find all matches of a text query; clears the points and the box."""
        text = text.strip()
        if not text or not self._model_ready():
            return
        self.prompts.clear()
        self._new_token()
        self._submit("detect", {"prompt": text}, text=text)

    def find_similar(self) -> None:
        """Use the box as an exemplar: find all similar objects; clears the points."""
        if self.prompts.box is None or not self._model_ready():
            return
        self.prompts.points = []
        self._new_token()
        box = self.prompts.request()["box"]
        self._submit("detect", {"box": box}, box=box)

    def _submit(self, kind: str, prompt: dict, **args) -> None:
        """Send a request with the current token."""
        window, session = self.window, self.window.session
        cfg = window.cfg
        window.worker.submit(
            kind,
            self.token,
            channel=CHANNEL,
            key=session.stem,
            rgb=session.rgb,
            det_threshold=cfg.det_threshold,
            mask_threshold=cfg.mask_threshold,
            prompt=prompt,
            **args,
        )

    def _can_prompt(self, x: float, y: float) -> bool:
        """The model is ready and ``(x, y)`` is not ignored."""
        if self.window.session.layers.ignore_artifact[int(y), int(x)]:
            self.window.notify("This area is an ignored artifact: it is never labelled")
            return False
        return self._model_ready()

    def _model_ready(self) -> bool:
        """True if SAM3 can run; otherwise say why."""
        window = self.window
        if window.model_ready and window.worker is not None:
            return True
        window.notify(window.model_error or "SAM3 is still loading")
        return False

    # ------------------------------------------------------------------ results
    def on_result(self, kind: str, token: int, payload: dict) -> bool:
        """Turn a current result into the preview.

        Returns:
            True if the preview changed (the window redraws).
        """
        if token != self.token or self.window.session is None:
            return False
        result, request = payload["result"], payload["request"]
        ignore_artifact = self.window.session.layers.ignore_artifact
        if kind == "track":
            self.preview = track_preview(
                result.masks, result.iou, ignore_artifact, request["prompt"]
            )
        else:
            op_type = TEXT if request.get("text") is not None else EXEMPLAR
            self.preview = detect_preview(
                op_type,
                result.instances,
                result.semantic,
                request["mask_threshold"],
                ignore_artifact,
                request["prompt"],
            )
        if not any(self.preview.variants):
            self.preview = None
            self.window.notify("Nothing found")
        return True

    def on_failed(self, token: int) -> bool:
        """A request failed; True if it was the current one."""
        return token == self.token
