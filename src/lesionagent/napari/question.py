"""The agent's `ask_clinician` questions as cards with the answer buttons.

The tool thread blocks in `InteractiveClinician.ask` until `answered` is emitted (or the time is up):
  confirm       Yes / No / Unsure                               -> {"answer": "yes" | "no" | "unsure"}
  choose        one row per option (a click answers), Unsure    -> {"answer": option}
  click         click the lesion in that visit's panel          -> {"point": [z, y, x]} or absent
  verify_point  the proposed point, draggable in that panel     -> accept | moved (with the point) | absent
"""

from __future__ import annotations

import time

import numpy as np
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout

from .style import WARN, ClickableLabel, esc, fmt_s, named


class QuestionCard(QFrame):
    answered = Signal(object, dict)  # card, answer

    def __init__(self, q, strip, timeout: float):
        super().__init__()
        self.q, self.req, self.strip = q, q.request, strip
        self.t0, self.timeout = time.time(), timeout
        self.layer = self.panel = None
        self.setObjectName("ask")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)
        r = self.req
        kind = r.get("kind")
        head = QHBoxLayout()
        head.addWidget(QLabel(f"<b style='color:{WARN}'>Question</b>"))
        head.addStretch(1)
        self.clock = named(QLabel(""), "caption")
        self.clock.setToolTip("without an answer in this time, the agent decides")
        head.addWidget(self.clock)
        lay.addLayout(head)
        text = QLabel(r.get("question", ""))
        text.setTextFormat(Qt.PlainText)  # as the agent wrote it, with its quotes and line breaks
        text.setWordWrap(True)
        lay.addWidget(text)
        self.hint = named(QLabel(""), "muted")
        self.hint.setWordWrap(True)
        self.hint.setVisible(False)
        lay.addWidget(self.hint)
        self.comment = named(QLineEdit(), "comment")
        self.comment.setPlaceholderText("Comment (optional)")
        self.buttons = QVBoxLayout() if kind == "choose" else QHBoxLayout()
        self.buttons.setSpacing(4)
        foot = QHBoxLayout()  # the comment; beside it "Unsure" when the answers are rows
        foot.addWidget(self.comment, stretch=1)
        if kind == "confirm":
            for a in ("yes", "no", "unsure"):
                self._button(a.capitalize(), {"answer": a})
        elif kind == "choose":  # one row per option: a click on it is the answer
            for i, o in enumerate(r.get("options") or [], 1):
                row = named(ClickableLabel(f"<table cellspacing='0' cellpadding='0'><tr><td width='18'><b>{i}</b></td>"
                                           f"<td>{esc(o)}</td></tr></table>"), "option")  # fmt: skip
                row.setWordWrap(True)
                row.setAttribute(Qt.WA_Hover)
                row.setCursor(Qt.PointingHandCursor)
                row.clicked.connect(lambda a=o: self._answer({"answer": a}))
                self.buttons.addWidget(row)
            self._button("Unsure", {"answer": "unsure"}, row=foot)
        elif kind == "click":
            self._point_layer(None, f"Click the lesion in v{self._visit()}.")
            self.submit = self._button("Submit", None, self._submit_point)
            self._button("Absent", {"answer": "absent"})
            self._button("Unsure", {"answer": "unsure"})
        elif kind == "verify_point":
            self._point_layer(r.get("point"), f"Check the yellow point in v{self._visit()}; drag it if it is off.")
            self._button("Accept", {"answer": "accept", "point": r.get("point")})
            self.submit = self._button("Use moved point", None, self._submit_point)
            self._button("Absent", {"answer": "absent"})
        else:
            self._button("Skip", {"answer": "unsure"})
        for part in (self.buttons, foot) if kind == "choose" else (foot, self.buttons):
            lay.addLayout(part)
        if self.layer is not None:
            self.submit.setEnabled(False)  # until a point is set or moved
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._tick()

    def _visit(self) -> int:
        return int(self.req.get("visit") or self.strip.study.baseline.index)

    def _button(self, text, answer, fn=None, row=None):
        b = named(QPushButton(text), "choice")
        b.clicked.connect(fn or (lambda _=False, a=answer: self._answer(dict(a))))
        (row or self.buttons).addWidget(b)
        return b

    def _tick(self):
        self.clock.setText(f"{fmt_s(max(self.timeout - (time.time() - self.t0), 0))} left")

    # ------------------------------------------------------------------ point answers
    def _point_layer(self, point, hint: str):
        vi, strip, r = self._visit(), self.strip, self.req
        if r.get("lesion") is not None and r["lesion"] in strip.ws.registry.lesions:
            strip.focus_lesion(int(r["lesion"]))
        strip.ensure_visible(vi)
        self.panel = p = strip.panel(vi, create=True)
        near = point or r.get("near")
        if near is not None:
            strip.go_to(vi, near)
        elif r.get("reference_point") is not None and r.get("reference_visit") is not None:
            strip.go_to(int(r["reference_visit"]), r["reference_point"])
        data = np.asarray([point], float) if point is not None else np.empty((0, 3))
        self.layer = p.vm.add_points(data, ndim=3, name="your answer", size=8, face_color=WARN,
                                     border_color="black", border_width=0.15, scale=tuple(p.spacing))  # fmt: skip
        self._orig = None if point is None else [float(c) for c in point]
        p.vm.layers.selection.active = self.layer
        self.layer.mode = "add" if point is None else "select"
        self.layer.events.data.connect(self._on_points)
        p.set_badge("your answer", WARN)
        self.hint.setText(hint)
        self.hint.setVisible(True)

    def _on_points(self, _ev=None):
        d = np.asarray(self.layer.data).reshape(-1, 3)
        if len(d) > 1:  # keep only the latest click
            with self.layer.events.data.blocker():
                self.layer.data = d[-1:]
        if len(d):
            self.submit.setEnabled(self._orig is None or bool(np.linalg.norm(np.subtract(d[-1], self._orig)) > 0.5))

    def _submit_point(self):
        d = np.asarray(self.layer.data).reshape(-1, 3)
        if len(d):
            pt = [int(round(c)) for c in d[-1]]
            self._answer({"point": pt, "answer": "clicked" if self.req.get("kind") == "click" else "moved"})

    def _answer(self, ans: dict):
        if self.comment.text().strip():
            ans["comment"] = self.comment.text().strip()
        self.answered.emit(self, ans)

    def cleanup(self):
        self._timer.stop()
        if self.layer is not None and self.panel is not None:
            try:
                self.panel.vm.layers.remove(self.layer)
            except ValueError:
                pass
            self.panel.set_badge(None)
            self.panel.vm.layers.selection.active = self.panel.ct
        self.layer = None
