"""Colours, names and small Qt helpers shared by the napari app (napari's dark theme)."""

from __future__ import annotations

import html
import json
import re
import time

import numpy as np
from matplotlib.colors import to_rgba
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import QLabel

from ..core import render

# CT windows: the renderer's presets, under the names the agent uses
WINDOWS = {k: render.WINDOWS[k] for k in ("soft", "liver", "lung", "bone")}

# the steps of a read (tool phase -> title); a single scan has no tracking, targets or report
STEPS = [("baseline", "Detect"), ("organs", "Organs"), ("followup", "Track"), ("selection", "Targets"),
         ("report", "Report")]  # fmt: skip
PHASE_COLORS = {"study": "#8ab4f8", "inspect": "#8ab4f8", "baseline": "#f59f00", "organs": "#ff8787",
                "followup": "#4dabf7", "selection": "#b197fc", "report": "#69db7c", "clinician": "#ffd43b"}  # fmt: skip
MODELS = {"voxtell": ("VoxTell", "#f59f00"), "longitrack": ("LongiTrack", "#4dabf7"),
          "registration": ("uniGradICON", "#b197fc"), "nninteractive": ("nnInteractive", "#63e6be"),
          "totalsegmentator": ("TotalSegmentator", "#ff8787"), "clinician": ("Clinician", "#ffd43b")}  # fmt: skip

ROLE_NAMES = {"non_target": "non-target"}
ROLE_COLORS = {"target": "#ffd43b", "non_target": "#adb5bd", "new": "#ff6b6b", "candidate": "#74c0fc",
               "rejected": "#5c5f66"}  # fmt: skip
RESPONSE_COLORS = {"CR": "#2f9e44", "PR": "#69db7c", "SD": "#4dabf7", "NonCR/NonPD": "#4dabf7", "PD": "#ff6b6b",
                   "NE": "#868e96"}  # fmt: skip
RESPONSE_TIPS = {
    "CR": "complete response: all target lesions gone (lymph nodes < 10 mm short axis)",
    "PR": "partial response: sum of diameters ≤ −30 % against baseline",
    "SD": "stable disease: neither partial response nor progression",
    "PD": "progressive disease: sum ≥ +20 % and ≥ 5 mm over the nadir, unequivocal non-target progression, "
          "or a new lesion",
    "NonCR/NonPD": "non-target lesions still present, no unequivocal progression",
    "NE": "not evaluable",
}
LD_COLOR, SA_COLOR = render.LD_COLOR, render.SA_COLOR
INK, MUTED, FAINT = "#e6e8eb", "#9aa0a6", "#7d838c"  # text, secondary text, the label of a value
ACCENT, WARN, BAD, GOOD = "#4dabf7", "#ffd43b", "#ff6b6b", "#69db7c"
PRIMARY, USER = "#3b82f6", "#8ab4f8"  # the Send button; text that marks what is the user's own
LINE, RULE = "rgba(255,255,255,0.09)", "#3a3e46"  # hairlines: in the stylesheet, in rich text
FILL = "rgba(255,255,255,0.055)"  # a group: a soft filled rounded box, no border
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
GAP = "&nbsp;" * 3  # between two values on one line

# on top of napari's theme: flat tables, slim scroll bars, one primary button, quiet tool buttons; the tool calls, the
# steps, the figures of the report and the questions as soft filled groups without borders; your messages as bubbles
# in the colour of the Send button
SHEET = f"""
QTableWidget {{ alternate-background-color: rgba(255,255,255,0.04); background: transparent; border: none;
               gridline-color: transparent; }}
QHeaderView::section {{ background: transparent; color: {MUTED}; border: none;
                        border-bottom: 1px solid {RULE}; padding: 2px 6px; }}
QPushButton#primary {{ background: {PRIMARY}; color: white; font-weight: bold; border-radius: 4px; padding: 5px 16px; }}
QPushButton#primary:hover {{ background: #5596f8; }}
QPushButton#primary:disabled {{ background: {RULE}; color: #777; }}
QPushButton#stop {{ background: #c92a2a; color: white; font-weight: bold; border-radius: 4px; padding: 5px 16px; }}
QPlainTextEdit, QLineEdit#comment {{ background: rgba(255,255,255,0.05); border: 1px solid {RULE}; border-radius: 4px;
                                    padding: 3px; }}
QToolButton#flat {{ border: none; border-radius: 3px; padding: 2px 7px; color: {MUTED}; }}
QToolButton#flat:hover {{ background: rgba(255,255,255,0.08); }}
QToolButton#flat:checked {{ background: rgba(77,171,247,0.30); color: white; }}
QToolButton#flat::menu-indicator {{ image: none; }}
QAbstractScrollArea QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QAbstractScrollArea QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
QAbstractScrollArea QScrollBar::handle {{ background: rgba(255,255,255,0.16); border-radius: 4px; min-height: 24px;
                                         min-width: 24px; }}
QAbstractScrollArea QScrollBar::handle:hover {{ background: rgba(255,255,255,0.30); }}
QAbstractScrollArea QScrollBar::add-line, QAbstractScrollArea QScrollBar::sub-line {{ width: 0; height: 0; }}
QAbstractScrollArea QScrollBar::add-page, QAbstractScrollArea QScrollBar::sub-page {{ background: transparent; }}
QAbstractScrollArea::corner {{ background: transparent; border: none; }}
QToolButton#llm {{ background: {FILL}; border: none; border-radius: 11px; padding: 3px 11px; }}
QToolButton#llm:hover {{ background: rgba(255,255,255,0.11); }}
QToolButton#llm:disabled {{ color: {MUTED}; }}
QFrame#tools, QFrame#steps, QFrame#tile, QLabel#option {{ background: {FILL}; border-radius: 8px; }}
QFrame#bubble {{ background: {PRIMARY}; border-radius: 12px; border-bottom-right-radius: 3px; }}
QFrame#bubble QLabel {{ color: white; }}
QFrame#ask {{ background: {FILL}; border: 1px solid rgba(255,212,59,0.55); border-radius: 8px; }}
QFrame#popup {{ border: 1px solid #4a4f59; border-radius: 8px; }}
QFrame#text, QFrame#tool {{ background: transparent; }}
QFrame#tool[sep="true"] {{ border-top: 1px solid {LINE}; }}
QLabel#step {{ padding: 1px 0 4px 0; border-top: 2px solid transparent; color: {MUTED}; }}
QLabel#step[state="done"] {{ border-top-color: {GOOD}; color: {INK}; }}
QLabel#step[state="now"] {{ border-top-color: {ACCENT}; color: {ACCENT}; font-weight: bold; }}
QLabel#caption {{ color: {MUTED}; font-size: 8pt; }}
QLabel#muted, QLabel#thought {{ color: {MUTED}; }}
QLabel#thought {{ font-style: italic; }}
QLabel#mono, QLabel#error {{ color: {MUTED}; font-family: monospace; font-size: 8pt; }}
QLabel#error {{ color: #ff8787; }}
QLabel#pending {{ color: {USER}; }}
QLabel#figure {{ font-size: 11pt; font-weight: bold; }}
QLabel#count {{ background: {FILL}; border-radius: 9px; padding: 1px 9px; }}
QLabel#option {{ padding: 6px 9px; }}
QLabel#option:hover {{ background: rgba(59,130,246,0.38); }}
QPushButton#choice {{ background: rgba(255,255,255,0.09); border: none; border-radius: 4px; padding: 5px 12px; }}
QPushButton#choice:hover {{ background: rgba(255,255,255,0.16); }}
QPushButton#choice:disabled {{ background: rgba(255,255,255,0.04); color: #777; }}
"""


def model_name(key: str | None) -> str:
    return MODELS.get(key or "", (key or "", ""))[0]


def model_color(key: str | None) -> str:
    return MODELS.get(key or "", ("", "#ced4da"))[1]


def lesion_rgba(lesion_id: int, alpha: float = 1.0) -> np.ndarray:
    c = np.array(to_rgba(render.lesion_color(int(lesion_id))), float)
    c[3] = alpha
    return c


def fmt_args(args: dict, limit: int = 140) -> str:
    """Tool arguments on one line: key=value, lists without spaces."""
    out = " ".join(f"{k}={json.dumps(v, default=str, separators=(',', ':'))}" for k, v in (args or {}).items())
    return out if len(out) <= limit else out[: limit - 1] + "…"


def fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 90:
        return f"{seconds:.0f} s"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d} min" if m < 60 else f"{m // 60}:{m % 60:02d} h"


def pill(label: QLabel, text: str | None, color: str = ACCENT) -> None:
    """A rounded label in a data colour: a response, the model at work."""
    label.setVisible(bool(text))
    label.setText(text or "")
    label.setStyleSheet(f"background:{color}; color:#111; border-radius:4px; padding:0 6px; font-weight:bold;")


def named(widget, name: str):
    """The widget under an object name of the stylesheet."""
    widget.setObjectName(name)
    return widget


def figure(label: str, value) -> str:
    """Inline HTML: a value behind its label."""
    return f"<span style='color:{FAINT}'>{label}</span> {esc(value)}"


def caption(text: str) -> str:
    """Inline HTML: the small label over a block of rich text (QLabel#caption for a widget)."""
    return f"<span style='color:{MUTED}; font-size:8pt'>{text}</span>"


def esc(text) -> str:
    return html.escape(str(text))


def first_line(text: str, limit: int = 220) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


_DONE_RE = re.compile(r"\bdone in\b|\bin \d+(\.\d+)? s\b|\bfinished\b")


def activity_is_end(text: str) -> bool:
    return bool(_DONE_RE.search(text or ""))


class Spinner(QLabel):
    """A braille spinner with the elapsed time, animated while running."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._k, self._t0 = 0, time.time()
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._tick)
        self.setObjectName("muted")
        self._timer.start()

    def stop(self, text: str = ""):
        self._timer.stop()
        self.setTextFormat(Qt.RichText)
        self.setText(text)

    def _tick(self):
        self._k = (self._k + 1) % len(SPINNER)
        self.setText(f"{SPINNER[self._k]} {fmt_s(time.time() - self._t0)}")


class ClickableLabel(QLabel):
    clicked = Signal()

    def click(self):
        self.clicked.emit()

    def mousePressEvent(self, ev):  # noqa: N802 - Qt API
        if ev.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(ev)
