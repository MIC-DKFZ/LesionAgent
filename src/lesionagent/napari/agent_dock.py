"""Agent panel: the LLM of the read, the steps of the read and what runs now, the conversation (your messages as
bubbles, the agent's text, collapsed thinking, every tool call as a row with its duration, its result on a click and
the renders the agent saw), the agent's questions to you, and the box to start a read or send a message.
"""

from __future__ import annotations

import json
import re
import time

from qtpy.QtCore import QPoint, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel,
                            QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QToolButton,
                            QVBoxLayout, QWidget)  # fmt: skip

from ..runtime import BACKENDS, DEFAULT_EFFORT, DEFAULT_MODEL, EFFORTS
from .style import (ACCENT, BAD, GOOD, MUTED, PHASE_COLORS, RULE, SHEET, USER, WARN, ClickableLabel, Spinner, esc,
                    fmt_args, fmt_s, named, pill)  # fmt: skip

CLIENTS = [("claude", "Claude"), *((k, label) for k, (_, label) in BACKENDS.items()), ("server", "Own server")]


def md_html(text: str) -> str:
    """Markdown -> HTML with small headings, ruled tables and tight lists. A lesion id at the start of a line or list
    item ('#3 ...') is not a heading; a list may follow a text line directly, and nested items may be indented by two
    or three spaces."""
    text = re.sub(r"(?m)^(\s*(?:(?:[-*+]|\d+\.)\s+)?)#(?=\d)", r"\1\\#", text)
    text = re.sub(r"(?m)^(?!(?:[-*+]|\d+\.)\s)(\S.*)\n(?=(?:[-*+]|\d+\.)\s)", r"\1\n\n", text)
    text = re.sub(r"(?m)^ {2,3}(?=(?:[-*+]|\d+\.)\s)", "    ", text)
    try:
        import markdown

        html = markdown.markdown(text, extensions=["tables", "sane_lists"])
        html = re.sub(r"<(/?)h[1-6]>", lambda m: f"<{m[1]}p><{m[1]}b>" if not m[1] else "</b></p>", html)  # no large type
        html = re.sub(r"<(p|ul|ol|table)>", r"<\1 style='margin-top:8px; margin-bottom:0;'>", html)  # the gap above a block
        html = re.sub(r"<(ul|ol) style='", r"<\1 style='margin-left:18px; -qt-list-indent:0; ", html)

        def table(t):  # six columns or more: smaller type and less padding, so that the table fits the panel
            wide = t[0].split("</tr>")[0].count("<th") >= 6
            cell = lambda m: (f"<{m[1]} align='{m[2] or 'left'}' style='border-bottom:1px solid {RULE};"  # noqa: E731
                              + (" font-size:7pt;" if wide else "")
                              + (f" color:{MUTED}; font-weight:normal;'>" if m[1] == "th" else "'>"))
            t = t[0].replace("<table ", f"<table cellspacing='0' cellpadding='{2 if wide else 4}' ", 1)
            return re.sub(r'<(th|td)(?: style="text-align: (\w+);")?>', cell, t)

        html = re.sub(r"<table .*?</table>", table, html, flags=re.S)
        return html.replace("margin-top:8px", "margin-top:0", 1)  # none above the first
    except ImportError:
        return esc(text).replace("\n", "<br>")


def _label(text: str = "", name: str = "", fmt=Qt.RichText, wrap=True) -> QLabel:
    lab = named(QLabel(text), name)
    lab.setTextFormat(fmt)
    lab.setWordWrap(wrap)
    lab.setMinimumWidth(1)  # never widens the panel
    lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
    return lab


class Elided(QLabel):
    """One line of plain text, cut with an ellipsis at the width it gets."""

    def __init__(self, text: str = "", name: str = ""):
        super().__init__()
        self.setObjectName(name)
        self.setTextFormat(Qt.PlainText)
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.set(text)

    def set(self, text: str):
        self.full = text
        self.setText(self.fontMetrics().elidedText(text, Qt.ElideRight, max(self.width(), 1)))

    def resizeEvent(self, ev):  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        self.set(self.full)


class Bubble(QFrame):
    """A message of the user: a short one is as wide as its text, a longer one fills its row and wraps."""

    def __init__(self, text: str):
        super().__init__()
        self.setObjectName("bubble")
        label = QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setMinimumWidth(1)
        self.short = max(label.fontMetrics().horizontalAdvance(line) for line in text.split("\n")) < 200
        label.setWordWrap(not self.short)
        self.setSizePolicy(QSizePolicy.Maximum if self.short else QSizePolicy.Ignored, QSizePolicy.Maximum)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 6, 11, 6)
        lay.addWidget(label)


class Card(QFrame):
    """An entry of the log under a name of the stylesheet: the agent's text, a tool call, a group of tool calls."""

    clicked = Signal()

    def __init__(self, name: str, *widgets, pad=(10, 6, 10, 6)):
        super().__init__()
        self.setObjectName(name)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(*pad)
        self.lay.setSpacing(3 if any(pad) else 0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Maximum)
        for w in widgets:
            self.lay.addWidget(w)

    def mousePressEvent(self, ev):  # noqa: N802 - Qt API
        if ev.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(ev)


class Collapsible(QWidget):
    """A toggle line ('Thinking ▸') that shows or hides a body text."""

    def __init__(self, title: str, body: str):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(2)
        self.title = title
        self.btn = named(ClickableLabel(), "muted")
        self.btn.setCursor(Qt.PointingHandCursor)
        self.body = _label(body, "thought", Qt.PlainText)
        self.btn.clicked.connect(lambda: self.expand(self.body.isHidden()))
        lay.addWidget(self.btn)
        lay.addWidget(self.body)
        self.expand(False)

    def expand(self, on: bool):
        self.btn.setText(self.title + (" ▾" if on else " ▸"))
        self.body.setVisible(on)


class ToolCard(Card):
    """One tool call as a row: name (in the colour of its step), arguments, duration. A click shows its result (and
    moves the visit panels to where it worked); a failed call shows its error at once."""

    thumb_clicked = Signal(int)  # index into the dock's images

    def __init__(self, tool: str, args: dict, phase: str, manual=False, sep=False):
        super().__init__("tool")
        self.setProperty("sep", sep)  # a hairline above every row but the first of its group
        self.tool, self.args = tool, args
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(json.dumps(args, indent=1, default=str)[:3000])
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(QLabel(f"<b style='color:{PHASE_COLORS.get(phase, MUTED)}'>{esc(tool)}</b>"
                              + (f" <span style='color:{USER}'>you</span>" if manual else "")))  # fmt: skip
        head.addWidget(Elided(fmt_args(args, 70), "mono"), stretch=1)
        self.spin = Spinner()
        head.addWidget(self.spin)
        self.lay.addLayout(head)
        self.body = self.thumbs = None
        self._thumb = False  # the click that is arriving was on a thumbnail
        self.clicked.connect(self._toggle)

    def _toggle(self):
        if not self._thumb and self.body is not None:
            self.expand(self.body.isHidden())
        self._thumb = False

    def _on_thumb(self, image_id: int):
        self._thumb = True
        self.thumb_clicked.emit(image_id)

    def expand(self, on: bool):
        if self.body is not None:
            self.body.setVisible(on)

    def finish(self, seconds, error: bool, text: str, image_ids: list, pixmaps: list):
        self.spin.stop(f"<span style='color:{BAD if error else GOOD}'>{'✗' if error else '✓'}</span> {fmt_s(seconds)}")
        text = (text or "").strip()
        if text:
            self.body = _label(text[:600] if error else text[:8000], "error" if error else "mono", Qt.PlainText)
            self.body.setVisible(error)
            self.lay.addWidget(self.body)
        if pixmaps:
            self.thumbs = QGridLayout()
            self.thumbs.setSpacing(4)
            for k, (iid, pm) in enumerate(zip(image_ids, pixmaps)):
                th = ClickableLabel()
                th.setPixmap(pm.scaledToHeight(84, Qt.SmoothTransformation) if pm.height() > 84 else pm)
                th.setCursor(Qt.PointingHandCursor)
                th.clicked.connect(lambda i=iid: self._on_thumb(i))
                self.thumbs.addWidget(th, k // 3, k % 3, alignment=Qt.AlignLeft)
            self.thumbs.setColumnStretch(3, 1)
            self.lay.addLayout(self.thumbs)


class ImageDialog(QDialog):
    """One render at full size; the arrow keys step through every image of the conversation."""

    def __init__(self, images: list, index: int, parent=None):
        super().__init__(parent)
        self.images, self.index = images, index
        lay = QVBoxLayout(self)
        self.caption = Elided()
        lay.addWidget(self.caption)
        self.scroll = QScrollArea()
        self.img = QLabel()
        self.scroll.setWidget(self.img)
        lay.addWidget(self.scroll, stretch=1)
        self.fit = QCheckBox("Fit to window")
        self.fit.setChecked(True)
        self.fit.toggled.connect(lambda _: self.show_index(self.index))
        foot = QHBoxLayout()
        foot.addWidget(self.fit)
        foot.addStretch(1)
        foot.addWidget(named(QLabel("← → other images"), "muted"))
        lay.addLayout(foot)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.show_index(self.index - 1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.show_index(self.index + 1))
        self.resize(1100, 900)
        self.show_index(index)

    def show_index(self, i: int):
        self.index = max(0, min(i, len(self.images) - 1))
        title, pm = self.images[self.index]
        vp = self.scroll.viewport().size() - QSize(4, 4)
        if self.fit.isChecked() and (pm.width() > vp.width() or pm.height() > vp.height()):
            pm = pm.scaled(vp, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.img.setPixmap(pm)
        self.img.resize(pm.size())
        self.setWindowTitle(f"{self.index + 1} / {len(self.images)}")
        self.caption.set(title)


class LogView(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        self.vbox = QVBoxLayout(inner)
        self.vbox.setContentsMargins(0, 2, 4, 2)
        self.vbox.setSpacing(6)
        self.vbox.addStretch(1)
        self.setWidget(inner)
        self._stick = True  # follow the newest entry unless the user has scrolled up
        bar = self.verticalScrollBar()
        bar.valueChanged.connect(lambda v: setattr(self, "_stick", v >= bar.maximum() - 30))
        bar.rangeChanged.connect(lambda _lo, hi: self._stick and bar.setValue(hi))

    def add(self, w: QWidget) -> QWidget:
        self.vbox.insertWidget(self.vbox.count() - 1, w)
        return w

    def last(self) -> QWidget | None:
        return self.vbox.itemAt(self.vbox.count() - 2).widget() if self.vbox.count() > 1 else None

    def cards(self) -> list:
        """The entries in order; the tool calls of a group one by one."""
        tops = [self.vbox.itemAt(i).widget() for i in range(self.vbox.count() - 1)]
        return [c for w in tops for c in (w.findChildren(ToolCard) or [w])]


class LlmButton(QToolButton):
    """The LLM of the read; a click opens its settings (client, model, reasoning effort, own server)."""

    def __init__(self, llm: dict, parent=None):
        super().__init__(parent)
        self.setObjectName("llm")
        self.setToolTip("LLM of the next read")
        self.api_key_file = llm.get("api_key_file")
        self.form = named(QFrame(self, Qt.Popup), "popup")
        fl = QFormLayout(self.form)
        self.client = QComboBox()
        for key, label in CLIENTS:
            self.client.addItem(label, key)
        self.model, self.url = QLineEdit(llm.get("model") or ""), QLineEdit(llm.get("url") or "")
        self.url.setPlaceholderText("http://localhost:8000")
        self.effort = QComboBox()
        self.effort.addItems(["default", *EFFORTS])
        self.effort.setCurrentText(llm.get("effort") or "default")
        self.client.setCurrentIndex(self.client.findData("server" if llm.get("url") else llm.get("backend") or "claude"))
        for title, w in (("LLM", self.client), ("Model", self.model), ("Effort", self.effort), ("Server", self.url)):
            fl.addRow(title, w)
        self._url_label = fl.labelForField(self.url)
        self.client.currentIndexChanged.connect(self._update)
        self.model.textChanged.connect(self._update)
        self.effort.currentTextChanged.connect(self._update)
        self.clicked.connect(self._open)
        self._update()

    def settings(self) -> dict:
        """Keyword arguments for `resolve_llm`."""
        client = self.client.currentData()
        effort = self.effort.currentText()
        return {"model": self.model.text().strip() or None, "effort": None if effort == "default" else effort,
                "url": self.url.text().strip() or None if client == "server" else None,
                "api_key_file": self.api_key_file, "backend": "claude" if client == "server" else client}  # fmt: skip

    def name(self) -> str:
        """Client, model and effort as one name, e.g. 'Claude opus high'."""
        s, own = self.settings(), self.client.currentData() == "server"
        claude = s["backend"] == "claude" and not own
        parts = [self.client.currentText(), s["model"] or (DEFAULT_MODEL if claude else ""),
                 s["effort"] or (DEFAULT_EFFORT if claude else "")]  # fmt: skip
        return " ".join(p for p in parts if p)

    def _update(self, *_):
        own = self.client.currentData() == "server"
        self.setText(self.name() + " ▾")
        self.model.setPlaceholderText(DEFAULT_MODEL if self.client.currentData() == "claude" else "default")
        self.url.setVisible(own)
        self._url_label.setVisible(own)
        self.form.adjustSize()

    def _open(self):
        self.form.move(self.mapToGlobal(QPoint(0, self.height() + 2)))
        self.form.show()


class Composer(QPlainTextEdit):
    """Enter sends, Shift + Enter starts a new line."""

    submitted = Signal()

    def keyPressEvent(self, ev):  # noqa: N802 - Qt API
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not ev.modifiers() & Qt.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(ev)


class Steps(QFrame):
    """The steps of the read as one bar of segments; a thin line on top of a segment: done (green), running (blue)."""

    def __init__(self):
        super().__init__()
        self.setObjectName("steps")
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(7, 3, 7, 0)
        self.lay.setSpacing(3)
        self.labels: list[QLabel] = []

    def set(self, steps: list[tuple], tip: str):
        for i, (text, state) in enumerate(steps):
            if i == len(self.labels):
                lab = named(QLabel(), "step")
                lab.setAlignment(Qt.AlignCenter)
                lab.setMinimumWidth(1)
                self.lay.addWidget(lab, stretch=1)
                self.labels.append(lab)
            lab = self.labels[i]
            lab.setText(text)
            if lab.property("state") != state:  # the stylesheet colours a segment by its state
                lab.setProperty("state", state)
                lab.style().unpolish(lab)
                lab.style().polish(lab)
            lab.setMinimumWidth(lab.sizeHint().width() if state == "now" else 1)  # bold and with its spinner
        self.setToolTip(tip)


class AgentDock(QWidget):
    send_requested = Signal(str)  # the typed text; may be empty when it starts a read
    stop_requested = Signal()
    new_requested = Signal()
    tool_card_clicked = Signal(str, object)  # tool, args

    def __init__(self, llm: dict | None = None, tasks: list | None = None, parent=None):
        super().__init__(parent)
        self.images: list = []  # (title, QPixmap) of every render in the log
        self._open: dict = {}
        self._busy = self._has_session = False
        self._t0 = None
        self._status = "idle"
        self.setStyleSheet(SHEET)
        self.setMinimumWidth(300)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(6)

        head = QHBoxLayout()
        self.llm = LlmButton(llm or {})
        head.addWidget(self.llm)
        head.addStretch(1)
        self.status = QLabel("")
        head.addWidget(self.status)
        lay.addLayout(head)
        self.steps = Steps()
        lay.addWidget(self.steps)
        self.now = QWidget()  # the model or tool that runs
        now = QHBoxLayout(self.now)
        now.setContentsMargins(2, 0, 2, 0)
        self.now_model, self.now_text, self.now_time = QLabel(), Elided(), named(QLabel(), "muted")
        now.addWidget(self.now_model)
        now.addWidget(self.now_text, stretch=1)
        now.addWidget(self.now_time)
        self.now.setVisible(False)
        lay.addWidget(self.now)

        self.log = LogView()
        lay.addWidget(self.log, stretch=1)
        self.pending = _label(name="pending")
        self.pending.setVisible(False)
        lay.addWidget(self.pending)
        self.questions = QVBoxLayout()  # open questions of the agent (question.QuestionCard)
        lay.addLayout(self.questions)

        self.task = QComboBox()
        for key, title in tasks or []:
            self.task.addItem(title, key)
        self.task.setVisible(self.task.count() > 1)
        lay.addWidget(self.task)
        self.input = Composer()
        self.input.setFixedHeight(54)
        self.input.submitted.connect(self._on_run)
        lay.addWidget(self.input)
        row = QHBoxLayout()
        self.run_btn, self.stop_btn, self.new_btn = QPushButton(""), QPushButton("Stop"), QToolButton()
        self.run_btn.setObjectName("primary")
        self.stop_btn.setObjectName("stop")
        self.new_btn.setObjectName("flat")
        self.new_btn.setText("New read")
        self.new_btn.setToolTip("start over; lesions and masks are kept")
        row.addWidget(self.run_btn, stretch=1)
        row.addWidget(self.stop_btn, stretch=1)
        row.addWidget(self.new_btn)
        lay.addLayout(row)
        self.run_btn.clicked.connect(self._on_run)
        self.stop_btn.clicked.connect(self.stop_requested)
        self.new_btn.clicked.connect(self.new_requested)
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)
        self.set_busy(False)

    # ------------------------------------------------------------------ input and state
    def _on_run(self):
        text = self.input.toPlainText().strip()
        if self._busy or (self._has_session and not text):
            return
        self.input.clear()
        self.send_requested.emit(text)

    def set_session(self, active: bool):
        self._has_session = active
        self.set_busy(self._busy)

    def set_busy(self, busy: bool, status: str | None = None):
        self._busy = busy
        self.run_btn.setVisible(not busy)
        self.stop_btn.setVisible(busy)
        self.run_btn.setText("Send" if self._has_session else "Start read")
        self.new_btn.setVisible(self._has_session and not busy)
        self.task.setEnabled(not self._has_session and not busy)
        self.llm.setEnabled(not self._has_session and not busy)
        self.input.setPlaceholderText("Message the agent" if self._has_session or busy else "Note for the agent (optional)")
        if busy:
            self._t0 = self._t0 or time.time()
            self._clock.start()
        else:
            self._t0 = None
            self._clock.stop()
        self.set_status(status or ("running" if busy else "idle"))

    def set_status(self, status: str):
        self._status = status
        self._tick()

    def _tick(self):
        """Running (with the time), stopping or waiting for you; nothing when idle."""
        waiting = "you" in self._status
        el = f" {fmt_s(time.time() - self._t0)}" if self._t0 and not waiting else ""
        self.status.setText(f"<span style='color:{WARN if waiting else ACCENT}'>{esc(self._status.capitalize())}{el}</span>"
                            if self._busy else "")  # fmt: skip

    def set_progress(self, steps: list[tuple], tip: str, now: tuple | None):
        """`now`: (model, its colour, text, clock) of what runs."""
        self.steps.set(steps, tip)
        self.now.setVisible(now is not None)
        if now is not None:
            pill(self.now_model, now[0], now[1])
            self.now_text.set(now[2])
            self.now_time.setText(now[3])

    def set_pending_changes(self, changes: list[str]):
        self.pending.setVisible(bool(changes))
        self.pending.setText(f"{len(changes)} change{'s go' if len(changes) != 1 else ' goes'} with your next message")
        self.pending.setToolTip("\n".join(changes))

    # ------------------------------------------------------------------ log entries
    def add_user(self, text: str):
        """A bubble on the right, at most as wide as the panel less a margin."""
        w, bubble = QWidget(), Bubble(text)
        row = QHBoxLayout(w)
        row.setContentsMargins(48, 0, 0, 0)
        if bubble.short:
            row.addStretch(1)
        row.addWidget(bubble)
        self.log.add(w)

    def add_text(self, text: str):
        self.add_note(md_html(text))

    def add_thinking(self, text: str):
        self.log.add(Collapsible("Thinking", text))

    def add_note(self, html_text: str):
        return self.log.add(Card("text", _label(html_text), pad=(10, 1, 10, 1)))

    def add_line(self, left: str, right: str = "", tip: str = ""):
        """A line without a box: where a turn starts and how it ended."""
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(10, 2, 10, 2)
        for text, stretch in ((left, 1), (right, 0)):
            lab = named(QLabel(text), "caption")
            lab.setTextFormat(Qt.RichText)
            row.addWidget(lab, stretch=stretch)
        lab.setMinimumWidth(1)  # a long name of the LLM is cut, it does not widen the log
        w.setToolTip(tip)
        return self.log.add(w)

    def tool_started(self, tool: str, args: dict, phase: str = "", manual=False) -> ToolCard:
        group = self.log.last()
        if not (isinstance(group, Card) and group.objectName() == "tools"):  # tool calls in a row share one group
            group = self.log.add(Card("tools", pad=(0, 0, 0, 0)))
        card = ToolCard(tool, args or {}, phase, manual, sep=group.lay.count() > 0)
        card.clicked.connect(lambda t=tool, a=args: self.tool_card_clicked.emit(t, a))
        card.thumb_clicked.connect(self.open_image)
        self._open.setdefault(_key(tool, args), []).append(card)
        group.lay.addWidget(card)
        return card

    def tool_ended(self, tool: str, args: dict, seconds, error: bool, text: str, images: list, phase: str = "",
                   manual=False) -> ToolCard:  # fmt: skip
        q = self._open.get(_key(tool, args))
        card = q.pop(0) if q else self.tool_started(tool, args, phase, manual)
        ids, pms = [], []
        for png in images or []:
            img = QImage.fromData(png, "PNG")
            if not img.isNull():
                self.images.append((f"{tool} {fmt_args(args, 200)}", QPixmap.fromImage(img)))
                ids.append(len(self.images) - 1)
                pms.append(self.images[-1][1])
        card.finish(seconds, error, text, ids, pms)
        return card

    def open_image(self, index: int):
        self._dlg = ImageDialog(self.images, index, self)
        self._dlg.show()


def _key(tool, args) -> str:
    return tool + "|" + json.dumps(args or {}, sort_keys=True, default=str)
