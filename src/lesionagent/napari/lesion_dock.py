"""Lesion table: one row per registry lesion with its colour in the viewers, site, RECIST role and its long × short
axis at every visit (a single scan: size and the agent's confidence instead of the role). Click a row to focus all
visits on that lesion, untick it to hide it in the viewers, right-click to change it; above the table, the number of
lesions per role. Changes go through `call_tool` (logged like the agent's calls) and are reported to the agent with
the next message.
"""

from __future__ import annotations

import re

from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QBrush, QColor, QIcon, QPixmap
from qtpy.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMenu, QMessageBox,
                            QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)  # fmt: skip

from ..core.registry import ROLES, STATUSES, TYPES
from ..core.render import lesion_color
from .style import GAP, MUTED, ROLE_COLORS, ROLE_NAMES, SHEET, WARN, esc, named

ROLE_ORDER = {"target": 0, "non_target": 1, "new": 2, "candidate": 3, "rejected": 4}


def _swatch(hex_color: str) -> QIcon:
    pm = QPixmap(12, 12)
    pm.fill(QColor(hex_color))
    return QIcon(pm)


def finding_text(lesion, f) -> tuple[str, str]:
    """(cell text, tooltip) of one lesion at one visit."""
    if f is None:
        return "–", "no finding at this visit"
    m = f.measurement or {}
    tip = [f"status: {f.status}", f"segmented with: {f.provenance or '-'}"]
    if m.get("n_voxels"):
        tip += [f"long axis: {m['ld_mm']:.1f} mm", f"short axis: {m['sa_mm']:.1f} mm",
                f"volume: {m.get('volume_ml', 0):.2f} ml"]  # fmt: skip
    if f.notes:
        tip.append(f"notes: {f.notes}")
    if not m.get("n_voxels"):
        txt = {"not_assessed": "pending" if f.point is not None else "–", "present": "no mask"}.get(f.status, f.status)
        return txt.replace("_", " "), "\n".join(tip)
    txt = f"{m['sa_max_mm']:.1f} short" if lesion.is_node else f"{m['ld_mm']:.1f} × {m['sa_mm']:.1f}"
    return txt + ("" if f.status == "present" else f" {f.status.replace('_', ' ')}"), "\n".join(tip)


def qa_flags(lesion) -> list[str]:
    """Quality flags of the masks, one entry per visit that has any."""
    out = []
    for vi, f in sorted(lesion.findings.items()):
        qa = f.qa or {}
        flags = list(qa.get("flags") or []) + [k for k in ("empty_mask", "propagation_out_of_bounds") if qa.get(k)]
        if flags:
            out.append(f"v{vi}: " + ", ".join(re.sub(r"_", " ", x) for x in flags))
    return out


class LesionTable(QWidget):
    lesion_selected = Signal(int)
    tool_requested = Signal(str, object, str)  # tool name, args, description for the agent
    ask_agent = Signal(str)
    visibility_changed = Signal(object)  # set of hidden lesion ids

    def __init__(self, ws, parent=None):
        super().__init__(parent)
        self.ws = ws
        self.visits = ws.study.visits
        self.single = len(self.visits) == 1
        self.setStyleSheet(SHEET)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(2)
        head = QHBoxLayout()
        head.setSpacing(4)
        self.summary = QLabel("")  # the number of lesions, then one count per role
        head.addWidget(self.summary)
        head.addSpacing(6)
        self.counts = {k: named(QLabel(""), "count") for k in ("target", "non_target", "new", "candidate", "hidden")}
        for lab in self.counts.values():
            head.addWidget(lab)
        self.counts["hidden"].linkActivated.connect(lambda _: self.show_all())
        head.addStretch(1)
        self.show_rejected = QToolButton()  # the number of rejected findings; checked: they are listed too
        self.show_rejected.setObjectName("flat")
        self.show_rejected.setToolTip("list the rejected findings")
        self.show_rejected.setCheckable(True)
        self.show_rejected.toggled.connect(lambda _: self.refresh())
        head.addWidget(self.show_rejected)
        lay.addLayout(head)
        mid = ["size (mm)", "confidence"] if self.single else ["role"] + [v.name for v in self.visits]
        self.cols = ["#", "name", "site"] + mid + [""]
        self.table = QTableWidget(0, len(self.cols))
        self.table.setHorizontalHeaderLabels(self.cols)
        self.table.horizontalHeaderItem(0).setToolTip("untick to hide the lesion")
        for c in range(3 + (0 if self.single else 1), len(self.cols) - 1 - int(self.single)):
            day = None if self.single else self.visits[c - 4].day
            self.table.horizontalHeaderItem(c).setToolTip(("" if day is None else f"day {day}\n")
                                                          + "long × short axis in mm (lymph nodes: short axis)")  # fmt: skip
        self.table.horizontalHeaderItem(len(self.cols) - 1).setToolTip("mask warnings")
        self.table.itemChanged.connect(self._item_changed)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.table.cellClicked.connect(self._clicked)
        hh = self.table.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        hh.setMinimumSectionSize(20)
        hh.sectionResized.connect(lambda c, _old, _new: c != 1 and self._fit_name())
        self.table.setTextElideMode(Qt.ElideRight)
        lay.addWidget(self.table, stretch=1)
        self._ids: list[int] = []
        self.working_id: int | None = None
        self.focus_id: int | None = None
        self.hidden: set[int] = set()
        self._toggled = False
        self.refresh()

    # ------------------------------------------------------------------ data
    def refresh(self) -> None:
        reg = self.ws.registry
        les = sorted(list(reg.lesions.values()), key=lambda l: (ROLE_ORDER.get(l.role, 9), l.id))
        if not self.show_rejected.isChecked():
            les = [l for l in les if l.role != "rejected"]
        self.table.blockSignals(True)
        self._fit_columns(False)  # not after every cell: that makes a table of 60 lesions take 0.4 s
        self.table.setRowCount(len(les))
        self._ids = [l.id for l in les]
        for r, l in enumerate(les):
            hidden = l.id in self.hidden
            site = (l.organ or "?") + (" node" if l.is_node and "node" not in (l.organ or "") else "")
            items = [QTableWidgetItem(f"#{l.id}"), QTableWidgetItem(l.name), QTableWidgetItem(site)]
            items[0].setIcon(_swatch(lesion_color(l.id)))
            items[0].setFlags(items[0].flags() | Qt.ItemIsUserCheckable)
            items[0].setCheckState(Qt.Unchecked if hidden else Qt.Checked)
            tip = "\n".join(x for x in (f"#{l.id} {l.name}", l.notes and f"notes: {l.notes}",
                                        l.confidence and f"confidence: {l.confidence}") if x)  # fmt: skip
            for it in items:
                it.setToolTip(tip)
            if not self.single:
                role = QTableWidgetItem(ROLE_NAMES.get(l.role, l.role))
                role.setForeground(QBrush(QColor(ROLE_COLORS.get(l.role, MUTED))))
                items.append(role)
            for v in self.visits:
                f = l.findings.get(v.index)
                txt, vtip = finding_text(l, f)
                it = QTableWidgetItem(txt)
                it.setToolTip(vtip)
                if f is not None and f.status in ("absent", "too_small", "merged"):
                    it.setForeground(QBrush(QColor("#ffa94d")))
                elif f is None or not (f.measurement or {}).get("n_voxels"):
                    it.setForeground(QBrush(QColor(MUTED)))
                items.append(it)
            if self.single:
                items.append(QTableWidgetItem(l.confidence or "–"))
            flags = qa_flags(l)
            qa = QTableWidgetItem("⚠" if flags else "")
            qa.setForeground(QBrush(QColor(WARN)))
            qa.setToolTip("\n".join(flags))
            items.append(qa)
            for c, it in enumerate(items):
                f = it.font()
                f.setBold(l.role == "target" and c in (1, 3))
                f.setStrikeOut(l.role == "rejected")
                it.setFont(f)
                if hidden or l.role == "rejected":
                    it.setForeground(QBrush(QColor(MUTED)))
                if l.id == self.working_id:
                    it.setBackground(QBrush(QColor(255, 224, 102, 60)))
                self.table.setItem(r, c, it)
        if self.focus_id in self._ids:
            self.table.selectRow(self._ids.index(self.focus_id))
        self._fit_columns(True)
        self.table.blockSignals(False)
        roles = [l.role for l in list(reg.lesions.values())]
        n = len(roles) - roles.count("rejected")
        self.summary.setText(f"<b>{n} lesion{'s' if n != 1 else ''}</b>")
        for k, lab in self.counts.items():
            if k == "hidden":
                c = len(self.hidden & set(reg.lesions))
                lab.setText(f"{c} hidden{GAP}<a href='show' style='color:#74c0fc'>Show all</a>")
            else:
                c = 0 if self.single else roles.count(k)
                lab.setText(f"<span style='color:{ROLE_COLORS[k]}'>{c} {ROLE_NAMES.get(k, k)}</span>")
            lab.setVisible(c > 0)
        self.show_rejected.setText(f"{roles.count('rejected')} rejected")
        self.show_rejected.setVisible("rejected" in roles or self.show_rejected.isChecked())
        QTimer.singleShot(0, self._fit_name)  # once the table knows whether it needs its scroll bar

    def _fit_columns(self, on: bool) -> None:
        """Columns as wide as their content; the name has a set width (see _fit_name)."""
        hh = self.table.horizontalHeader()
        for c in range(len(self.cols)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents if on and c != 1 else QHeaderView.Fixed)

    def _fit_name(self) -> None:
        """The name column takes the width the others leave, at least 150 px (a narrower panel scrolls)."""
        hh = self.table.horizontalHeader()
        hh.resizeSection(1, max(150, self.table.viewport().width() - hh.length() + hh.sectionSize(1)))

    def resizeEvent(self, ev):  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        self._fit_name()

    # ------------------------------------------------------------------ visibility (viewers only)
    def set_hidden(self, ids) -> None:
        ids = {int(i) for i in ids}
        if ids != self.hidden:
            self.hidden = ids
            self.visibility_changed.emit(set(ids))
        self.refresh()

    def set_lesion_visible(self, lesion_id: int, visible: bool) -> None:
        self.set_hidden(self.hidden - {lesion_id} if visible else self.hidden | {lesion_id})

    def show_only(self, lesion_id: int) -> None:
        self.set_hidden(set(self.ws.registry.lesions) - {lesion_id})

    def show_all(self) -> None:
        self.set_hidden(set())

    def _item_changed(self, item) -> None:
        if item.column() != 0 or not (0 <= item.row() < len(self._ids)):
            return
        lid = self._ids[item.row()]
        visible = item.checkState() == Qt.Checked
        if visible == (lid not in self.hidden):
            return
        self._toggled = True  # the same click must not also focus the lesion
        QTimer.singleShot(0, lambda: self.set_lesion_visible(lid, visible))  # do not rebuild inside the item signal

    def set_working(self, lesion_id: int | None) -> None:
        if lesion_id != self.working_id:
            self.working_id = lesion_id
            self.refresh()

    def select(self, lesion_id: int | None) -> None:
        self.focus_id = lesion_id
        self.table.blockSignals(True)
        if lesion_id in self._ids:
            self.table.selectRow(self._ids.index(lesion_id))
        else:
            self.table.clearSelection()
        self.table.blockSignals(False)

    def _clicked(self, row: int, _col: int) -> None:
        if self._toggled:
            self._toggled = False
        elif 0 <= row < len(self._ids):
            self.focus_id = self._ids[row]
            self.lesion_selected.emit(self._ids[row])

    # ------------------------------------------------------------------ context menu
    def _menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        l = self.ws.registry.lesions.get(self._ids[row]) if 0 <= row < len(self._ids) else None
        if l is None:
            return
        lid = l.id
        m = QMenu(self)
        if lid in self.hidden:
            m.addAction("Show", lambda: self.set_lesion_visible(lid, True))
        else:
            m.addAction("Hide", lambda: self.set_lesion_visible(lid, False))
        m.addAction("Show only this", lambda: (self.show_only(lid), self.lesion_selected.emit(lid)))
        m.addAction("Show all", self.show_all).setEnabled(bool(self.hidden))
        m.addSeparator()

        def choices(menu, values, current, args, desc):
            for x in values:
                a = menu.addAction(ROLE_NAMES.get(x, x).replace("_", " "),
                                   lambda x=x: self._req("update_lesion", args(x), desc(x)))  # fmt: skip
                a.setCheckable(True)
                a.setChecked(x == current)

        choices(m.addMenu("Role"), ROLES, l.role, lambda r: {"lesion": lid, "role": r},
                lambda r: f"set the role of #{lid} to {r}")  # fmt: skip
        choices(m.addMenu("Type"), TYPES, l.lesion_type, lambda t: {"lesion": lid, "lesion_type": t},
                lambda t: f"set the type of #{lid} to {t}")  # fmt: skip
        sm = m.addMenu("Status")
        for v in self.visits:
            cur = l.findings.get(v.index)
            choices(sm if self.single else sm.addMenu(v.name), STATUSES, cur.status if cur else None,
                    lambda s, v=v: {"lesion": lid, "visit": v.index, "status": s},
                    lambda s, v=v: f"set #{lid} at {v.name} to {s}")  # fmt: skip
        m.addAction("Organ…", lambda: self._ask_text(lid, "organ", l.organ))
        m.addAction("Rename…", lambda: self._ask_text(lid, "name", l.name))
        m.addSeparator()
        m.addAction("Reject (not a lesion)", lambda: self._req(
            "update_lesion", {"lesion": lid, "role": "rejected", "notes": "rejected by the user"},
            f"rejected #{lid} {l.name} (not a lesion)"))  # fmt: skip
        m.addAction("Delete…", lambda: self._delete(lid, l.name))
        m.addSeparator()
        m.addAction("Ask the agent to re-check", lambda: self.ask_agent.emit(
            f"Please re-check lesion #{lid} ({l.name}) at every visit and correct it if needed."))  # fmt: skip
        m.exec(self.table.viewport().mapToGlobal(pos))

    def _req(self, tool, args, desc):
        self.tool_requested.emit(tool, args, desc)

    def _ask_text(self, lid, field, current):
        text, ok = QInputDialog.getText(self, f"#{lid} {field}", f"{field}:", text=current or "")
        if ok and text.strip() != (current or ""):
            self._req("update_lesion", {"lesion": lid, field: text.strip()}, f"set the {field} of #{lid} to {text.strip()!r}")

    def _delete(self, lid, name):
        if QMessageBox.question(self, "Delete lesion", f"Delete lesion #{lid} {name} at all visits?") == QMessageBox.Yes:
            self._req("update_lesion", {"lesion": lid, "delete": True}, f"deleted #{lid} {name}")
