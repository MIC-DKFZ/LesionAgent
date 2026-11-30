"""Visits side by side: one napari ViewerModel (with its own canvas) per visit, built from the study's arrays with
scale = spacing (data coordinates = array index [z, y, x], world = index * spacing in mm).

Per visit: CT, open candidates (white outlines), lesions (outline, one colour per lesion id at every visit), a fill
on the focused lesion, the long and short axis, lesion points, id tags and a linked crosshair. Lesions hidden from
the lesion table are left out of all of these.

The panels are linked on the focused lesion: every panel keeps an offset (mm), so that scrolling, panning or zooming
one visit moves the others to the same place relative to their copy of that lesion. Without a focused lesion the
volumes are aligned by their centres.
"""

from __future__ import annotations

import time

import numpy as np
from napari.components import ViewerModel
from napari.utils.colormaps import DirectLabelColormap
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMenu, QSplitter, QToolButton, QToolTip, QVBoxLayout,
                            QWidget)  # fmt: skip
from scipy import ndimage as ndi

from ..workspace import orientation_letters
from .style import GAP, LD_COLOR, MUTED, SA_COLOR, SHEET, WINDOWS, esc, lesion_rgba, pill

TRANSPARENT = np.zeros(4)
CAND_RGBA = np.array([1.0, 1.0, 1.0, 0.85])
REJECTED_RGBA = np.array([0.45, 0.45, 0.48, 0.7])
MIN_FOV_MM = 140.0  # a focused lesion is shown with at least this much anatomy around it


def flat_button(text: str, tip: str = "", checkable: bool = False) -> QToolButton:
    b = QToolButton()
    b.setObjectName("flat")
    b.setText(text)
    b.setToolTip(tip)
    b.setCheckable(checkable)
    return b


def radiological_orientation(direction) -> tuple:
    """camera.orientation2d for an axial view (rows = y, cols = x): anterior up, patient right on screen left."""
    _, row, col = orientation_letters(direction)
    return ("up" if row == "A" else "down"), ("left" if col == "R" else "right")


def lesion_colormap(registry, hidden=()) -> DirectLabelColormap:
    d = {None: TRANSPARENT, 0: TRANSPARENT}
    for l in list(registry.lesions.values()):
        d[int(l.id)] = TRANSPARENT if l.id in hidden else REJECTED_RGBA if l.role == "rejected" else lesion_rgba(l.id)
    return DirectLabelColormap(color_dict=d)


def _single_colormap(lesion_id: int | None) -> DirectLabelColormap:
    d = {None: TRANSPARENT, 0: TRANSPARENT}
    if lesion_id is not None:
        c = 0.55 * lesion_rgba(lesion_id) + 0.45 * np.array([1.0, 0.95, 0.6, 1.0])  # washed towards yellow
        c[3] = 1.0
        d[int(lesion_id)] = c
    return DirectLabelColormap(color_dict=d)


def _hex(rgba) -> str:
    r, g, b = (int(round(255 * float(c))) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def visit_title(visit) -> str:
    """Baseline, or the day of a follow-up (its number when the days are not known)."""
    if visit.index == 1:
        return "Baseline" + (f"{GAP}day {visit.day}" if visit.day else "")
    return f"Follow-up {visit.index - 1}" if visit.day is None else f"day {visit.day}"


class VisitPanel(QObject):
    """One visit = one ViewerModel. Only the Qt thread touches its layers."""

    context_requested = Signal(object, object)   # panel, [z, y, x]
    double_clicked = Signal(object, object)      # panel, [z, y, x]
    user_interacted = Signal()

    def __init__(self, ws, visit, canvas: bool = True, window=WINDOWS["soft"], hidden: set | None = None):
        super().__init__()
        self.ws, self.visit = ws, visit
        self.hidden: set = hidden if hidden is not None else set()  # lesion ids not drawn (shared with the strip)
        self.index = visit.index
        self.focus_id: int | None = None
        self.show_names = False
        self.vol = ws.study.volume(visit)
        self.spacing = np.asarray(self.vol.spacing, float)
        self.shape = np.asarray(self.vol.shape)
        self.vm = ViewerModel(title=visit.name, ndisplay=2)
        self.qtv = None
        if canvas:
            from napari.qt import QtViewer

            self.qtv = QtViewer(self.vm)  # must be created while the ViewerModel is still empty,
            self._qt_controls, self._qt_layers = self.qtv.controls, self.qtv.layers  # and so must these two
        geo = dict(scale=tuple(self.spacing))
        self.ct = self.vm.add_image(self.vol.data, name="CT", colormap="gray", contrast_limits=window,
                                    interpolation2d="linear", **geo)  # fmt: skip
        self.cands = None
        self._cand_map = None
        self.labels = self.vm.add_labels(ws.registry.label_map(visit), name="lesions", opacity=0.95, **geo)
        self.labels.contour = 1
        self.labels.colormap = lesion_colormap(ws.registry, self.hidden)
        self.focus = self.vm.add_labels(self.labels.data, name="focus", opacity=0.3, visible=False, **geo)
        self.focus.colormap = _single_colormap(None)
        self.lines = self.vm.add_shapes(ndim=3, name="long / short axis", **geo)
        self.points = self.vm.add_points(np.empty((0, 3)), ndim=3, name="points", size=7, **geo)
        self.points.projection_mode = "rescale_linear"  # visible (shrinking) a few slices off
        text = {"string": "{label}", "color": {"feature": "color"}, "size": 10, "anchor": "lower_left"}
        self.tags = self.vm.add_points(np.empty((0, 3)), ndim=3, name="tags", size=0.01, **geo, text=text,
                                       features={"label": np.empty(0, object), "color": np.empty(0, object)})  # fmt: skip
        self._tag_text = text
        self.tags.feature_defaults = {"label": "", "color": "#ffffff"}
        self.cursor = self.vm.add_points(np.empty((0, 3)), ndim=3, name="cursor", size=26, symbol="cross",
                                         face_color="#ffffffaa", border_width=0, **geo)  # fmt: skip
        for lay in (self.tags, self.cursor):
            lay.editable = False
        self._sizes: dict = {}
        self.vm.dims.axis_labels = ("z", "y", "x")
        self.vm.dims.margin_left_step = (3, 0, 0)
        self.vm.dims.margin_right_step = (3, 0, 0)
        self.vm.scene.camera.orientation2d = radiological_orientation(self.vol.direction)
        self.vm.dims.set_point(0, (self.shape[0] // 2) * self.spacing[0])
        self.vm.layers.selection.active = self.ct
        self._z_last = None
        self._up = 1 if orientation_letters(self.vol.direction)[0] == "S" else -1  # index step towards the head
        self.vm.dims.events.point.connect(self._on_dims)
        self.vm.mouse_drag_callbacks.append(self._on_press)
        self.vm.mouse_double_click_callbacks.append(self._on_double)
        self.vm.scene.camera.mouse_zoom = False  # the wheel scrolls slices, Ctrl + wheel zooms (as in a DICOM viewer)
        self.vm.mouse_wheel_callbacks.clear()
        self.vm.mouse_wheel_callbacks.append(self._on_wheel)
        self.widget = self._build_widget()
        self.refresh_marks()
        self._on_cursor()

    # ------------------------------------------------------------------ widget
    def _build_widget(self) -> QWidget:
        w = QFrame()
        w.setObjectName("visitPanel")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        head = QHBoxLayout()
        v = self.visit
        self.title = QLabel(f"<b>{v.name.upper()}</b>&nbsp; <span style='color:{MUTED}'>{visit_title(v)}</span>")
        self.title.setToolTip(str(v.path))
        head.addWidget(self.title)
        head.addStretch(1)
        self.badge = QLabel("")
        self._badge = None  # (text, colour) of the badge that is shown
        self.badge.setVisible(False)
        head.addWidget(self.badge)
        self.readout = QLabel("")  # lesion and HU under the mouse
        self.readout.setObjectName("muted")
        self.readout.setTextFormat(Qt.RichText)
        head.addWidget(self.readout)
        self.layers_btn = flat_button("☰", "layers", checkable=True)
        head.addWidget(self.layers_btn)
        lay.addLayout(head)
        body = QHBoxLayout()
        if self.qtv is not None:
            body.addWidget(self.qtv, stretch=1)
            side = QWidget()
            sl = QVBoxLayout(side)
            sl.setContentsMargins(0, 0, 0, 0)
            sl.addWidget(self._qt_controls)
            sl.addWidget(self._qt_layers, stretch=1)
            side.setMaximumWidth(260)
            side.setVisible(False)
            self.layers_btn.toggled.connect(side.setVisible)
            body.addWidget(side)
            for sw in self.qtv.dims.slider_widgets:  # a plain slice slider: no animation controls
                sw.play_button.hide()
        else:
            body.addWidget(QLabel(f"{v.name} (no canvas)"), stretch=1, alignment=Qt.AlignCenter)
        lay.addLayout(body, stretch=1)
        self.vm.cursor.events.position.connect(self._on_cursor)
        self.vm.events.mouse_over_canvas.connect(self._on_cursor)  # the pointer left: clear the readout
        return w

    def set_badge(self, text: str | None, color: str = "#4dabf7") -> None:
        if (text and (text, color)) == self._badge:
            return
        self._badge = text and (text, color)
        pill(self.badge, text, color)
        self.widget.setStyleSheet(f"QFrame#visitPanel {{ border: 2px solid {color}; border-radius: 4px; }}" if text
                                  else "")  # fmt: skip

    # ------------------------------------------------------------------ coordinates
    def world_to_index(self, world) -> list:
        idx = np.round(np.asarray(world, float)[-3:] / self.spacing).astype(int)
        return [int(np.clip(i, 0, s - 1)) for i, s in zip(idx, self.shape)]

    @property
    def z(self) -> int:
        return int(np.clip(round(self.vm.dims.point[0] / self.spacing[0]), 0, self.shape[0] - 1))

    def camera_center(self) -> np.ndarray:
        return np.asarray(self.vm.scene.camera.center, float)[-2:]

    def set_view(self, world_zyx, zoom: float | None = None) -> None:
        w = np.asarray(world_zyx, float)
        self.vm.dims.set_point(0, float(w[0]))
        c = list(self.vm.scene.camera.center)
        c[-2:] = [float(w[1]), float(w[2])]
        self.vm.scene.camera.center = tuple(c)
        if zoom is not None:
            self.vm.scene.camera.zoom = float(zoom)

    def center_on(self, idx, zoom: float | None = None) -> None:
        self.set_view(np.asarray(idx, float) * self.spacing, zoom)

    def zoom_for(self, fov_mm: float) -> float:
        try:
            px = float(max(min(self.qtv.canvas.size), 100)) if self.qtv is not None else 600.0
        except Exception:  # noqa: BLE001
            px = 600.0
        return px / max(float(fov_mm), 10.0)

    # ------------------------------------------------------------------ mouse
    def _on_wheel(self, vm, event):
        self.user_interacted.emit()
        step = int(np.sign(event.delta[1]))
        if "Control" in event.modifiers:
            vm.scene.camera.zoom = float(vm.scene.camera.zoom) * 1.15**step
        elif step:
            vm.dims.set_point(0, float(np.clip(self.z + self._up * step, 0, self.shape[0] - 1)) * self.spacing[0])

    def _on_press(self, _vm, event):
        self.user_interacted.emit()
        if event.button != 2:
            return
        pos = np.asarray(event.position, float)
        moved = False
        yield
        while event.type == "mouse_move":
            moved = True
            yield
        if not moved:  # leave napari's mouse handler before a menu opens
            idx = self.world_to_index(pos)
            QTimer.singleShot(0, lambda: self.context_requested.emit(self, idx))

    def _on_double(self, _vm, event):
        idx = self.world_to_index(event.position)
        QTimer.singleShot(0, lambda: self.double_clicked.emit(self, idx))

    def _on_cursor(self, _ev=None):
        if not self.vm.mouse_over_canvas:
            self.readout.setText("")
            return
        idx = self.world_to_index(self.vm.cursor.position)
        txt = f"{float(self.vol.data[tuple(idx)]):.0f} HU"
        lid = self.visible_lesion_at(idx)
        if lid:
            txt = esc(f"#{lid} {self.ws.registry.lesions[lid].name}") + GAP + txt
        elif self._cand_map is not None and int(self._cand_map[tuple(idx)]):
            txt = f"candidate c{int(self._cand_map[tuple(idx)])}{GAP}{txt}"
        self.readout.setText(txt)
        self.readout.setToolTip(f"voxel [z, y, x] = {idx}")

    def visible_lesion_at(self, idx) -> int:
        """Registry lesion id drawn at voxel idx (0: none, or hidden)."""
        lid = int(self.labels.data[tuple(int(i) for i in idx)])
        return lid if lid and lid not in self.hidden and lid in self.ws.registry.lesions else 0

    def _on_dims(self, _ev=None):
        if self.z != self._z_last:
            self._z_last = self.z
            self.refresh_tags()
            self._on_cursor()

    # ------------------------------------------------------------------ refresh
    def refresh_labels(self) -> None:
        lm = self.ws.registry.label_map(self.visit)
        if self.labels.data is not lm:  # the registry was reloaded
            self.labels.data = lm
            self.focus.data = lm
        self.labels.colormap = lesion_colormap(self.ws.registry, self.hidden)
        self.labels.refresh()
        if self.focus.visible:
            self.focus.refresh()

    def refresh_candidates(self, show: bool = True) -> None:
        entry = self.ws.cands.get(self.index)
        if not entry:
            if self.cands is not None:
                self.cands.visible = False
            self._cand_map = None
            return
        cmap = entry["map"]
        if self.cands is None:
            self.cands = self.vm.add_labels(cmap, name="candidates", opacity=0.75, scale=tuple(self.spacing))
            self.cands.contour = 1
            self.vm.layers.move(self.vm.layers.index(self.cands), 1)  # right above the CT
        elif self.cands.data is not cmap:
            self.cands.data = cmap
        d = {None: TRANSPARENT, 0: TRANSPARENT}
        for cid, c in list(entry["items"].items()):
            d[int(cid)] = CAND_RGBA if c.get("state") == "open" else TRANSPARENT
        self.cands.colormap = DirectLabelColormap(color_dict=d)
        self.cands.visible = show
        self._cand_map = cmap
        self.cands.refresh()

    def refresh_marks(self) -> None:
        """Long and short axis and the lesion points, from the registry findings at this visit."""
        shapes, colors, self._sizes = [], [], {}  # _sizes: lesion id -> [(slice, text)]
        pts, pcol, psym = [], [], []
        for l in sorted(list(self.ws.registry.lesions.values()), key=lambda l: l.id):
            f = l.findings.get(self.index)
            if f is None or l.role == "rejected" or l.id in self.hidden:
                continue
            m = f.measurement or {}
            if m.get("ld_line") and f.status == "present":
                node_sa = l.is_node and m.get("sa_max_slice") != m.get("ld_slice")  # a node's largest short axis
                for key, color in (("ld_line", LD_COLOR), ("sa_line", SA_COLOR), ("sa_max_line", SA_COLOR)):
                    if m.get(key) and (key != "sa_max_line" or node_sa):
                        shapes.append(np.asarray(m[key], float))
                        colors.append(color)
                self._sizes[l.id] = [(m.get("ld_slice"), f"{m['ld_mm']:.1f} × {m.get('sa_mm') or 0:.1f} mm")] + (
                    [(m.get("sa_max_slice"), f"short axis {m['sa_max_mm']:.1f} mm")] if node_sa else [])  # fmt: skip
            if f.point is not None:
                pts.append([float(c) for c in f.point])
                pcol.append(lesion_rgba(l.id))
                psym.append("cross" if f.provenance == "registration" else "disc")
        self.lines.data = []
        if shapes:
            self.lines.add_lines(shapes, edge_color=colors, edge_width=[0.7] * len(shapes))
        shown, self.points.visible = self.points.visible, True  # napari does not re-slice a hidden layer: it would
        self.points.data = np.asarray(pts, float).reshape(-1, 3)  # index the new points with the old slice
        if pts:
            self.points.face_color = np.asarray(pcol)
            self.points.border_color = "white"
            self.points.symbol = psym
        self.points.visible = shown
        self.refresh_tags()

    def refresh_tags(self) -> None:
        """'#id' next to every lesion on this slice ('c#' for open candidates), and long × short axis below the
        focused lesion."""
        z, reg = self.z, self.ws.registry
        pts, labels, colors = [], [], []
        up = self.vm.scene.camera.orientation2d[0] == "up"
        right = self.vm.scene.camera.orientation2d[1] == "right"

        def corner(sl, top=True):  # the screen's upper (or lower) right corner of a lesion on this slice
            ys, xs = sl
            return [z, ys.stop + 1 if up == top else ys.start - 2, xs.stop + 1 if right else xs.start - 2]

        sl2 = np.asarray(self.labels.data[z])
        if sl2.any():
            for lid, sl in enumerate(ndi.find_objects(sl2), start=1):
                if sl is None or lid not in reg.lesions or lid in self.hidden:
                    continue
                l = reg.lesions[lid]
                pts.append(corner(sl))
                labels.append(f"#{lid} {l.name}" if self.show_names else f"#{lid}")
                colors.append("#888888" if l.role == "rejected" else _hex(lesion_rgba(lid)))
                for at, size in self._sizes.get(lid, []) if lid == self.focus_id and self.lines.visible else []:
                    if at == z:
                        pts.append(corner(sl, top=False))
                        labels.append(size)
                        colors.append("#ffffff")
        if self._cand_map is not None and self.cands is not None and self.cands.visible:
            c2 = np.asarray(self._cand_map[z])
            items = self.ws.cands.get(self.index, {}).get("items", {})
            if c2.any():
                for cid, sl in enumerate(ndi.find_objects(c2), start=1):
                    if sl is not None and items.get(cid, {}).get("state") == "open":
                        pts.append(corner(sl))
                        labels.append(f"c{cid}")
                        colors.append("#dddddd")
        self.tags.data = np.asarray(pts, float).reshape(-1, 3)
        self.tags.features = {"label": np.asarray(labels, object), "color": np.asarray(colors, object)}
        self.tags.text = self._tag_text

    def set_focus_lesion(self, lesion_id: int | None) -> None:
        self.focus_id = None if lesion_id in self.hidden else lesion_id
        self.focus.colormap = _single_colormap(self.focus_id)
        self.focus.visible = self.focus_id is not None
        if self.focus.visible:
            self.focus.refresh()
        self.refresh_tags()

    def show_cursor(self, idx) -> None:
        if idx is None:
            self.cursor.data = np.empty((0, 3))
            return
        p = np.asarray(idx, float).copy()
        p[0] = self.z
        self.cursor.data = p[None]

    def close(self) -> None:
        if self.qtv is not None:
            try:
                self.qtv.close()
            except Exception:  # noqa: BLE001
                pass


class VisitStrip(QWidget):
    """The visit panels in a splitter, under one toolbar (CT window, what is drawn, visit selector, focus)."""

    context_requested = Signal(object, object)   # panel, [z, y, x]
    lesion_double_clicked = Signal(int)
    focus_cleared = Signal()

    MAX_VISIBLE = 3
    SHOW = (("candidates", "Candidates", True), ("marks", "Long and short axis", True), ("points", "Points", True),
            ("names", "Lesion names", False), ("cross", "Crosshair", True), ("link", "Link the visits", True),
            ("follow", "Follow the agent", True))  # fmt: skip

    def __init__(self, ws, canvas: bool = True, parent=None):
        super().__init__(parent)
        self.ws, self.canvas = ws, canvas
        self.study = ws.study
        self.panels: dict[int, VisitPanel] = {}
        self.visible: list[int] = []
        self.offsets: dict[int, np.ndarray] = {}
        self.window = WINDOWS["soft"]
        self.focus_id: int | None = None
        self.working_id: int | None = None
        self.hidden: set[int] = set()  # lesion ids hidden in every panel (one set object shared with the panels)
        self.last_user_action = 0.0
        self._syncing = False
        self._pulse_k = 0
        self._pulse = QTimer(self)
        self._pulse.setInterval(90)
        self._pulse.timeout.connect(self._on_pulse)

        self.setStyleSheet(SHEET)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addLayout(self._build_toolbar())
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        lay.addWidget(self.splitter, stretch=1)
        for v in self.study.visits:  # default alignment: the volume centres (scanner origins differ between visits)
            vol = self.study.volume(v)
            self.offsets[v.index] = np.asarray(vol.shape, float) * np.asarray(vol.spacing, float) / 2
        self.set_visible([v.index for v in self.study.visits[: self.MAX_VISIBLE]])

    # ------------------------------------------------------------------ toolbar
    def _build_toolbar(self):
        row = QHBoxLayout()
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(2)
        self.window_buttons = {}
        group = QButtonGroup(self)
        for i, (name, w) in enumerate(WINDOWS.items()):
            b = flat_button(name, f"{name} window: {w[0]:.0f} to {w[1]:.0f} HU (key {i + 1})", checkable=True)
            group.addButton(b)
            b.clicked.connect(lambda _=False, n=name: self.set_window(n))
            self.window_buttons[name] = b
            row.addWidget(b)
        self.window_buttons["soft"].setChecked(True)
        row.addSpacing(10)
        show = flat_button("Show ▾", "what is drawn on the scans")
        menu = QMenu(show)
        self.show: dict = {}  # key -> checkable action
        for key, title, on in self.SHOW:
            if key == "link":
                menu.addSeparator()
            a = menu.addAction(title)
            a.setCheckable(True)
            a.setChecked(on)
            self.show[key] = a
        show.setMenu(menu)
        show.setPopupMode(QToolButton.InstantPopup)
        row.addWidget(show)
        s = self.show
        s["candidates"].toggled.connect(lambda on: self._each(lambda p: p.refresh_candidates(on) or p.refresh_tags()))
        s["marks"].toggled.connect(lambda on: self._each(lambda p: setattr(p.lines, "visible", on) or p.refresh_tags()))
        s["points"].toggled.connect(lambda on: self._each(lambda p: setattr(p.points, "visible", on)))
        s["names"].toggled.connect(lambda on: self._each(lambda p: setattr(p, "show_names", on) or p.refresh_tags()))
        s["cross"].toggled.connect(lambda on: on or self._each(lambda p: p.show_cursor(None)))
        row.addStretch(1)
        self.visit_buttons: dict[int, QToolButton] = {}
        if len(self.study.visits) > self.MAX_VISIBLE:
            for v in self.study.visits:
                b = flat_button(v.name, visit_title(v).replace(GAP, ", "), checkable=True)
                b.clicked.connect(lambda checked, i=v.index: self._toggle_visit(i, checked))
                self.visit_buttons[v.index] = b
                row.addWidget(b)
            row.addSpacing(10)
        self.focus_label = QLabel("")  # the focused lesion
        row.addWidget(self.focus_label)
        self.clear_focus_btn = flat_button("✕", "clear the focus")
        self.clear_focus_btn.setVisible(False)
        self.clear_focus_btn.clicked.connect(lambda: (self.set_focus(None), self.focus_cleared.emit()))
        row.addWidget(self.clear_focus_btn)
        keys = (("Wheel", "slices"), ("Ctrl + wheel", "zoom"), ("Drag", "pan"),
                ("Double-click", "focus a lesion at all visits"),
                ("Right-click", "segment a lesion, or change the one under the mouse"))  # fmt: skip
        help_btn = flat_button("?", "<table cellspacing='4'>" + "".join(
            f"<tr><td><b>{k}</b></td><td>{v}</td></tr>" for k, v in keys) + "</table>")  # fmt: skip
        help_btn.clicked.connect(lambda: QToolTip.showText(QCursor.pos(), help_btn.toolTip()))
        row.addWidget(help_btn)
        return row

    def _toggle_visit(self, index: int, on: bool):
        vis = list(self.visible)
        if on and index not in vis:
            vis.append(index)
            if len(vis) > self.MAX_VISIBLE:
                vis.pop(next(i for i, v in enumerate(vis) if v != index and v != self.study.baseline.index))
        elif not on and index in vis and len(vis) > 1:
            vis.remove(index)
        self.set_visible(sorted(vis))

    def _each(self, fn):
        for p in self.panels.values():
            fn(p)

    # ------------------------------------------------------------------ panels
    def panel(self, index: int, create: bool = False) -> VisitPanel | None:
        if index not in self.panels and create:
            p = VisitPanel(self.ws, self.study.visit(index), canvas=self.canvas, window=self.window,
                           hidden=self.hidden)  # fmt: skip
            p.vm.dims.events.point.connect(lambda e=None, i=index: self._sync_from(i))
            p.vm.scene.camera.events.center.connect(lambda e=None, i=index: self._sync_from(i))
            p.vm.scene.camera.events.zoom.connect(lambda e=None, i=index: self._sync_from(i))
            p.vm.cursor.events.position.connect(lambda e=None, i=index: self._cursor_from(i))
            p.vm.events.mouse_over_canvas.connect(lambda e=None, i=index: self._mouse_left(i))
            p.context_requested.connect(self.context_requested)
            p.double_clicked.connect(self._on_double)
            p.user_interacted.connect(self._touch)
            p.show_names = self.show["names"].isChecked()
            p.refresh_candidates(self.show["candidates"].isChecked())
            p.lines.visible = self.show["marks"].isChecked()
            p.points.visible = self.show["points"].isChecked()
            if self.focus_id is not None:
                p.set_focus_lesion(self.focus_id)
            self.panels[index] = p
            lead = next((i for i in self.visible if i in self.panels and i != index), None)
            if lead is not None:  # line the new panel up with the others
                self._sync_from(lead)
        return self.panels.get(index)

    def set_visible(self, indices) -> None:
        indices = [i for i in indices if any(v.index == i for v in self.study.visits)][: self.MAX_VISIBLE]
        for i in indices:
            self.panel(i, create=True)
        # reparent into the splitter BEFORE showing: a canvas shown as a top-level window first breaks its GL context
        for k, i in enumerate(sorted(indices)):
            self.splitter.insertWidget(k, self.panels[i].widget)
        for i, p in self.panels.items():
            p.widget.setVisible(i in indices)
        self.visible = sorted(indices)
        for i, b in self.visit_buttons.items():
            b.setChecked(i in self.visible)
        n = len(self.visible)
        if n:
            self.splitter.setSizes([1000] * n + [0] * (self.splitter.count() - n))

    def ensure_visible(self, index: int) -> None:
        if index in self.visible:
            return
        vis = list(self.visible) + [index]
        while len(vis) > self.MAX_VISIBLE:
            vis.remove(next(v for v in vis if v not in (index, self.study.baseline.index)))
        self.set_visible(sorted(vis))

    # ------------------------------------------------------------------ window
    def set_window(self, name: str) -> None:
        self.window = WINDOWS[name]
        self.window_buttons[name].setChecked(True)
        for p in self.panels.values():
            p.ct.contrast_limits = self.window

    # ------------------------------------------------------------------ sync
    def _touch(self) -> None:
        self.last_user_action = time.time()

    def user_active(self, seconds: float = 2.5) -> bool:
        return time.time() - self.last_user_action < seconds

    def _sync_from(self, index: int) -> None:
        if self._syncing or not self.show["link"].isChecked() or index not in self.panels:
            return
        self._syncing = True
        try:
            src = self.panels[index]
            frame = np.array([src.vm.dims.point[0], *src.camera_center()]) - self.offsets[index]
            for j, p in self.panels.items():
                if j != index:
                    p.set_view(frame + self.offsets[j], src.vm.scene.camera.zoom)
        finally:
            self._syncing = False

    def _cursor_from(self, index: int) -> None:
        if not self.show["cross"].isChecked() or index not in self.panels:
            return
        src = self.panels[index]
        if not src.vm.mouse_over_canvas:
            return
        frame = np.asarray(src.vm.cursor.position, float)[-3:] - self.offsets[index]
        src.show_cursor(None)
        for j, p in self.panels.items():
            if j != index:
                p.show_cursor(p.world_to_index(frame + self.offsets[j]))

    def _mouse_left(self, index: int) -> None:
        if not self.panels[index].vm.mouse_over_canvas:
            self._each(lambda p: p.show_cursor(None))

    def lock_on(self, anchors: dict) -> None:
        """anchors: visit index -> [z, y, x] of the same lesion. Visits without an anchor keep their offset
        relative to the first anchored visit."""
        anchored = {i: np.asarray(a, float) * np.asarray(self.study.volume(i).spacing, float)
                    for i, a in anchors.items() if a is not None}  # fmt: skip
        if not anchored:
            return
        ref = next(iter(anchored))
        old_ref = self.offsets[ref].copy()
        for v in self.study.visits:
            i = v.index
            self.offsets[i] = anchored[i] if i in anchored else self.offsets[i] - old_ref + anchored[ref]

    def go_to(self, index: int, idx, zoom: float | None = None) -> None:
        """Centre visit `index` at voxel `idx`; linked panels follow."""
        self.ensure_visible(index)
        self.panel(index, create=True).center_on(idx, zoom)
        self._sync_from(index)

    # ------------------------------------------------------------------ lesion focus
    def focus_lesion(self, lesion_id: int, zoom: bool = True) -> bool:
        """Every visit jumps to this lesion (the slice of its long axis); False if it has no position anywhere."""
        anchors = {v.index: lesion_anchor(self.ws, lesion_id, v.index) for v in self.study.visits}
        if not any(a is not None for a in anchors.values()):
            return False
        self.lock_on(anchors)
        self.set_focus(lesion_id)
        l = self.ws.registry.lesions[lesion_id]
        ld = max([(f.measurement or {}).get("ld_mm") or 0 for f in l.findings.values()] + [10])
        lead = next((i for i in self.visible if anchors.get(i) is not None), None)
        if lead is None:
            lead = next(i for i, a in anchors.items() if a is not None)
            self.ensure_visible(lead)
        p = self.panel(lead, create=True)
        zf = p.zoom_for(max(MIN_FOV_MM, 4.0 * ld)) if zoom else None
        was, self._syncing = self._syncing, True
        try:
            for i, q in self.panels.items():
                a = anchors.get(i)
                q.set_view(np.asarray(a, float) * q.spacing if a is not None else
                           np.asarray(anchors[lead], float) * p.spacing - self.offsets[lead] + self.offsets[i], zf)  # fmt: skip
        finally:
            self._syncing = was
        return True

    def set_focus(self, lesion_id: int | None) -> None:
        self.focus_id = lesion_id if lesion_id in self.ws.registry.lesions else None
        self._apply_highlight()
        self.clear_focus_btn.setVisible(self.focus_id is not None)
        if self.focus_id is None:
            self.focus_label.setText("")
            return
        l = self.ws.registry.lesions[self.focus_id]
        self.focus_label.setText(f"<b style='color:{_hex(lesion_rgba(l.id))}'>#{l.id} {l.name}</b>")

    def set_working(self, lesion_id: int | None, running: bool) -> None:
        """The lesion the agent is working on: a pulsing fill while a tool runs."""
        if (lesion_id if running else None) == self.working_id:
            return
        self.working_id = lesion_id if running else None
        if self.working_id is not None:
            self._pulse.start()
        else:
            self._pulse.stop()
        self._apply_highlight()

    def _apply_highlight(self) -> None:
        hid = self.working_id if self.working_id is not None else self.focus_id
        for p in self.panels.values():
            p.set_focus_lesion(hid)
            p.focus.opacity = 0.3

    def _on_pulse(self) -> None:
        self._pulse_k += 1
        op = 0.18 + 0.32 * (0.5 + 0.5 * np.sin(self._pulse_k * 0.35))
        for p in self.panels.values():
            p.focus.opacity = float(op)

    def _on_double(self, panel: VisitPanel, idx) -> None:
        lid = panel.visible_lesion_at(idx)
        if lid:
            self.lesion_double_clicked.emit(lid)

    # ------------------------------------------------------------------ visibility
    def set_hidden(self, ids) -> None:
        """Lesions not drawn at any visit; kept across refreshes."""
        ids = {int(i) for i in ids}
        if ids == self.hidden:
            return
        self.hidden.clear()
        self.hidden.update(ids)
        for p in self.panels.values():
            p.labels.colormap = lesion_colormap(self.ws.registry, self.hidden)
            p.refresh_marks()
        self._apply_highlight()

    # ------------------------------------------------------------------ refresh
    def refresh(self, visits=None) -> None:
        idx = list(self.panels) if not visits else [i for i in visits if i in self.panels]
        for i in idx:
            p = self.panels[i]
            p.refresh_labels()
            p.refresh_candidates(self.show["candidates"].isChecked())
            p.refresh_marks()
        for i, p in self.panels.items():  # colours and names may have changed at every visit
            if i not in idx:
                p.labels.colormap = lesion_colormap(self.ws.registry, self.hidden)
                p.refresh_tags()
        if self.focus_id is not None and self.focus_id not in self.ws.registry.lesions:
            self.set_focus(None)

    def set_activity(self, index: int | None, text: str | None, color: str = "#4dabf7") -> None:
        for i, p in self.panels.items():
            p.set_badge(text if i == index else None, color)

    def close_all(self) -> None:
        for p in self.panels.values():
            p.close()


def lesion_anchor(ws, lesion_id: int, index: int):
    """Where to look at a lesion at a visit: the slice of its long axis at the mask centre, else its point."""
    l = ws.registry.lesions.get(lesion_id)
    f = l.findings.get(index) if l else None
    if f is None:
        return None
    m = f.measurement or {}
    if m.get("n_voxels") and m.get("centroid") is not None:
        c = m["centroid"]
        return [int(m.get("ld_slice") if m.get("ld_slice") is not None else c[0]), float(c[1]), float(c[2])]
    return [float(c) for c in f.point] if f.point is not None else None
