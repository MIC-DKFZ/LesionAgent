"""The plugin's entry in napari: choose the scans of one patient (or a finished read) and open LesionAgent on them."""

from __future__ import annotations

import json
from pathlib import Path

from qtpy.QtWidgets import (QAbstractItemView, QDockWidget, QFileDialog, QLabel, QLineEdit, QListWidget,
                            QListWidgetItem, QPushButton, QVBoxLayout, QWidget)  # fmt: skip


class OpenStudy(QWidget):
    def __init__(self, napari_viewer, parent=None):
        super().__init__(parent)
        self.viewer = getattr(napari_viewer, "__wrapped__", napari_viewer)  # plugins get a proxy of the viewer
        self.app = None
        self.resume = None
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("CT scans of one patient, baseline first"))
        self.files = QListWidget()
        self.files.setDragDropMode(QAbstractItemView.InternalMove)  # drag to reorder
        lay.addWidget(self.files)
        add, read = QPushButton("Add scans…"), QPushButton("Open a finished read…")
        add.clicked.connect(lambda: self._add())
        read.clicked.connect(self._read)
        lay.addWidget(add)
        lay.addWidget(read)
        self.days = QLineEdit()
        self.days.setPlaceholderText("days from baseline, e.g. 0 63 126 (optional)")
        lay.addWidget(self.days)
        self.open_btn = QPushButton("Open")
        self.open_btn.clicked.connect(self._open)
        lay.addWidget(self.open_btn)
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)
        lay.addStretch(1)

    def _add(self, paths=None):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, "CT scans", "", "Images (*.nii.gz *.nii *.nrrd *.mha *.mhd)")
        for p in paths:  # the list shows the file names; the tooltip holds the path
            item = QListWidgetItem(Path(p).name)
            item.setToolTip(str(p))
            self.files.addItem(item)

    def _read(self):
        folder = QFileDialog.getExistingDirectory(self, "Output folder of a read")
        if folder:
            try:
                run = json.loads((Path(folder) / "run.json").read_text())
            except (OSError, ValueError):
                self.msg.setText("this folder holds no read (no run.json)")
                return
            self.files.clear()
            self._add(run["images"])
            self.days.setText(" ".join(str(d) for d in run["days"] if d is not None))
            self.resume = folder
            self._open()

    def _open(self):
        from ..core.study import Study
        from .app import LesionAgentApp

        try:
            days = [int(d) for d in self.days.text().split()] or None
            study = Study.from_files([self.files.item(i).toolTip() for i in range(self.files.count())], days)
            self.app = LesionAgentApp(study, viewer=self.viewer, resume=self.resume)
        except Exception as e:  # noqa: BLE001 - a wrong file or folder: say so and stay open
            self.msg.setText(str(e))
            return
        dock = self.parent()  # the form has done its job: close its dock
        while dock is not None and not isinstance(dock, QDockWidget):
            dock = dock.parent()
        if dock is not None:
            self.viewer.window.remove_dock_widget(dock)
