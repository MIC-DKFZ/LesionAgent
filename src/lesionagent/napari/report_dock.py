"""RECIST report: the best overall response, the baseline sum and the number of targets as labelled figures, one row
per visit (sum of the target diameters, its change from baseline and from the nadir, target / non-target / new-lesion /
overall response, mm to the PR and PD thresholds), a chart of the sum over time with the PR and PD zones, and the
targets with the agent's reasons for the set. The guideline engine computes it from the registry (`registry.report()`)
after every change, as soon as targets exist.
"""

from __future__ import annotations

import re

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
from qtpy.QtCore import Qt
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel, QScrollArea, QSizePolicy,
                            QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)  # fmt: skip

from ..core.recist import PD_ABSOLUTE_MM, PD_THRESHOLD, PR_THRESHOLD
from ..core.render import lesion_color
from .style import BAD, INK, MUTED, RESPONSE_COLORS, RESPONSE_TIPS, RULE, SHEET, WARN, caption, esc, named, pill

BG, GRID = "#262930", RULE  # napari's dark canvas, the grid of the chart
PR_PCT, PD_PCT = round(-100 * PR_THRESHOLD), round(100 * PD_THRESHOLD)
COLS = [("visit", ""), ("day", "days from baseline"),
        ("sum", "sum of the target diameters (mm): long axis of tumours, short axis of lymph nodes"),
        ("vs baseline", f"change of the sum from baseline; partial response needs ≤ −{PR_PCT} %"),
        ("vs nadir", f"change from the smallest sum so far; progression needs ≥ +{PD_PCT} % and ≥ {PD_ABSOLUTE_MM:.0f} mm"),
        ("targets", "response of the target lesions"), ("non-targets", "response of the non-target lesions"),
        ("new", "an unequivocal new lesion at this visit"), ("overall", "overall response at this visit"),
        ("to PR", "mm the sum still has to shrink for a partial response"),
        ("to PD", "mm the sum may still grow before progression; yellow: less than 5 mm"), ("", "")]  # fmt: skip
NUMBERS = (1, 2, 3, 4, 9, 10)  # right-aligned columns


def _pct(x):
    return "–" if x is None else f"{100 * x:+.1f} %"


def _mm(x):
    return "–" if x is None else f"{x:.1f}"


def pd_thresholds(base: float, sums: list) -> list:
    """The sum at which each follow-up would be progression: max(1.2 x nadir, nadir + 5 mm), nadir before it."""
    out, nadir = [], base
    for s in sums:
        out.append(max((1 + PD_THRESHOLD) * nadir, nadir + PD_ABSOLUTE_MM))
        if s is not None:
            nadir = min(nadir, s)
    return out


class ReportDock(QWidget):
    def __init__(self, ws, parent=None):
        super().__init__(parent)
        self.ws = ws
        self.setStyleSheet(SHEET)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(4)
        self.empty = named(QLabel("No targets yet"), "muted")
        lay.addWidget(self.empty)
        self.figures = QWidget()  # the best overall response, the baseline sum, the number of targets
        row = QHBoxLayout(self.figures)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.header, self.base, self.count = named(QLabel(), "figure"), named(QLabel(), "figure"), named(QLabel(), "figure")
        for title, value in (("Best response", self.header), ("Baseline sum", self.base), ("Targets", self.count)):
            tile = named(QFrame(), "tile")
            tl = QHBoxLayout(tile)
            tl.setContentsMargins(10, 4, 10, 4)
            tl.setSpacing(8)
            tl.addWidget(named(QLabel(title), "caption"))
            tl.addWidget(value)
            row.addWidget(tile)
        row.addStretch(1)
        lay.addWidget(self.figures)
        self.alerts = QLabel("")  # rule violations and measurements close to a threshold
        self.alerts.setTextFormat(Qt.RichText)
        self.alerts.setWordWrap(True)
        lay.addWidget(self.alerts)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels([c for c, _ in COLS])
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        for c, (_, tip) in enumerate(COLS):
            self.table.horizontalHeaderItem(c).setToolTip(tip)
            if c in NUMBERS:
                self.table.horizontalHeaderItem(c).setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.table.horizontalHeader().setMinimumSectionSize(10)
        self.table.horizontalHeader().setDefaultSectionSize(10)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(len(COLS) - 1, QHeaderView.Stretch)  # an empty last column
        lay.addWidget(self.table)
        self.split = QSplitter(Qt.Horizontal)
        self.fig = Figure(figsize=(4.2, 2.4), dpi=100, facecolor=BG)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumSize(200, 120)
        self.canvas.mpl_connect("resize_event", lambda _e: self.fig.tight_layout(pad=0.4))
        self.split.addWidget(self.canvas)
        self.notes = QLabel("")  # the targets and why, the non-target groups, notes on a visit
        self.notes.setTextFormat(Qt.RichText)
        self.notes.setWordWrap(True)
        self.notes.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.notes.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.notes.setMargin(2)
        self.notes.setMinimumWidth(1)
        self.notes.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Maximum)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setAlignment(Qt.AlignTop)
        scroll.setMinimumWidth(120)
        scroll.setWidget(self.notes)
        self.split.addWidget(scroll)
        self.split.setSizes([500, 500])
        lay.addWidget(self.split, stretch=1)
        lay.addStretch(0)
        self.refresh()

    def refresh(self, rep: dict | None = None) -> None:
        reg = self.ws.registry
        try:
            if rep is None:
                rep = reg.report() if reg.targets() else None
        except Exception as e:  # noqa: BLE001 - the engine refuses incomplete input
            rep, msg = None, f"<span style='color:{BAD}'>{esc(e)}</span>"
        else:
            msg = "No targets yet"
        for w in (self.figures, self.alerts, self.table, self.split):
            w.setVisible(rep is not None)
        self.empty.setVisible(rep is None)
        if rep is None:
            self.empty.setText(msg)
            return
        bor = rep.get("best_overall_response") or "–"
        tps = rep.get("timepoints", [])
        pill(self.header, bor, RESPONSE_COLORS.get(bor, MUTED))
        self.header.setToolTip(RESPONSE_TIPS.get(bor, ""))
        self.base.setText(f"{rep.get('baseline_sld_mm', 0):.1f} mm")
        self.count.setText(str(len(reg.targets())))
        alerts = [(BAD, v) for v in rep.get("target_rule_violations") or []]
        near = [t for t in tps if any(t.get(k) is not None and 0 < t[k] < 5 for k in ("mm_to_pd", "mm_to_pr"))]
        if near:
            alerts.append((WARN, "Within 5 mm of a threshold at " + ", ".join(f"v{t['visit']}" for t in near)))
        bd = rep.get("pd_backdating")
        if bd:
            alerts.append(("#ffa94d", f"New lesion confirmed at v{bd['confirmed_at_visit']}: if it is the equivocal "
                           f"finding of v{bd['pd_dated_to_visit']}, progression dates back to that visit"))  # fmt: skip
        self.alerts.setText("<br>".join(f"<span style='color:{c}'>{esc(t)}</span>" for c, t in alerts))
        self.alerts.setVisible(bool(alerts))
        day = {v.index: v.day for v in self.ws.study.visits}
        rows = [{"visit": self.ws.study.baseline.index, "sld_mm": rep.get("baseline_sld_mm"), "baseline": True}] + tps
        self.table.setRowCount(len(rows))
        self.table.setColumnHidden(1, all(d is None for d in day.values()))
        for r, t in enumerate(rows):
            d = t.get("day", day.get(t["visit"]))
            vals = [f"v{t['visit']}", "" if d is None else str(d), _mm(t["sld_mm"])]
            if t.get("baseline"):
                vals += ["baseline"] + [""] * 8
            else:
                vals += [_pct(t["change_from_baseline"]), _pct(t["change_from_nadir"]), t["target_response"] or "–",
                         t["non_target_response"] or "–", "yes" if t["new_lesion"] else "no", t["overall"],
                         _mm(t["mm_to_pr"]), _mm(t["mm_to_pd"]), ""]  # fmt: skip
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                color = RESPONSE_COLORS.get(v) if c in (5, 6, 8) else None
                if (c == 7 and v == "yes") or v == "baseline":
                    color = BAD if c == 7 else MUTED
                if c == 10 and t.get("mm_to_pd") is not None and 0 < t["mm_to_pd"] < 5:
                    color = WARN
                if color:
                    it.setForeground(QBrush(QColor(color)))
                if c in NUMBERS:
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                it.setToolTip(RESPONSE_TIPS.get(v, ""))
                f = it.font()
                f.setBold(c == 8)
                it.setFont(f)
                self.table.setItem(r, c, it)
        self._fit_table()
        self.notes.setText(self._notes(rep, tps))
        self._plot(rep)

    def _notes(self, rep: dict, tps: list) -> str:
        """Rich text beside the chart: notes on a visit, one row per target, the agent's reasons, the non-targets."""
        reg = self.ws.registry
        just = (rep.get("justification") or self.ws.target_justification or "").strip()
        groups = rep.get("non_target_groups") or self.ws.non_target_groups
        unc = rep.get("selection_uncertainty") or {}
        ids = lambda xs: " ".join(f"#{i}" for i in xs)  # noqa: E731
        muted = lambda t: f"<span style='color:{MUTED}'>{t}</span>"  # noqa: E731
        small = lambda t: f"<span style='color:{MUTED}; font-size:8pt'>{t}</span>"  # noqa: E731
        block = lambda html, gap=4: f"<p style='margin:{gap}px 0 0 0'>{html}</p>"  # noqa: E731 - a gap above it
        by_note: dict = {}  # the same note at several visits is shown once
        for t in tps:
            for note in t.get("notes") or []:
                by_note.setdefault(note, []).append(f"v{t['visit']}")
        out = [block(f"<b>{', '.join(vs)}</b>&nbsp; {esc(note)}") for note, vs in by_note.items()]
        rows = "".join(  # the lesion's colour, id and name (which may wrap)
            f"<tr><td width='16'><span style='color:{lesion_color(l.id)}'>■</span></td><td width='30'><b>#{l.id}</b></td>"
            f"<td>{esc(l.name).replace('_', '_&#8203;')}</td></tr>" for l in reg.targets())  # fmt: skip
        out.append(block(caption("Targets")) + f"<table cellspacing='0' cellpadding='1' width='100%'>{rows}</table>")
        if just:  # the agent's reasons for this set, one sentence per line
            out.append(block(small("<br>".join(esc(x) for x in re.split(r"(?<=[.;])\s+(?=[A-Z#])", just))), 0))
        if groups:
            out.append(block(caption("Non-targets") + "&nbsp; " + "<br>".join(
                f"{esc(g['label'])}&nbsp; {muted(ids(g['lesions']))}" for g in groups)))  # fmt: skip
        if unc.get("sets") and float(unc.get("stability", 0)) < 1:  # another plausible target set changes a response
            flip = unc.get("lesions_that_flip") or []
            out.append(block(caption("Target choice") + f"<br>{unc['sets']} plausible sets, same responses in "
                             f"{100 * float(unc.get('stability', 0)):.0f} %"
                             + (f"; changes with {ids(flip)}" if flip else "")))  # fmt: skip
        return "".join(out).replace("margin:4px", "margin:0", 1)  # no gap above the first

    def _fit_table(self) -> None:
        """The table is as tall as its rows (plus the scrollbar of a narrow panel)."""
        hh, bar = self.table.horizontalHeader(), self.table.horizontalScrollBar()
        wide = hh.length() > self.table.viewport().width() + 2
        self.table.setFixedHeight(hh.height() + self.table.rowCount() * 22 + 4 + (bar.sizeHint().height() if wide else 0))

    def resizeEvent(self, ev):  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        self._fit_table()

    # ------------------------------------------------------------------ chart
    def _plot(self, rep):
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111, facecolor=BG)
        for k, s in ax.spines.items():
            s.set_visible(k in ("left", "bottom"))
            s.set_color("#555")
        ax.tick_params(colors="#bbb", labelsize=7, length=2)
        study = self.ws.study
        days = [v.day if v.day is not None else i * 60 for i, v in enumerate(study.visits)]
        tps = {t["visit"]: t for t in rep.get("timepoints", [])}
        bl = float(rep.get("baseline_sld_mm") or 0.0)
        fu = [(d, tps.get(v.index)) for v, d in zip(study.visits[1:], days[1:])]
        pd_thr = pd_thresholds(bl, [t["sld_mm"] if t else None for _, t in fu])
        pts = [(days[0], bl, "", INK)] + [(d, t["sld_mm"], t["overall"] + " ", RESPONSE_COLORS.get(t["overall"], INK))
                                          for d, t in fu if t and t["sld_mm"] is not None]  # fmt: skip
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        pad = 0.06 * max(days[-1] - days[0], 1)
        lo, hi = days[0] - pad, days[-1] + pad
        top = max(ys + pd_thr + [bl]) * 1.18 + 5
        # zones: partial response below 0.7 x baseline; progression above the threshold of each visit (a step)
        pr, prc, pdc = (1 + PR_THRESHOLD) * bl, RESPONSE_COLORS["PR"], RESPONSE_COLORS["PD"]
        ax.axhspan(0, pr, color=prc, alpha=0.09, lw=0)
        ax.axhline(pr, color=prc, lw=0.9, ls="--", alpha=0.7)
        mid = (days[0] + days[1]) / 2  # between the labels of the first two visits
        ax.text(mid, pr, "partial response", color=prc, fontsize=7, ha="center", va="top")
        if pd_thr:
            sx, sy = [lo] + days[1:] + [hi], [pd_thr[0]] + pd_thr + [pd_thr[-1]]
            ax.fill_between(sx, sy, [top] * len(sy), step="pre", color=pdc, alpha=0.09, lw=0)
            ax.step(sx, sy, where="pre", color=pdc, lw=0.9, ls="--", alpha=0.7)
            ax.text(mid, top, "progression", color=pdc, fontsize=7, ha="center", va="top")
        try:  # each target on its own: thin, in the lesion's colour, labelled at its last point
            base, visits, _ = self.ws.registry.engine_inputs()
            ends = []
            for i, b in enumerate(base):
                tp = [(d, y) for d, y in zip(days, [b.value()] + [vv.targets[i].value() for vv in visits]) if y is not None]
                if tp:
                    c = lesion_color(b.lesion_id)
                    ax.plot(*zip(*tp), color=c, lw=1, alpha=0.75, marker="o", ms=2.5, zorder=2)
                    ends.append([tp[-1][1], tp[-1][0], f"#{b.lesion_id}", c])
            ends.sort()
            for k in range(1, len(ends)):  # pushed apart so that the labels never overlap
                ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.1 * top)
            for y, x, lab, c in ends:
                ax.annotate(lab, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=6.5,
                            color=c, annotation_clip=False)  # fmt: skip
        except Exception:  # noqa: BLE001 - incomplete registry
            pass
        ax.plot(xs, ys, color=INK, lw=2, zorder=3)
        ax.scatter(xs, ys, c=[p[3] for p in pts], s=42, zorder=4, edgecolors=BG, linewidths=1.5)
        for x, y, lab, c in pts:
            ax.annotate(f"{lab}{y:.0f} mm", (x, y), textcoords="offset points", xytext=(0, 7), ha="center",
                        va="bottom", fontsize=7, color=c, fontweight="bold", zorder=5,
                        path_effects=[withStroke(linewidth=2.5, foreground=BG)])  # fmt: skip
        ax.set_xticks(days)
        ax.set_xticklabels([v.name + (f"\nday {v.day}" if v.day is not None else "") for v in study.visits], fontsize=7)
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, top)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        fig.tight_layout(pad=0.4)
        self.canvas.draw_idle()
