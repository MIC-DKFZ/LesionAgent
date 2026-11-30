"""LesionAgentApp: the workspace, the agent session and the panels of the napari window (all on the Qt thread).

    from lesionagent.napari import launch
    viewer, app = launch(["bl.nii.gz", "fu1.nii.gz"], days=[0, 63])

Layout: the visit panels side by side (napari's own canvas is hidden), the lesion table and the RECIST report below
them, the agent on the right. Without a viewer (tests) the widgets are built but not docked. A read writes the same
output folder as `lesionagent run`.

The window process holds the conversation with the LLM; the models and tools run in a worker process (remote.py),
so the window stays responsive and outlives a tool that crashes or runs out of memory.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from qtpy.QtCore import QObject, Qt, QTimer
from qtpy.QtGui import QCursor, QKeySequence, QShortcut
from qtpy.QtWidgets import QApplication, QLabel, QMenu, QWidget

from .. import config, tasks
from ..core.registry import ROLES
from ..core.study import Study
from ..reader import task_text
from ..runtime import resolve_llm
from .agent_dock import AgentDock
from .bridge import AgentRunner, Bridge
from .lesion_dock import LesionTable
from .question import QuestionCard
from .remote import RemoteWorkspace
from .report_dock import ReportDock
from .status import GpuPoller, ReadStatus
from .style import (BAD, GAP, MUTED, ROLE_NAMES, WARN, WINDOWS, activity_is_end, esc, figure, first_line, fmt_args, fmt_s,
                    model_color, model_name)  # fmt: skip
from .viewers import VisitStrip

GPU_TOOLS = {"detect", "segment", "refine_lesion", "totalsegmentator", "track_all"}
USER_CHANGES = "The user changed this in the viewer since your last turn; take it into account:"
RECIST = "RECIST 1.1 read"


def _key(tool, args) -> str:
    return tool + "|" + json.dumps(args or {}, sort_keys=True, default=str)


class LesionAgentApp(QObject):
    def __init__(self, study: Study, out=None, viewer=None, llm: dict | None = None, task: str | None = None,
                 resume=None, canvas: bool = True, session_factory=None, poll_gpu: bool = True,
                 clinician_timeout: float = 600.0):  # fmt: skip
        super().__init__()
        self.viewer = viewer
        self.bridge = Bridge()
        self.ws = RemoteWorkspace(study, out or Path.cwd() / "runs" / time.strftime("%Y%m%d_%H%M%S"),
                                  timeout=clinician_timeout)  # fmt: skip
        self.clinician = self.ws.clinician
        self.ws.on_question = self.bridge.question.emit
        self.status = ReadStatus(self.ws)
        if resume is not None:
            try:
                self.load_registry(resume, refresh=False)
            except Exception:
                self.ws.close()
                raise
        self.ws.listeners.append(self.bridge.ws_listener)
        self.runner = AgentRunner(self.bridge, session_factory)
        self.user_changes: list[str] = []
        self._manual: dict[str, list[str]] = {}  # key -> descriptions of the tool calls started from the window
        self._cards: dict[int, QuestionCard] = {}
        self._dirty: set = set()
        self._closed = self._stopped = False
        self._tick = 0
        self._t0 = time.time()
        self._last_text = ""

        # the tasks on offer: the RECIST read, for one scan also the built-in tasks, and a task text passed in
        self._tasks = {RECIST: None} | ({n.replace("-", " ").capitalize(): n for n in tasks.names()}
                                        if len(study.visits) == 1 else {})  # fmt: skip
        if task is not None and task not in self._tasks.values():
            self._tasks["Custom task"] = task
        self.strip = VisitStrip(self.ws, canvas=canvas)
        c = config.get().llm  # the LLM on offer first: what was passed in, else the settings file
        llm = {k: getattr(c, k) for k in ("backend", "model", "effort", "url", "api_key_file")} | {
            k: v for k, v in (llm or {}).items() if v}  # fmt: skip
        self.agent = AgentDock(llm, [(title, title) for title in self._tasks])
        self.agent.task.setCurrentIndex(max(list(self._tasks.values()).index(task), 0))
        self.lesions = LesionTable(self.ws)
        self.report = ReportDock(self.ws) if len(study.visits) > 1 else None
        self.docks: dict = {}
        self.bar = QLabel("")  # time, cost, output folder and GPU memory, in the window's status bar
        self.bar.setStyleSheet(f"color:{MUTED};")
        self._gpu_text = ""

        b = self.bridge
        b.ws_event.connect(self._on_ws_event)
        b.agent_event.connect(self._on_agent_event)
        b.question.connect(self._on_question)
        b.manual_done.connect(self._on_manual_done)
        self.agent.send_requested.connect(self.send)
        self.agent.stop_requested.connect(self.stop)
        self.agent.new_requested.connect(self.new_conversation)
        self.agent.tool_card_clicked.connect(lambda t, a: self._follow(t, a, force=True))
        self.lesions.lesion_selected.connect(self.focus_lesion)
        self.lesions.tool_requested.connect(self.request_tool)
        self.lesions.ask_agent.connect(self._prefill)
        self.lesions.visibility_changed.connect(self.strip.set_hidden)
        self.strip.lesion_double_clicked.connect(self.focus_lesion)
        self.strip.focus_cleared.connect(lambda: self.lesions.select(None))
        self.strip.context_requested.connect(self._on_panel_menu)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(60)
        self._refresh_timer.timeout.connect(self._do_refresh)
        self._pending: dict = {}  # updates of the visit panels that wait for the next tick
        self._panel_timer = QTimer(self)
        self._panel_timer.setSingleShot(True)
        self._panel_timer.setInterval(50)
        self._panel_timer.timeout.connect(self._update_panels)
        self._clock = QTimer(self)
        self._clock.setInterval(250)
        self._clock.timeout.connect(self._on_clock)
        self._clock.start()
        self.gpu = GpuPoller() if poll_gpu else None
        if self.gpu is not None:
            self.gpu.sample.connect(lambda s: setattr(self, "_gpu_text", s))
        if viewer is not None:
            self._dock_into(viewer)
        QApplication.instance().aboutToQuit.connect(self.shutdown)
        self._on_clock()

    # ------------------------------------------------------------------ layout
    def _dock_into(self, viewer) -> None:
        win, d = viewer.window, self.docks
        qwin = win._qt_window
        self.setParent(qwin)  # the window keeps the app alive, whoever opened it
        d["visits"] = win.add_dock_widget(self.strip, name="Visits", area="left", add_vertical_stretch=False)
        qwin.centralWidget().hide()
        win._qt_viewer.dockLayerList.setVisible(False)
        win._qt_viewer.dockLayerControls.setVisible(False)
        qwin.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        qwin.setCorner(Qt.TopRightCorner, Qt.RightDockWidgetArea)
        d["agent"] = win.add_dock_widget(self.agent, name="Agent", area="right", add_vertical_stretch=False)
        d["lesions"] = win.add_dock_widget(self.lesions, name="Lesions", area="bottom", add_vertical_stretch=False)
        if self.report is not None:
            d["report"] = win.add_dock_widget(self.report, name="RECIST report", area="bottom",
                                              add_vertical_stretch=False)  # fmt: skip
            qwin.splitDockWidget(d["lesions"], d["report"], Qt.Horizontal)
        for dock in d.values():  # fixed panels without title bars: every panel says what it is
            dock.setTitleBarWidget(QWidget())
        qwin.statusBar().addPermanentWidget(self.bar)
        QTimer.singleShot(300, self._resize_docks)
        viewer.title = "LesionAgent"
        for i, name in enumerate(WINDOWS):
            QShortcut(QKeySequence(str(i + 1)), qwin, activated=lambda n=name: self.strip.set_window(n))
        qwin.destroyed.connect(lambda *_: self.shutdown())

    def _resize_docks(self) -> None:
        """Split sizes need a shown window: the agent takes a quarter of the width, the tables a third of the height."""
        d, qwin = self.docks, self.viewer.window._qt_window
        w, h = qwin.width(), qwin.height()
        qwin.resizeDocks([d["agent"]], [max(int(0.25 * w), 380)], Qt.Horizontal)
        qwin.resizeDocks([d["lesions"]], [int(0.32 * h)], Qt.Vertical)
        if "report" in d:
            qwin.resizeDocks([d["lesions"], d["report"]], [int(0.36 * w), int(0.39 * w)], Qt.Horizontal)

    def _on_clock(self) -> None:
        self._tick += 1
        self.agent.set_progress(*self.status.step_states(self._tick), self.status.now(self._tick))
        counters, tip = self.status.counters()  # empty before the first read
        self.bar.setText(GAP.join(x for x in (counters, counters and figure("Results", self.ws.workdir),
                                              self._gpu_text and figure("GPU", self._gpu_text)) if x))  # fmt: skip
        self.bar.setToolTip(tip)

    # ------------------------------------------------------------------ conversation
    def send(self, text: str) -> None:
        if self.runner.busy:
            return
        first = self.runner.session is None
        parts = []
        try:
            if first:
                title = self.agent.task.currentText() or RECIST
                task = task_text(self.ws.study, self._tasks[title])
                (self.ws.workdir / "task.txt").write_text(task)
                if self.ws.registry.lesions:
                    parts.append(f"Note: the workspace already holds {len(self.ws.registry.lesions)} lesions (from an "
                                 "earlier conversation or a loaded read); start from study_info.")  # fmt: skip
                parts.append(task + (f"\n\nNote from the user: {text}" if text else ""))
                self.agent.add_line(f"<b>{esc(title)}</b>", esc(self.agent.llm.name()))
            else:
                parts.append(text)
        except (ValueError, OSError) as e:
            self.agent.add_note(f"<span style='color:{BAD}'>{esc(e)}</span>")
            return
        if self.user_changes:
            parts.insert(0, USER_CHANGES + "\n" + "\n".join(self.user_changes))
            self.user_changes = []
            self.agent.set_pending_changes([])
        if text:
            self.agent.add_user(text)
        settings = self.agent.llm.settings()

        def get_llm():
            self.ws.check_gpu()
            return resolve_llm(**settings)

        self.runner.busy, self._stopped = True, False
        self.agent.set_session(True)
        self.agent.set_busy(True)
        self.status.set_busy(True)
        self.last_sent = "\n\n".join(parts)
        self.runner.send(self.ws, self.last_sent, get_llm)

    def stop(self) -> None:
        self._stopped = True
        self.runner.stop()
        self.clinician.cancel_all()
        self.agent.set_status("stopping")

    def new_conversation(self) -> None:
        self.runner.reset()
        self.agent.set_session(False)
        self.agent.add_line("<b>New read</b>")

    def _prefill(self, text: str) -> None:
        self.agent.input.setPlainText(text)
        self.agent.input.setFocus()

    # ------------------------------------------------------------------ the user's own tool calls
    def request_tool(self, name: str, args: dict, desc: str = "") -> None:
        if name in GPU_TOOLS and self.runner.busy:
            self.agent.add_note(f"<span style='color:{BAD}'>Stop the agent first, or ask it to run {esc(name)}.</span>")
            return
        self._manual.setdefault(_key(name, args), []).append(desc or f"{name} {fmt_args(args)}")
        self.runner.call_tool(self.ws, name, args)

    def _on_manual_done(self, name: str, args: dict, out) -> None:
        q = self._manual.get(_key(name, args)) or []
        desc = q.pop(0) if q else f"{name} {fmt_args(args)}"
        if out.is_error:
            self.agent.add_note(f"<b style='color:{BAD}'>{esc(name)} failed</b><br>{esc(first_line(out.text))}")
            return
        self.user_changes.append(f"- {desc} [{name}({json.dumps(args, default=str)}) -> {first_line(out.text, 300)}]")
        self.agent.set_pending_changes(self.user_changes)

    def _on_panel_menu(self, panel, idx) -> None:
        reg, vi, p = self.ws.registry, panel.index, [int(i) for i in idx]
        m = QMenu(self.strip)
        m.setAttribute(Qt.WA_DeleteOnClose)
        self._menu = m
        lid = panel.visible_lesion_at(idx)
        if lid:
            l = reg.lesions[lid]
            m.addAction(f"Focus #{lid} {l.name}", lambda: self.focus_lesion(lid))
            rm = m.addMenu("Role")
            for r in ROLES:
                rm.addAction(ROLE_NAMES.get(r, r), lambda r=r: self.request_tool(
                    "update_lesion", {"lesion": lid, "role": r}, f"set the role of #{lid} to {r}"))  # fmt: skip
            m.addAction("Reject (not a lesion)", lambda: self.request_tool(
                "update_lesion", {"lesion": lid, "role": "rejected", "notes": "rejected by the user"},
                f"rejected #{lid} {l.name}"))  # fmt: skip
            m.addSeparator()
        cid = int(panel._cand_map[tuple(p)]) if panel._cand_map is not None else 0
        if cid and self.ws.cands.get(vi, {}).get("items", {}).get(cid, {}).get("state") == "open":
            for accept in (True, False):
                d = {"candidate": cid, "accept": accept} | ({} if accept else {"reason": "rejected by the user"})
                m.addAction(f"{'Accept' if accept else 'Reject'} candidate c{cid}", lambda d=d, accept=accept: self.request_tool(
                    "review_candidates", {"visit": vi, "decisions": [d]},
                    f"{'accepted' if accept else 'rejected'} candidate c{cid} at v{vi}"))  # fmt: skip
            m.addSeparator()
        acts = [m.addAction("Segment a lesion here", lambda: self.request_tool(
            "segment", {"point": p, "visit": vi, "notes": "placed by the user"},
            f"segmented a new lesion at {p} in v{vi}"))]  # fmt: skip
        fid = self.strip.focus_id
        if fid in reg.lesions and fid != lid:
            acts.append(m.addAction(f"Segment #{fid} {reg.lesions[fid].name} here", lambda: self.request_tool(
                "segment", {"point": p, "visit": vi, "lesion": fid}, f"re-segmented #{fid} at {p} in v{vi}")))  # fmt: skip
        for a in acts:
            a.setEnabled(not self.runner.busy)
        m.addAction("Tell the agent to look here", lambda: self._prefill(f"Look at {p} in {panel.visit.name}: "))
        m.popup(QCursor.pos())  # non-blocking: no nested event loop

    # ------------------------------------------------------------------ focus / follow
    def focus_lesion(self, lesion_id: int) -> None:
        if lesion_id in self.ws.registry.lesions:
            self.strip.focus_lesion(int(lesion_id))
            self.lesions.select(int(lesion_id))

    def _visit_index(self, v):
        try:
            return None if v is None else self.ws.study.visit(v).index
        except (KeyError, ValueError, TypeError):
            return None

    def _lesion_of(self, args: dict):
        ls = args.get("lesions")
        ref = args.get("lesion", args.get("keep", ls[0] if isinstance(ls, list) and len(ls) == 1 else None))
        try:
            return None if ref is None else self.ws.registry.get(ref).id
        except KeyError:
            return None

    def _follow(self, tool: str, args: dict, force: bool = False) -> None:
        """Move the visit panels to where a tool call works."""
        if not force and (not self.strip.show["follow"].isChecked() or self.strip.user_active()):
            return
        args = args or {}
        vi = self._visit_index(args.get("visit", args.get("to_visit")))
        lid = self._lesion_of(args)
        try:
            if lid is not None and tool != "set_targets" and not args.get("delete") and self.strip.focus_lesion(lid):
                self.lesions.select(lid)
            elif args.get("candidate") is not None:
                v = vi or self.ws.study.baseline.index
                c = self.ws.cands.get(v, {}).get("items", {}).get(int(args["candidate"]))
                if c is not None:
                    self.strip.go_to(v, [round(x) for x in c["centroid"]])
            elif isinstance(args.get("center", args.get("point")), (list, tuple)):
                self.strip.go_to(vi or self.ws.study.baseline.index, [float(c) for c in args.get("center", args.get("point"))])
            if vi is not None:
                self.strip.ensure_visible(vi)
        except Exception:  # noqa: BLE001 - following is cosmetic
            pass

    def _later(self, fn, *args) -> None:
        """Update the visit panels at the next tick. Each update redraws the scans, and tool calls that run in parallel
        start and end in bursts: of several calls of the same function only the last one runs."""
        self._pending[fn] = args
        if not self._panel_timer.isActive():
            self._panel_timer.start()

    def _update_panels(self) -> None:
        pending, self._pending = self._pending, {}
        for fn, args in pending.items():
            if not self._closed:
                fn(*args)

    # ------------------------------------------------------------------ events (Qt thread)
    def _on_ws_event(self, name: str, p: dict) -> None:
        if self._closed:
            return
        if p.get("state") is not None:
            self.ws.apply_state(p["state"])
        tool, args = p.get("tool", ""), p.get("args") or {}
        if name == "worker":  # the tool process stopped: its open questions and running tools are gone
            for card in list(self._cards.values()):
                self._close_card(card)
            self._later(self.strip.set_working, None, False)
            self._later(self.strip.set_activity, None, None)
            self.lesions.set_working(None)
            self.agent.add_note(f"<b style='color:{WARN}'>The tools stopped</b> ({esc(p['text'])})<br>"
                                + ("Started again; the lesions are kept." if p["restarted"] else
                                   "Restart LesionAgent and open this read's folder."))  # fmt: skip
        elif name == "tool_start":
            manual = bool(self._manual.get(_key(tool, args)))
            self.agent.tool_started(tool, args, p.get("phase", ""), manual=manual)
            self.status.tool_start(tool, args, p.get("phase", ""))
            lid = self._lesion_of(args)
            if lid is not None:
                self._later(self.strip.set_working, lid, True)
                self.lesions.set_working(lid)
            if not manual:
                self._later(self._follow, tool, args)
        elif name == "tool_end":
            self.agent.tool_ended(tool, args, p.get("seconds"), p.get("error", False), p.get("text", ""),
                                  p.get("images") or [], p.get("phase", ""), bool(self._manual.get(_key(tool, args))))  # fmt: skip
            self.status.tool_end(tool, p.get("error", False))
            self._later(self.strip.set_working, None, False)
            self.lesions.set_working(None)
            self._later(self.strip.set_activity, None, None)
        elif name == "activity":
            self.status.on_activity(p)
            model, end = p.get("model"), activity_is_end(p.get("text", ""))
            if p.get("visit") is not None and not end:
                self._later(self.strip.set_activity, p["visit"], model_name(model) or model, model_color(model))
            elif end:
                self._later(self.strip.set_activity, None, None)
        elif name == "changed":
            self._dirty |= set(p.get("visits") or [])
            self._refresh_timer.start()
        elif name == "answer":
            ans = p.get("answer") or {}
            for card in [c for c in self._cards.values() if c.req == p.get("request")]:
                self._close_card(card)
            self.agent.add_note(f"<span style='color:{MUTED}'>{esc((p.get('request') or {}).get('question', ''))}</span>")
            if ans.get("answered"):  # the question, then the answer as a message of the user
                said = [str(ans[k]) for k in ("answer", "comment") if ans.get(k) is not None]
                self.agent.add_user("\n".join(x[:1].upper() + x[1:] for x in said))
            else:
                self.agent.add_line("No answer", "the agent decides")
            if self.runner.busy:
                self.agent.set_status("running")
        elif name == "report":
            self.status.has_report = True
            if self.report is not None:
                self.report.refresh(p.get("report") or None)

    def _on_agent_event(self, ev) -> None:
        if self._closed:
            return
        with open(self.ws.workdir / "transcript.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time() - self._t0, 1), "kind": ev.kind, "tool": ev.tool, "args": ev.args,
                                "text": ev.text, "images": len(ev.images), "error": ev.is_error, "cost": ev.cost_usd},
                               default=str) + "\n")  # fmt: skip
        if ev.kind == "text":
            self._last_text = ev.text.strip()
            self.agent.add_text(ev.text)
        elif ev.kind == "thinking":
            self.agent.add_thinking(ev.text)
        elif ev.kind == "error":
            self.agent.add_note(f"<b style='color:{BAD}'>Error</b><br>{esc(ev.text[:2000])}")
        elif ev.kind == "done":
            self.status.cost = max(self.status.cost, float(ev.cost_usd or 0))
            self.status.set_busy(False)
            cost = f"${ev.cost_usd:.2f}" if ev.cost_usd else ""
            how = {"success": "finished", "usage_limit": "usage limit reached"}.get(ev.text, ev.text or "ended")
            if self._stopped and ev.text != "success":  # Claude ends a stopped turn as "error_during_execution"
                how = "stopped"
            if ev.text != "error":  # the error itself is in the log
                self.agent.add_line(esc(how.capitalize()), GAP.join(x for x in (fmt_s(ev.duration_s), cost) if x),
                                    tip="cost at API prices" if cost else "")  # fmt: skip
            self.runner.busy = False
            self.agent.set_session(self.runner.session is not None)
            self.agent.set_busy(False)
            self._later(self.strip.set_working, None, False)
            self._later(self.strip.set_activity, None, None)
            self._on_clock()
            self._refresh_timer.start()
            if self.status.n_tools:  # something was read
                self.runner.background(lambda: self._save(ev.text == "success" and not ev.is_error))

    def _save(self, finished: bool) -> None:
        """Worker thread, after every turn: what `lesionagent run` writes at the end of a read."""
        session = self.runner.last  # also after a turn that failed has closed the session
        run = {"summary": self._last_text, "seconds": self.status.seconds, "cost": self.status.cost or None,
               "finished": finished, "session": None}  # fmt: skip
        if session is not None:
            run |= {"llm": {k: getattr(session.llm, k) for k in ("backend", "label", "model", "effort")},
                    "session": {"observed_model": session.observed_model, "limit_hit": session.limit_hit}}  # fmt: skip
        try:
            self.ws.save(**run)
        except Exception:  # noqa: BLE001 - the tool process is gone
            pass

    # ------------------------------------------------------------------ the agent's questions
    def _on_question(self, q) -> None:
        if self._closed:
            return
        card = QuestionCard(q, self.strip, self.clinician.timeout)
        card.answered.connect(lambda c, ans: (self.clinician.answer(c.q.id, ans), self._close_card(c)))
        self._cards[q.id] = card
        self.agent.questions.addWidget(card)
        self.agent.set_status("waiting for you")

    def _close_card(self, card: QuestionCard) -> None:
        if self._cards.pop(card.q.id, None) is not None:
            card.cleanup()
            card.setParent(None)
            card.deleteLater()

    def _do_refresh(self) -> None:
        if self._closed:
            return
        visits, self._dirty = sorted(self._dirty), set()
        try:
            self.lesions.refresh()
            if self.report is not None:
                self.report.refresh()
            self.strip.refresh(visits or None)
        except RuntimeError:  # a worker is writing the registry; try again shortly
            self._dirty |= set(visits)
            self._refresh_timer.start(200)

    # ------------------------------------------------------------------ registry
    def load_registry(self, path, refresh: bool = True) -> None:
        """Load the lesions of an earlier read: its output folder, or the `result` folder in it."""
        path = Path(path)
        path = path / "result" if (path / "result" / "registry.json").exists() else path
        self.ws.load(path)
        self.status.has_report = (path.parent / "report.json").exists()
        if refresh:
            self._do_refresh()

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._clock.stop()
        if self.gpu is not None:
            self.gpu.stop()
        self.clinician.cancel_all()
        self.runner.shutdown()
        try:
            self.strip.close_all()  # the layers show arrays of the workspace's shared memory
        except RuntimeError:  # the window is gone already
            pass
        self.ws.close()


def launch(images=None, days=None, out=None, resume=None, llm: dict | None = None, task: str | None = None,
           viewer=None, block: bool = True, **kw):  # fmt: skip
    """Open napari with LesionAgent on a study: CT files in chronological order, baseline first. `resume` loads the
    lesions of an earlier read (its output folder); without `images` it also takes the scans from that read.
    `llm`: client, model and effort as for `resolve_llm` (default: the settings file, else Claude)."""
    import napari

    if images is None and resume is not None:
        run = json.loads((Path(resume) / "run.json").read_text())
        images, days = run["images"], run["days"] if all(d is not None for d in run["days"]) else None
    study = Study.from_files(images, days)
    viewer = viewer or napari.Viewer(title="LesionAgent")
    viewer.window._qt_window.resize(1900, 1040)
    app = LesionAgentApp(study, out, viewer=viewer, llm=llm, task=task, resume=resume, **kw)
    if block:
        napari.run()
    return viewer, app
