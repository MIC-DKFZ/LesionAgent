"""Where the read is and what runs right now: the steps of the read (from `ws.progress()` and the phase of each tool
call), the model or tool that is running, and the time, cost and GPU memory for the window's status bar.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

from qtpy.QtCore import QObject, Signal

from .style import GAP, SPINNER, STEPS, activity_is_end, fmt_s, model_color, model_name


class GpuPoller(QObject):
    """GPU memory every `interval` seconds from nvidia-smi, in a daemon thread."""

    sample = Signal(str)

    def __init__(self, interval: float = 3.0):
        super().__init__()
        self._stop = threading.Event()
        smi = shutil.which("nvidia-smi")
        if smi:
            threading.Thread(target=self._loop, args=(smi, interval), daemon=True, name="gpu-poll").start()

    def _loop(self, smi, interval):
        while not self._stop.wait(interval):
            try:
                out = subprocess.run([smi, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.splitlines()[0]  # fmt: skip
                used, total = (float(x) / 1024 for x in out.split(","))
                self.sample.emit(f"{used:.1f} / {total:.0f} GB")
            except Exception:  # noqa: BLE001
                pass

    def stop(self):
        self._stop.set()


class ReadStatus:
    def __init__(self, ws):
        self.ws = ws
        self.steps = STEPS if len(ws.study.visits) > 1 else STEPS[:2]
        self.phase = ""                 # the step of the latest tool call
        self.seen: set = set()
        self.busy = False
        self.t0: float | None = None    # start of the running turn
        self.seconds = 0.0              # finished turns
        self.cost = 0.0
        self.n_tools = self.n_errors = 0
        self.tools: list = []           # running (tool, start)
        self.activity: tuple | None = None  # (model, text, start) of the model that runs
        self.has_report = False

    # ------------------------------------------------------------------ events
    def tool_start(self, tool: str, args: dict, phase: str) -> None:
        if tool == "totalsegmentator" and args.get("task", "organs") == "organs":  # not one of its lesion models
            phase = "organs" if self.phase in ("", "baseline", "organs") else self.phase
        if phase in dict(STEPS):
            self.phase = phase
            self.seen.add(phase)
        self.tools.append((tool, time.time()))

    def tool_end(self, tool: str, error: bool) -> None:
        self.n_tools += 1
        self.n_errors += int(bool(error))
        for i, (t, _) in enumerate(self.tools):
            if t == tool:
                del self.tools[i]
                break
        if not self.tools:
            self.activity = None

    def on_activity(self, payload: dict) -> None:
        text = payload.get("text", "")
        self.activity = None if activity_is_end(text) else (payload.get("model") or "", text, time.time())

    def set_busy(self, busy: bool) -> None:
        if busy and not self.busy:
            self.t0 = time.time()
        elif not busy and self.t0 is not None:
            self.seconds += time.time() - self.t0
            self.t0 = None
            self.tools, self.activity = [], None
        self.busy = busy

    # ------------------------------------------------------------------ texts
    def step_states(self, tick: int = 0) -> tuple[list[tuple], str]:
        """(the steps of the read as (text, "done" | "now" | "todo"); tooltip with the numbers behind them)."""
        try:
            p = self.ws.progress()
        except RuntimeError:  # the registry is being changed in a worker thread
            return [], ""
        n, k = p["baseline_lesions"], p["baseline_candidates_open"]
        fu = p["follow_up"]
        done_fu = [f["of"] > 0 and f["tracked"] == f["of"] and f["judged"] for f in fu.values()]
        order = [s for s, _ in STEPS]
        later = lambda s: any(order.index(x) > order.index(s) for x in self.seen)  # noqa: E731
        done = {"baseline": n > 0 and k == 0 and (later("baseline") or not self.busy),
                "organs": n > 0 and p["organs_assigned"] == n, "followup": bool(done_fu) and all(done_fu),
                "selection": p["targets"] > 0, "report": self.has_report}  # fmt: skip
        detail = {"baseline": f"{n} lesions" + (f", {k} open candidates" if k else ""),
                  "organs": f"{p['organs_assigned']} of {n} lesions have an organ",
                  "followup": "; ".join(f"{name}: {f['tracked']} of {f['of']} tracked, {f['new_lesions']} new"
                                        for name, f in fu.items()),
                  "selection": f"{p['targets']} targets", "report": "done" if self.has_report else ""}  # fmt: skip
        parts, tips = [], []
        for key, title in self.steps:
            if self.busy and self.phase == key:
                parts.append((f"{SPINNER[tick % len(SPINNER)]} {title}", "now"))
            else:
                parts.append((title, "done" if done[key] else "todo"))
            tips.append(f"{title}: {detail[key] or '–'}")
        return parts, "\n".join(tips)

    def now(self, tick: int = 0) -> tuple | None:
        """What runs at this moment: (model, its colour, text, clock); None when idle."""
        clock = lambda t: f"{SPINNER[tick % len(SPINNER)]} {fmt_s(time.time() - t)}"  # noqa: E731
        if self.activity:
            model, text, t = self.activity
            name = model_name(model)
            return name, model_color(model), text.removeprefix(name).strip(), clock(t)
        if self.tools:
            return "", "", self.tools[-1][0], clock(self.tools[-1][1])
        return ("", "", "Thinking", SPINNER[tick % len(SPINNER)]) if self.busy else None

    def counters(self) -> tuple[str, str]:
        """(time and cost of the read so far as HTML, tooltip with the numbers of calls); empty before a read."""
        secs = self.seconds + (time.time() - self.t0 if self.t0 else 0)
        if not secs:
            return "", ""
        calls = f"{self.n_tools} tool calls" + (f" ({self.n_errors} failed)" if self.n_errors else "")
        tip = f"{calls}\n{getattr(self.ws, 'n_model_calls', 0)} model calls" + ("\ncost at API prices" if self.cost else "")
        return fmt_s(secs) + (f"{GAP}${self.cost:.2f}" if self.cost else ""), tip
