"""The workspace of a read in a process of its own.

A front end (the napari app) shows the study and holds the conversation with the LLM; the models and every tool call
run in a worker process (`python -m lesionagent.napari.remote`). The window therefore stays responsive while a model
computes, and a tool that crashes or runs out of memory takes down the worker only: it is started again with the
lesions as they were, and the agent gets an error for that one call.

    ws = RemoteWorkspace(study, "runs/patient1")      # starts the worker
    out = call_tool(ws, "study_info", {})             # runs there (tools.call_tool)

What both sides need at full size lies in shared memory, created by the front end so that it outlives a worker: per
visit the CT (float32), the lesion label map and the candidate map (uint16). The rest of the workspace (lesions,
candidates, scores, questions) reaches the front end as a `state` with the workspace events; `apply_state` puts it
into `registry`, `cands`, ... of the RemoteWorkspace, which a viewer reads like those of a RecistWorkspace.

The two processes talk over the worker's stdin and stdout (pickled tuples); what the worker prints goes to stderr.
"""

from __future__ import annotations

import itertools
import json
import os
import pickle
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk

from .. import config
from ..core.registry import LesionRegistry
from ..core.study import Study, Volume, _header
from ..tools import ToolOutput, call_tool
from ..workspace import RecistWorkspace

DTYPES = {"ct": np.float32, "labels": np.uint16, "cands": np.uint16}
STATE_EVENTS = ("changed", "tool_end", "report", "answer")  # the events that carry the workspace state (if it changed)
MAX_RESTARTS = 3  # worker deaths in a row, without a finished tool call in between


class WorkerDied(RuntimeError):
    """The worker process ended while a call was running, or cannot be started."""


class _Block(shared_memory.SharedMemory):
    def __del__(self):  # an array on the block may outlive it (a viewer's layer): the memory then goes with the array
        try:
            self.close()
        except (OSError, BufferError):
            pass


def _attach(name: str) -> _Block:
    try:
        return _Block(name=name, track=False)  # Python >= 3.13
    except TypeError:
        block = _Block(name=name)
        if os.name == "posix":  # else this process would remove the block when it ends
            resource_tracker.unregister(block._name, "shared_memory")
        return block


class SharedStudy(Study):
    """A study whose CT arrays lie in shared memory. `images`: also read each file (the worker: geometry and pixels
    for the models); without them a volume has no `image`."""

    def __init__(self, study: Study, arrays: dict, images: bool):
        super().__init__(study.patient_id, study.visits, study.source)
        self._arrays, self._images, self._vols, self._lock = arrays, images, {}, threading.Lock()

    def volume(self, v) -> Volume:
        vis = self.visit(v)
        with self._lock:
            if vis.index not in self._vols:
                img = sitk.ReadImage(str(vis.path)) if self._images else None
                h = img if img is not None else _header(vis.path)
                self._vols[vis.index] = Volume(self._arrays[vis.index], tuple(h.GetSpacing()[::-1]),
                                               tuple(h.GetDirection()), tuple(h.GetOrigin()), img)  # fmt: skip
            return self._vols[vis.index]


# ====================================================================================== the front end's side
class RemoteWorkspace:
    """What a front end needs of a RecistWorkspace, with the workspace itself in a worker process."""

    progress = RecistWorkspace.progress  # reads study, registry and cands only

    def __init__(self, study: Study, workdir, timeout: float = 600.0):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.listeners: list = []
        self.on_question = None  # called with an object (id, request) for each question to the clinician
        self.clinician = SimpleNamespace(name="interactive", timeout=timeout,
                                         answer=lambda qid, answer: self._tell("answer", qid, answer),
                                         cancel_all=lambda: self._tell("cancel"))  # fmt: skip
        self._blocks, self._arr = [], {k: {} for k in DTYPES}
        need = sum(int(np.prod(_header(v.path).GetSize())) for v in study.visits) * sum(np.dtype(d).itemsize for d in DTYPES.values())
        try:
            st = os.statvfs("/dev/shm")
            if st.f_bavail * st.f_frsize < need:
                raise MemoryError(f"this study needs {need / 2**30:.1f} GB of shared memory, but /dev/shm has only "
                                  f"{st.f_bavail * st.f_frsize / 2**30:.1f} GB free (in a container: a larger --shm-size)")
        except (OSError, AttributeError):  # no /dev/shm (macOS, Windows): shared memory has no limit of its own there
            pass
        for v in study.visits:
            vol = study.volume(v)
            for kind, dtype in DTYPES.items():
                block = _Block(create=True, size=int(np.prod(vol.shape)) * np.dtype(dtype).itemsize)
                self._blocks.append((kind, v.index, vol.shape, block))
                self._arr[kind][v.index] = np.ndarray(vol.shape, dtype, buffer=block.buf)
            np.copyto(self._arr["ct"][v.index], vol.data)
            study._cache.clear()  # the copy outside the shared memory is not needed any more
        self.study = SharedStudy(study, self._arr["ct"], images=False)
        self.registry = LesionRegistry(self.study)
        self.registry._maps = dict(self._arr["labels"])
        self.cands: dict = {}
        self.scores, self.target_justification, self.non_target_groups = {}, "", []
        self.questions, self.n_model_calls = [], 0
        self._state = None  # the last state the worker sent: what a new worker starts from
        self._pending, self._ids, self._lock = {}, itertools.count(1), threading.RLock()
        self._ready, self._closed, self._deaths, self._restored = threading.Event(), False, 0, []
        self._proc, self._saves = None, 0
        self._start()

    # ------------------------------------------------------------------ the worker process
    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _start(self) -> None:
        spec = {"patient_id": self.study.patient_id, "visits": self.study.visits, "source": self.study.source,
                "workdir": str(self.workdir), "timeout": self.clinician.timeout, "state": self._state,
                "restart": self._proc is not None, "config": config.get().path,
                "blocks": [(kind, vi, shape, block.name) for kind, vi, shape, block in self._blocks]}  # fmt: skip
        with self._lock:
            self._ready.clear()
            self._proc = proc = subprocess.Popen([sys.executable, "-m", "lesionagent.napari.remote"], stdin=subprocess.PIPE,
                                                 stdout=subprocess.PIPE)  # fmt: skip
            pickle.dump(("spec", spec), proc.stdin)
            proc.stdin.flush()
        threading.Thread(target=self._read, args=(proc,), daemon=True, name="lesionagent-worker").start()

    def _send(self, *msg) -> None:
        with self._lock:
            try:
                pickle.dump(msg, self._proc.stdin)
                self._proc.stdin.flush()
            except (OSError, ValueError) as e:
                raise WorkerDied("the tool process is not running") from e

    def _read(self, proc) -> None:
        try:
            while True:
                kind, *rest = pickle.load(proc.stdout)
                if kind == "result":
                    rid, ok, value = rest
                    fut = self._pending.pop(rid, None)
                    if fut is not None:
                        fut.set_result(value) if ok else fut.set_exception(value)
                elif kind == "event":
                    name, payload, blob = rest
                    if blob is not None:
                        self._state = pickle.loads(blob)
                        payload = {**payload, "state": self._state}
                    self.emit(name, **payload)
                elif kind == "question" and self.on_question is not None:
                    self.on_question(SimpleNamespace(id=rest[0], request=rest[1]))
                elif kind == "ready":
                    self._restored = rest[0]
                    self._ready.set()
        except Exception:  # noqa: BLE001 - the end of the stream, or a message that cannot be read: both end this worker
            pass
        self._died(proc)

    def _died(self, proc) -> None:
        if self._closed or proc is not self._proc:
            return
        proc.kill()  # in case only its messages ended
        code = proc.wait()
        why = (f"killed by signal {-code}" + (": the system has probably run out of memory" if code == -9 else "")
               if code < 0 else f"exit code {code}")  # fmt: skip
        self._deaths += 1
        with self._lock:
            self._ready.clear()
            pending, self._pending = self._pending, {}
        for fut in pending.values():  # their callers wait for `_ready`
            fut.set_exception(WorkerDied(why))
        again = self._deaths <= MAX_RESTARTS
        if again:
            try:
                self._start()
            except Exception:  # noqa: BLE001 - no process could be started
                again = False
        if not again:
            self._deaths = MAX_RESTARTS + 1
            self._ready.set()  # nothing to wait for
        self.emit("worker", text=why, restarted=again)

    def _call(self, op: str, *args):
        if self._closed:
            raise WorkerDied("the read was closed")
        if self._deaths > MAX_RESTARTS:
            raise WorkerDied("it stopped several times in a row and was not started again")
        fut, rid = Future(), next(self._ids)
        with self._lock:  # registered and sent in one step: `_died` fails the call, or it goes to the next worker
            self._pending[rid] = fut
            try:
                self._send("call", rid, op, args)
            except WorkerDied:
                self._pending.pop(rid, None)
                raise
        return fut.result()

    # ------------------------------------------------------------------ the workspace
    def emit(self, _event: str, **payload) -> None:
        for fn in list(self.listeners):
            try:
                fn(_event, payload)
            except Exception:  # noqa: BLE001 - e.g. a listener of a window that is closed
                pass

    def call_tool(self, name: str, args: dict | None) -> ToolOutput:
        """Run a tool in the worker. If the worker dies, the agent gets an error for this call, not an exception."""
        args, t0 = args or {}, time.time()
        try:
            out = self._call("tool", name, args)
            self._deaths = 0
            return out
        except WorkerDied as e:
            if self._closed:
                return ToolOutput(f"`{name}` did not run: the read was closed.", is_error=True)
            text = f"The tool process stopped while `{name}` was running ({e}). "
            if self._ready.wait(180) and self._deaths <= MAX_RESTARTS and not self._closed:
                odd = self._restored
                text += ("It was started again. Lesions, masks and candidates are kept as they were after the last "
                         "finished step (no `undo` beyond that); the models load again on their next use."
                         + (f" Unfinished when it stopped: {'; '.join(odd)}. Check these." if odd else "")
                         + f" Run `{name}` again; if it stops again, tell the user.")  # fmt: skip
            else:
                text += "It could not be started again: stop here and tell the user."
            self.emit("tool_end", tool=name, args=args, seconds=round(time.time() - t0, 2), error=True, text=text,
                      images=[], phase="")  # fmt: skip
            try:
                with open(self.workdir / "log.jsonl", "a") as f:
                    f.write(json.dumps({"time": time.strftime("%H:%M:%S"), "tool": name, "args": args, "error": True,
                                        "seconds": round(time.time() - t0, 2), "text": text, "images": 0},
                                       default=str) + "\n")  # fmt: skip
            except OSError:
                pass
            return ToolOutput(text, is_error=True)

    def apply_state(self, state: dict) -> None:
        """Take over a state of the worker's workspace (call it from the thread that reads the workspace)."""
        reg = LesionRegistry.from_dict(self.study, state["registry"])
        self.registry.lesions, self.registry.judgements, self.registry.next_id = reg.lesions, reg.judgements, reg.next_id
        self.cands = {vi: {**c, "map": self._arr["cands"][vi]} for vi, c in state["cands"].items()}
        self.scores, self.target_justification = state["scores"], state["justification"]
        self.non_target_groups, self.questions = state["groups"], state["questions"]
        self.n_model_calls = state["n_model_calls"]

    def load(self, path) -> None:
        """Load the lesions of an earlier read (its `result` folder)."""
        self._state = self._call("load", str(path))
        self.apply_state(self._state)

    def save(self, **run) -> None:
        """Write the result folder and, with the read's `run` details, run.json and summary.md (see `_save`)."""
        self._saves += 1
        try:
            self._call("save", run)
        finally:
            self._saves -= 1

    def check_gpu(self) -> None:
        self._call("check_gpu")

    def _tell(self, *msg) -> None:
        try:
            self._send(*msg)
        except WorkerDied:
            pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._send("quit")
            self._proc.wait(120 if self._saves else 5)  # the worker finishes a save that is running
        except (WorkerDied, subprocess.TimeoutExpired):
            self._proc.kill()
        with self._lock:
            pending, self._pending = self._pending, {}
        for fut in pending.values():  # calls that were running: their threads must not wait for ever
            fut.set_exception(WorkerDied("the read was closed"))
        self._ready.set()
        self.study._vols.clear()
        self.registry._maps.clear()
        self.cands.clear()
        self._arr.clear()
        for *_, block in self._blocks:
            try:
                block.unlink()
            except OSError:
                pass
            try:
                block.close()
            except BufferError:  # an array is still in use (a layer of an open viewer)
                pass


# ====================================================================================== the worker's side
class _SharedCands(dict):
    """`ws.cands` whose candidate maps are created in shared memory."""

    def __init__(self, maps: dict):
        super().__init__()
        self.maps = maps

    def setdefault(self, vi, default=None):
        if vi not in self and isinstance(default, dict) and "map" in default:
            self.maps[vi][...] = 0
            default = {**default, "map": self.maps[vi]}
        return super().setdefault(vi, default)


def _state(ws: RecistWorkspace) -> dict:
    from ..backends import models

    return {"registry": ws.registry.to_dict(),
            "cands": {vi: {k: v for k, v in c.items() if k != "map"} for vi, c in ws.cands.items()},
            "scores": ws.scores, "justification": ws.target_justification, "groups": ws.non_target_groups,
            "questions": ws.questions, "n_model_calls": ws.n_model_calls, "models": dict(models.VERSIONS),
            "organs": sorted(ws.organ_maps)}  # fmt: skip


def _counts(a: np.ndarray) -> np.ndarray:
    """Voxels per label of a uint16 map, slab by slab (bincount works on a 64-bit copy)."""
    n = np.zeros(65536, np.int64)
    for z in range(0, a.shape[0], 16):
        n += np.bincount(a[z : z + 16].ravel(), minlength=65536)
    return n


def _restore(ws: RecistWorkspace, state: dict | None, arr: dict) -> list:
    """Continue where the last worker stopped: from the last state it sent and the maps in shared memory. What that
    worker wrote after its last state is undone or measured again, and named in the returned list."""
    from ..backends import models, organs

    state = state or {"registry": ws.registry.to_dict(), "cands": {}, "organs": []}
    reg = LesionRegistry.from_dict(ws.study, state["registry"])
    reg._maps = dict(arr["labels"])
    ws.registry = reg
    for vi, c in state["cands"].items():
        dict.__setitem__(ws.cands, vi, {**c, "map": arr["cands"][vi]})
    if "scores" in state:
        ws.scores, ws.target_justification, ws.non_target_groups = state["scores"], state["justification"], state["groups"]
        ws.questions, ws.n_model_calls = state["questions"], state["n_model_calls"]
        models.VERSIONS.update(state["models"])
    odd = []
    for vi, lm in arr["labels"].items():
        n, here = _counts(lm), {l.id: l.findings[vi] for l in reg.lesions.values() if vi in l.findings}
        for lid in map(int, np.flatnonzero(n[1:]) + 1):
            if lid not in here:  # a mask whose lesion never reached the registry
                lm[lm == lid] = 0
                odd.append(f"a new mask at v{vi} (removed: segment that lesion again)")
        for lid, f in here.items():
            if f.status == "present" and int((f.measurement or {}).get("n_voxels") or 0) != n[lid]:
                reg.remeasure(lid, vi)
                odd.append(f"the mask of #{lid} at v{vi} (measured again)")
    for vi, cm in arr["cands"].items():
        items = state["cands"].get(vi, {}).get("items", {})
        lost = [c for c in map(int, np.flatnonzero(_counts(cm)[1:]) + 1) if c not in items]
        if lost:
            cm[np.isin(cm, lost)] = 0
            odd.append(f"new candidates at v{vi} (removed: run that detection again)")

    def organ_maps():  # from TotalSegmentator's files in the cache folder
        for vi in state["organs"]:
            vis = ws.study.visit(vi)
            try:
                ws.organ_maps.setdefault(vi, organs.OrganMaps(vis.path, ws.cache_dir / "totalseg", key=vis.case_id))
            except Exception:  # noqa: BLE001 - the organs tool builds them again
                pass

    threading.Thread(target=organ_maps, daemon=True).start()
    return odd


def _load(ws: RecistWorkspace, path: str, arr: dict) -> dict:
    reg = LesionRegistry.load(ws.study, path)
    for vi, a in arr["labels"].items():
        a[...] = reg._maps.get(vi, 0)
        reg._maps[vi] = a
    ws.registry = reg
    try:
        e = json.loads((Path(path) / "extras.json").read_text())
        ws.scores = {int(k): v for k, v in (e.get("scores") or {}).items()}
        ws.target_justification, ws.non_target_groups = e.get("justification", ""), e.get("non_target_groups", [])
    except (ValueError, OSError):
        pass
    return _state(ws)


def _save(ws: RecistWorkspace, run: dict) -> None:
    """What `lesionagent run` writes at the end of a read. `run`: llm and session (their fields that run.json
    names), seconds, cost, finished, summary."""
    from ..reader import run_info

    try:
        ws.save()
    except Exception:  # noqa: BLE001 - e.g. nothing to save yet
        pass
    if run.get("session") is not None:
        info = run_info(ws, SimpleNamespace(**run["llm"]), SimpleNamespace(**run["session"]), run["seconds"],
                        run["cost"], run["finished"])  # fmt: skip
        (ws.workdir / "run.json").write_text(json.dumps(info, indent=2))
    if "summary" in run:
        (ws.workdir / "summary.md").write_text(run["summary"] + "\n")


def _check_gpu() -> None:
    from ..reader import _require_gpu

    _require_gpu()


def main() -> None:
    from ..clinician import InteractiveClinician

    inp, out = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")  # the messages: not inherited by child processes
    try:
        os.dup2(2, 1)  # whatever this process and its children print goes to stderr
    except OSError:  # a process without one
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    sys.stdout = sys.stderr or open(os.devnull, "w")
    try:  # if the machine runs out of memory, the system should end this process rather than the window
        with open("/proc/self/oom_score_adj", "r+") as f:
            f.write(str(min(1000, int(f.read()) + 500)))
    except (OSError, ValueError):
        pass
    send_lock, state_lock, saving, last = threading.Lock(), threading.Lock(), threading.Lock(), [None]

    def send(*msg) -> None:
        with send_lock:
            pickle.dump(msg, out)
            out.flush()

    _, spec = pickle.load(inp)
    if spec["config"]:
        config.load(spec["config"])  # the settings file of the front end (model versions)
    blocks, arr = [], {k: {} for k in DTYPES}
    for kind, vi, shape, name in spec["blocks"]:
        blocks.append(_attach(name))
        arr[kind][vi] = np.ndarray(shape, DTYPES[kind], buffer=blocks[-1].buf)
    study = SharedStudy(Study(spec["patient_id"], spec["visits"], spec["source"]), arr["ct"], images=True)
    clinician = InteractiveClinician(lambda q: send("question", q.id, q.request), spec["timeout"])
    ws = RecistWorkspace(study, spec["workdir"], clinician=clinician)
    ws.registry._maps = dict(arr["labels"])
    ws.cands = _SharedCands(arr["cands"])
    odd = _restore(ws, spec["state"], arr) if spec["restart"] else []

    def on_event(name: str, payload: dict) -> None:
        if name not in STATE_EVENTS:
            return send("event", name, payload, None)
        with state_lock:  # states leave in the order they were taken
            blob = None
            for _ in range(5):
                try:
                    blob = pickle.dumps(_state(ws))
                    break
                except RuntimeError:  # another tool call is changing the registry
                    time.sleep(0.01)
            if blob == last[0]:
                blob = None
            else:
                last[0] = blob
            send("event", name, payload, blob)

    ws.listeners.append(on_event)

    def handle(rid: int, op: str, args: tuple) -> None:
        try:
            if op == "tool":
                value = call_tool(ws, *args)
                value.data = {}  # for the caller in this process only
            elif op == "load":
                value = _load(ws, args[0], arr)
            elif op == "save":
                with saving:
                    value = _save(ws, args[0])
            else:
                value = {"check_gpu": _check_gpu}[op](*args)
            send("result", rid, True, value)
        except Exception as e:  # noqa: BLE001 - raised again at the caller
            try:
                pickle.loads(pickle.dumps(e))
            except Exception:  # noqa: BLE001
                e = RuntimeError(f"{type(e).__name__}: {e}")
            send("result", rid, False, e)

    pool = ThreadPoolExecutor(16)
    send("ready", odd)
    while True:
        try:
            kind, *rest = pickle.load(inp)
        except Exception:  # noqa: BLE001 - the front end is gone
            kind = "quit"
        if kind == "call":
            pool.submit(handle, *rest)
        elif kind == "answer":
            clinician.answer(*rest)
        elif kind == "cancel":
            clinician.cancel_all()
        elif kind == "quit":
            with saving:  # a save that is running is finished first
                os._exit(0)


if __name__ == "__main__":
    main()
