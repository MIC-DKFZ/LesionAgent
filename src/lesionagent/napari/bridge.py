"""Threads: the agent conversation runs on its own asyncio loop (a background thread), tools run in worker threads,
and only the Qt thread touches napari layers.

Everything that crosses from a worker to the GUI goes through `Bridge` signals (queued connections):
  ws_event(name, payload)              workspace events ("changed", "activity", "tool_start", "tool_end", ...)
  agent_event(AgentEvent)              the LLM session's stream (text, thinking, done, error, ...)
  question(PendingQuestion)            an `ask_clinician` request that waits for an answer
  manual_done(name, args, ToolOutput)  a tool the user ran from the window has finished
"""

from __future__ import annotations

import asyncio
import threading

from qtpy.QtCore import QObject, Signal

from ..runtime import AgentEvent, make_session


class Bridge(QObject):
    ws_event = Signal(str, object)
    agent_event = Signal(object)
    question = Signal(object)
    manual_done = Signal(str, object, object)

    def ws_listener(self, event: str, payload: dict) -> None:
        """Registered on `ws.listeners`; called from any thread."""
        self.ws_event.emit(event, payload)


class AgentRunner:
    """An asyncio loop on a background thread that owns the agent session (one conversation at a time)."""

    def __init__(self, bridge: Bridge, session_factory=None):
        self.bridge = bridge
        # (ws, on_event, get_llm) -> session, called in a worker thread: choosing the LLM may ask a server
        self.session_factory = session_factory or self.default_factory
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name="lesionagent")
        self.thread.start()
        self.session = None
        self.last = None  # the session of the read, also after a turn that failed has closed it
        self.busy = False
        self._errors: list[str] = []

    @staticmethod
    def default_factory(ws, emit, get_llm):
        return make_session(ws, emit, get_llm())

    def emit(self, ev: AgentEvent) -> None:
        if ev.kind == "error":
            self._errors.append(ev.text)
        self.bridge.agent_event.emit(ev)

    def send(self, ws, text: str, get_llm):
        """Send `text`; the first message of a conversation opens the session for the LLM of `get_llm()`."""
        async def go():
            self.busy = True
            self._errors.clear()
            try:
                if self.session is None:
                    self.session = await asyncio.to_thread(self.session_factory, ws, self.emit, get_llm)
                    self.last = self.session
                await self.session.send(text)
            except Exception as e:  # noqa: BLE001 - everything goes to the log
                msg = str(e) or type(e).__name__
                if msg not in self._errors:  # the session has not reported it itself
                    self.emit(AgentEvent("error", msg, is_error=True))
                self.emit(AgentEvent("done", "error", is_error=True))
                await self._close()
            finally:
                self.busy = False

        return asyncio.run_coroutine_threadsafe(go(), self.loop)

    def call_tool(self, ws, name: str, args: dict):
        """Run one workspace tool off the GUI thread; the result arrives via `bridge.manual_done`."""
        from ..tools import call_tool

        async def go():
            self.bridge.manual_done.emit(name, args, await asyncio.to_thread(call_tool, ws, name, args))

        return asyncio.run_coroutine_threadsafe(go(), self.loop)

    def background(self, fn):
        """Run `fn` in a worker thread."""
        return asyncio.run_coroutine_threadsafe(asyncio.to_thread(fn), self.loop)

    async def _close(self):
        session, self.session = self.session, None
        if session is not None:
            try:
                await session.close()
            except Exception:  # noqa: BLE001
                pass

    def stop(self) -> None:
        if self.session is not None:
            asyncio.run_coroutine_threadsafe(self.session.interrupt(), self.loop)

    def reset(self):
        """End the conversation; the next message starts a new one."""
        return asyncio.run_coroutine_threadsafe(self._close(), self.loop)

    def shutdown(self) -> None:
        try:
            self.reset().result(timeout=10)
        except Exception:  # noqa: BLE001
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
