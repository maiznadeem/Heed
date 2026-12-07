"""FastAPI app: the page, and one WebSocket that carries each frame's JPEG with that frame's state.

Wire format
- text  {"type":"hello", ...}            on connect: model JSON, source, labels, config, last 60 s, last events
- text  {"type":"status","status":...}   running | paused | ended | error
- binary  [4-byte big-endian n][n bytes UTF-8 JSON state][JPEG of that exact frame]
"""
import asyncio
import json
import struct
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from . import config

QUEUE_SOFT_MAX = 4


class Client:
    """Outgoing queue for one page. When it falls behind, plain frames are dropped (oldest first);
    frames that carry a log event and text messages are always delivered."""
    def __init__(self):
        self.items: deque = deque()
        self.ready = asyncio.Event()

    def put(self, item, keep=False):
        if len(self.items) >= QUEUE_SOFT_MAX:
            for k, (_, kp) in enumerate(self.items):
                if not kp:
                    del self.items[k]
                    break
        self.items.append((item, keep))
        self.ready.set()

    async def get(self):
        while not self.items:
            self.ready.clear()
            await self.ready.wait()
        return self.items.popleft()[0]


class Hub:
    def __init__(self, hello: dict):
        self.base_hello = hello
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[Client] = set()
        self.segments: list[list] = []          # [t, shown] at every change of the shown state
        self.events = deque(maxlen=config.LOG_EVENTS)
        self.last_t = None
        self.status = "running"

    # called from the pipeline thread
    def publish(self, state: dict, jpeg: bytes):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._fanout, state, jpeg)

    def set_status(self, status: str):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._status, status)

    # on the event loop
    def _fanout(self, state, jpeg):
        t = state["t"]
        if not self.segments or self.segments[-1][1] != state["shown"]:
            self.segments.append([t, state["shown"]])
        while len(self.segments) > 1 and self.segments[1][0] < t - config.TIMELINE_SECONDS:
            self.segments.pop(0)
        if state["event"]:
            self.events.append(state["event"])
        self.last_t = t
        head = json.dumps(state, separators=(",", ":")).encode()
        packet = struct.pack(">I", len(head)) + head + jpeg
        for c in self.clients:
            c.put(packet, keep=bool(state["event"]))

    def _status(self, status):
        self.status = status
        msg = json.dumps({"type": "status", "status": status})
        for c in self.clients:
            c.put(msg, keep=True)

    def hello(self) -> str:
        return json.dumps({**self.base_hello, "type": "hello", "status": self.status, "timeline": self.segments,
                           "events": list(self.events), "last_t": self.last_t})

    def close(self):
        for c in self.clients:
            c.put(None, keep=True)


def make_app(hub: Hub, pipeline, on_ready=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        hub.loop = asyncio.get_running_loop()
        pipeline.start()
        if on_ready:
            on_ready()
        yield
        hub.close()
        pipeline.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        client = Client()
        hub.clients.add(client)

        async def receive():
            while True:
                msg = json.loads(await websocket.receive_text())
                if msg.get("cmd") == "pause":
                    pipeline.toggle_pause()

        async def send():
            await websocket.send_text(hub.hello())
            while (item := await client.get()) is not None:
                if isinstance(item, str):
                    await websocket.send_text(item)
                else:
                    await websocket.send_bytes(item)

        tasks = [asyncio.create_task(receive()), asyncio.create_task(send())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            hub.clients.discard(client)
            for t in tasks:
                t.cancel()
            for t in tasks:
                try:
                    await t
                except (asyncio.CancelledError, Exception):   # the page went away; nothing to report
                    pass
            try:
                await websocket.close()
            except Exception:
                pass

    app.mount("/", StaticFiles(directory=config.WEB, html=True), name="web")
    return app
