"""FastAPI app: the page, and one WebSocket that carries each frame's JPEG with that frame's state.

Wire format
- text  {"type":"hello", ...}            on connect: model JSON, source, classes/labels/short/tones, config, crop, last 60 s, last events
- text  {"type":"status","status":...}   running | paused | ended | error
- binary  [4-byte big-endian n][n bytes UTF-8 JSON state][JPEG of that exact frame]

Only the page itself may connect: the Host header must be 127.0.0.1:<port> or localhost:<port> (DNS rebinding) and
a WebSocket's Origin must be http://127.0.0.1:<port> or http://localhost:<port> (cross-site WebSocket hijacking).
"""
import asyncio
import json
import struct
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from . import config
from .model import class_info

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


def make_hello(meta: dict, source: dict, smoothing: dict, crop: dict) -> dict:
    """The static part of hello. Built from the live objects, or from a session.json by the renderer."""
    return {"model": meta, "standin": bool(meta.get("standin", False)), **class_info(meta),   # classes, labels, short, tones
            "source": {k: source.get(k) for k in ("name", "kind", "fps", "width", "height")},
            "crop": crop,
            "config": {**smoothing, "timeline_seconds": config.TIMELINE_SECONDS, "log_events": config.LOG_EVENTS}}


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
        self._call(self._fanout, state, jpeg)

    def set_status(self, status: str):
        self._call(self._status, status)

    def _call(self, fn, *args):
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:   # the loop closed between the check and the call: the server is shutting down
            pass

    # on the event loop
    def _fanout(self, state, jpeg):
        logged = self.track(state)
        head = json.dumps(state, separators=(",", ":")).encode()
        packet = struct.pack(">I", len(head)) + head + jpeg
        for c in self.clients:
            c.put(packet, keep=logged)

    def track(self, state) -> bool:
        """Keep the last 60 s of shown-state segments and the last events for the next hello; True when the state logs an
        event. With a "fuse" block the shown state is FUSE's class (ddd.core.display_alert) and each change of it after the
        first frame is the event {t, class, source}, as the page logs it; the smoother's events, the app's alone, are not kept."""
        t, f = state["t"], state.get("fuse")
        shown = state["shown"] if f is None else f["name"]
        ev = state["event"] if f is None else \
            bool(self.segments) and self.segments[-1][1] != shown and {"t": t, "class": shown, "source": f["source"]}
        if not self.segments or self.segments[-1][1] != shown:
            self.segments.append([t, shown])
        while len(self.segments) > 1 and self.segments[1][0] < t - config.TIMELINE_SECONDS:
            self.segments.pop(0)
        if ev:
            self.events.append(ev)
        self.last_t = t
        return bool(ev)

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


class LocalOnly:
    """ASGI middleware: refuse any HTTP request or WebSocket whose Host is not 127.0.0.1:<port> / localhost:<port>,
    and any WebSocket whose Origin is not http://127.0.0.1:<port> / http://localhost:<port>.
    WebSockets are refused before accept (close 1008; the client sees HTTP 403)."""
    def __init__(self, app, port: int):
        self.app = app
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.origins = {f"http://{h}" for h in self.hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        ok = headers.get("host") in self.hosts
        if scope["type"] == "websocket":
            ok = ok and headers.get("origin") in self.origins
            if not ok:
                await receive()   # websocket.connect
                return await send({"type": "websocket.close", "code": 1008, "reason": "origin or host not allowed"})
        elif not ok:
            await send({"type": "http.response.start", "status": 400,
                        "headers": [(b"content-type", b"text/plain; charset=utf-8")]})
            return await send({"type": "http.response.body", "body": b"Invalid host header"})
        return await self.app(scope, receive, send)


def make_app(hub: Hub, pipeline, port: int, on_ready=None) -> FastAPI:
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
    app.add_middleware(LocalOnly, port=port)
    return app
