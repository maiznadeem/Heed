"""python -m ddd --source <camera index | video path> --model models/<name> [--port 4873] [--out DIR] [--loop] [--no-browser]"""
import argparse
import logging
import signal
import socket
import threading
import webbrowser
from pathlib import Path

import cv2
import uvicorn

from . import config
from .model import Model
from .pipeline import Pipeline
from .record import Recorder
from .server import Hub, make_app
from .source import open_source


def free_port(preferred: int) -> int:
    for port in [preferred, *range(max(4801, preferred + 1), 5000)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("no free port above 4800")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ddd", description="Distracted driver detector, live.")
    ap.add_argument("--source", required=True, help="camera index (0, 1, ...) or a video file")
    ap.add_argument("--model", required=True, help="models/<name> (pair of .onnx + .json)")
    ap.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    ap.add_argument("--out", type=Path, default=config.DEFAULT_OUT)
    ap.add_argument("--loop", action="store_true", help="loop a video file")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(config.OPENCV_THREADS)

    smoothing = config.SmoothingConfig()
    src = open_source(a.source)
    model = Model(a.model)
    rec = Recorder(a.out, src, model, smoothing, mode="live")
    hub = Hub({"model": model.meta, "standin": model.standin, "labels": model.labels,
               "source": {"name": src.name, "kind": src.kind, "fps": src.fps, "width": src.width, "height": src.height},
               "config": {**smoothing.to_dict(), "timeline_seconds": config.TIMELINE_SECONDS, "log_events": config.LOG_EVENTS}})
    pipe = Pipeline(src, model, smoothing, rec, hub.publish, hub.set_status, loop_file=a.loop)

    port = free_port(a.port)
    url = f"http://127.0.0.1:{port}/"

    def ready():
        print(f"Distracted driver detector: {url}  (session: {rec.dir})", flush=True)
        if not a.no_browser:
            threading.Timer(0.3, webbrowser.open, (url,)).start()

    server = uvicorn.Server(uvicorn.Config(make_app(hub, pipe, ready), host="127.0.0.1", port=port,
                                           log_level="warning", timeout_graceful_shutdown=2))
    # uvicorn shuts down on Ctrl+C / Ctrl+Break and then re-raises the signal; make both a KeyboardInterrupt
    # so the session is always finalised below instead of the process dying on the re-raised Ctrl+Break.
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        if pipe.is_alive():
            pipe.join(timeout=5)
        src.release()
        print(f"Session written: {rec.close(final_status=pipe.status)}", flush=True)


if __name__ == "__main__":
    main()
