"""python -m ddd.render --session <session dir> --out <file.mp4> [--fps 60] [--start S] [--end S] [--scale 1|2]

Replays a recorded session through the same interface (ddd/web, in render mode) and writes a 60 fps H.264 film plus
<file.mp4>.frames.jsonl, one line per output frame: which session frame is on screen and the values drawn.

How it keeps time: output frame n is film time n / fps; it shows session time start + n / fps. The page has no clock
of its own in render mode: it is handed the virtual time of each output frame, runs the timers due by then, applies
the session frames whose recorded t has passed (the picture is decoded from the source at the recorded src_frame;
the numbers come from frames.jsonl), pauses every CSS transition/animation and sets it to the virtual time, and only
then is the screenshot taken. Nothing depends on wall time, so a slow machine changes how long a render takes, never
what is in it. No model runs here.
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import quote
from pathlib import Path

import cv2

from . import config
from .core import display_alert
from .pipeline import encode_jpeg
from .server import Hub, make_hello

CHROME_NAMES = ("chrome", "google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
CHROME_PATHS = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                *(os.path.join(os.environ[v], r"Google\Chrome\Application\chrome.exe")   # per machine, x86, per user
                  for v in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA") if os.environ.get(v)))


def find_chrome() -> str:
    """DDD_CHROME, else Chrome or Chromium on the PATH, else the usual macOS and Windows install places."""
    found = os.environ.get("DDD_CHROME") or next(filter(None, map(shutil.which, CHROME_NAMES)), None) \
        or next((p for p in CHROME_PATHS if os.path.isfile(p)), None)
    if not found:
        raise FileNotFoundError("Google Chrome not found: set DDD_CHROME to the Chrome or Chromium executable")
    return found


SCRATCH = Path(os.environ.get("DDD_SCRATCH") or tempfile.gettempdir())   # where the temporary browser profile lives
RENDER_JPEG_QUALITY = 95
CHROME_FLAGS = ["--headless=new", "--hide-scrollbars", "--mute-audio", "--no-first-run", "--no-default-browser-check",
                "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-extensions",
                "--run-all-compositor-stages-before-draw", "--disable-gpu"]   # software paint: ~6x faster screenshots here


def load_session(folder: Path) -> tuple[dict, list[dict]]:
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    frames = [json.loads(l) for l in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return session, frames


def source_video(folder: Path, session: dict) -> Path:
    src = session["source"]
    return folder / session["camera_video"]["file"] if src["kind"] == "camera" else Path(src["path"])


def session_hello(session: dict) -> dict:
    src = session["source"]
    crop = session.get("crop") or config.CropConfig(mode="none").describe(src["width"], src["height"])  # pre-crop sessions
    return make_hello(session["model"], src, session["smoothing"], crop)


def schedule(frames: list[dict], start: float, end: float, fps: float):
    """-> (frames before the first shown one, [(n, t_session, [due frames])] per output frame).
    A session frame is due at the first output frame whose session time has reached its t."""
    n_out = round((end - start) * fps)
    eps = 1e-4   # recorded t is rounded to 5 decimals; far under one output frame
    k = 0
    while k < len(frames) and frames[k]["t"] <= start + eps:
        k += 1
    before, steps = frames[:max(0, k - 1)], []
    for n in range(n_out):
        t = start + n / fps
        due = [frames[k - 1]] if n == 0 and k > 0 else []
        while k < len(frames) and frames[k]["t"] <= t + eps:
            due.append(frames[k]); k += 1
        steps.append((n, t, due))
    return before, steps


class FrameReader:
    """Decodes the source sequentially (the same frame numbering as the pipeline's cap.read() loop)."""
    def __init__(self, path: Path):
        self.path, self.cap, self.pos, self.frame = path, None, -1, None

    def get(self, k: int):
        if self.cap is None or k < self.pos:
            if self.cap is not None:
                self.cap.release()
            self.cap, self.pos, self.frame = cv2.VideoCapture(str(self.path)), -1, None
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open {self.path}")
        while self.pos < k:
            ok, f = self.cap.read()
            if not ok:
                raise RuntimeError(f"{self.path} has no frame {k} (ended at {self.pos})")
            self.pos, self.frame = self.pos + 1, f
        return self.frame

    def close(self):
        if self.cap is not None:
            self.cap.release()


class Chrome:
    """Headless system Chrome driven over the DevTools protocol (no Playwright)."""
    def __init__(self, scale: int):
        from websockets.sync.client import connect
        self.profile = Path(tempfile.mkdtemp(prefix="chrome-render-", dir=SCRATCH))
        self.proc = subprocess.Popen(
            [find_chrome(), *CHROME_FLAGS, f"--force-device-scale-factor={scale}",
             "--window-size=1920,1080", "--remote-debugging-port=0", f"--user-data-dir={self.profile}", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        port_file = self.profile / "DevToolsActivePort"
        for _ in range(150):
            if port_file.exists() and port_file.read_text().strip():
                break
            time.sleep(0.1)
        port = int(port_file.read_text().splitlines()[0])
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
                break
            except (OSError, StopIteration):
                time.sleep(0.1)
        self.ws = connect(ws_url, max_size=None, open_timeout=20).__enter__()
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv(timeout=120))
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m["result"]

    def eval(self, expr: str):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"page error: {r['exceptionDetails']}")
        return r["result"].get("value")

    def close(self):
        try:
            self.call("Browser.close")
        except Exception:
            pass
        try:
            self.ws.close()
        except Exception:
            pass
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill(); self.proc.wait(5)
        shutil.rmtree(self.profile, ignore_errors=True)


FUSE_TAG = {"app": "app", "student": "temporal", "yawn": "yawn"}   # app.js FUSE_TAG


def check_fuse_drawn(n: int, state: dict, page: dict, hello: dict) -> dict:
    """The page's drawn class, hero name and source tag for a FUSE state must be display_alert's -> {alert, name, source}."""
    alert, name, source = display_alert(state, hello["tones"])
    unsure = "Watching" if hello["model"].get("alert_threshold") is not None else "Not sure"   # app.js unsureLabel
    want = {"cls": name, "tag": FUSE_TAG.get(source, ""), "name": unsure if name == -1 else hello["labels"][name]}
    got = {"cls": page["fuse"]["cls"], "tag": page["fuse"]["tag"], "name": page["name"]}
    if got != want:
        raise RuntimeError(f"output frame {n}: the page draws {got} for session frame {state['i']}, FUSE says {want}")
    return {"alert": alert, "name": name, "source": source}


def ffmpeg_writer(out: Path, fps: int) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "png",
         "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
         "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv", "-c:v", "libx264",
         "-preset", "medium", "-crf", "13", "-threads", "6", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-color_range", "tv", "-r", str(fps), "-movflags", "+faststart", "-an", str(out)],
        stdin=subprocess.PIPE)


def render(session_dir: Path, out: Path, fps: int = 60, start: float = 0.0, end: float | None = None, scale: int = 1,
           progress=True, label: str = "", window: float = 0) -> dict:
    session, frames = load_session(session_dir)
    if not frames:
        raise SystemExit("the session has no frames")
    src_fps = session["source"].get("fps") or 30.0
    end = frames[-1]["t"] + 1 / src_fps if end is None else end
    if end <= start:
        raise SystemExit("--end must be after --start")
    before, steps = schedule(frames, start, end, fps)

    hello = session_hello(session)
    hub = Hub(hello)
    for f in before:
        hub.track(f)
    hello = json.loads(hub.hello())
    hello["status"] = "running"

    reader = FrameReader(source_video(session_dir, session))
    out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = open(str(out) + ".frames.jsonl", "w", encoding="utf-8", newline="\n")
    chrome = ffm = None
    t0 = time.perf_counter()
    try:
        chrome = Chrome(scale)
        chrome.call("Emulation.setDeviceMetricsOverride", width=1920, height=1080, deviceScaleFactor=scale, mobile=False)
        chrome.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "no-preference"}])
        chrome.call("Page.navigate", url=(config.WEB / "index.html").as_uri() + "?render" + (f"&label={quote(label)}" if label else "")
                    + (f"&window={window:g}" if window else ""))
        for _ in range(200):
            if chrome.eval("document.readyState === 'complete' && !!window.__render && document.fonts.status === 'loaded'"):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("the page did not load in render mode")
        chrome.eval(f"__render.init({json.dumps(hello)})")
        ffm = ffmpeg_writer(out, fps)
        shown = None
        for n, t, due in steps:
            jpeg = None
            if due:
                shown = due[-1]
                jpeg = base64.b64encode(encode_jpeg(reader.get(shown["src_frame"]), RENDER_JPEG_QUALITY,
                                                    1920 * scale)).decode()
            page = chrome.eval(f"__render.step({n * 1000 / fps!r}, {json.dumps(due)}, {json.dumps(jpeg)})")
            if shown is not None and page["i"] != shown["i"]:
                raise RuntimeError(f"output frame {n}: page shows session frame {page['i']}, expected {shown['i']}")
            row = {"n": n, "t_out": round(n / fps, 6), "t_session": round(t, 6),
                   "session_i": page["i"], "src_frame": page["src_frame"], "t_frame": page["t"],
                   "shown": page["shown"], "shown_conf": page["shown_conf"], "num_on_page": page["num"],
                   "name_on_page": page["name"]}
            if "fuse" in page:   # FUSE on: what the page draws must be FUSE's decision
                row["fuse_on_page"] = check_fuse_drawn(n, shown, page, hello)
            png = base64.b64decode(chrome.call("Page.captureScreenshot", format="png", optimizeForSpeed=True)["data"])
            ffm.stdin.write(png)
            sidecar.write(json.dumps(row, separators=(",", ":")) + "\n")
            if progress and (n + 1) % 60 == 0:
                el = time.perf_counter() - t0
                print(f"  {n + 1}/{len(steps)} frames, {el / ((n + 1) / fps):.1f} s of render per s of film", file=sys.stderr)
        ffm.stdin.close()
        if ffm.wait() != 0:
            raise RuntimeError(f"ffmpeg failed ({ffm.returncode})")
    finally:
        sidecar.close()
        reader.close()
        if chrome is not None:
            chrome.close()
        if ffm is not None and ffm.poll() is None:
            ffm.kill(); ffm.wait()
    wall = time.perf_counter() - t0
    film = len(steps) / fps
    return {"out": str(out), "frames": len(steps), "film_seconds": film, "wall_seconds": round(wall, 2),
            "render_seconds_per_film_second": round(wall / film, 2)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ddd.render", description=__doc__.splitlines()[0])
    ap.add_argument("--session", required=True, type=Path, help="session folder (session.json + frames.jsonl)")
    ap.add_argument("--out", required=True, type=Path, help="output .mp4")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--start", type=float, default=0.0, help="session time to start at, seconds")
    ap.add_argument("--end", type=float, default=None, help="session time to end at, seconds (default: the end)")
    ap.add_argument("--scale", type=int, choices=[1, 2], default=1, help="1 = 1920x1080, 2 = 3840x2160")
    ap.add_argument("--label", default="", help="word shown in the header in place of the source file name")
    ap.add_argument("--window", type=float, default=0, help="seconds the strip holds (default: the session's setting)")
    a = ap.parse_args(argv)
    print(json.dumps(render(a.session, a.out, a.fps, a.start, a.end, a.scale, label=a.label, window=a.window)))


if __name__ == "__main__":
    main()
