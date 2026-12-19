"""What the page and the renderer show: FUSE's decision when the state has a "fuse" block, else the smoother's, unchanged.

There are no JS tests in this repo: the page's side is covered here through what it consumes (the hello and the frame
packets from ddd.server.Hub) and the renderer's check (ddd.render.check_fuse_drawn), which runs on every rendered frame
of a FUSE session against what app.js drew."""
import hashlib
import json
import re

import pytest

from ddd import config
from ddd.core import display_alert
from ddd.render import FUSE_TAG, check_fuse_drawn
from ddd.server import Client, Hub, make_hello

TONES7 = ["ok", "phone", "warn", "warn", "warn", "warn", "idle"]
META = {"model": "m", "alert_threshold": 0.8, "classes": ["attentive", "phone", "eat_drink", "groom", "away", "yawn", "no_driver"],
        "labels": ["Attentive", "On the phone", "Eating or drinking", "Hair and makeup", "Looking away", "Yawning", "No driver"]}
SOURCE = {"name": "x.mp4", "kind": "file", "fps": 10, "width": 1920, "height": 1080}


def hello():
    return make_hello(META, SOURCE, {"tau": 0.6}, {"mode": "none", "cropped": False})


def plain_states():
    """A fixed no-FUSE sequence: attentive, then phone (an event), then not sure (an event), 10 fps."""
    out = []
    for k in range(40):
        shown = 0 if k < 12 else 1 if k < 30 else -1
        ev = {12: {"t": 1.2, "class": 1, "conf": 0.9, "p": 0.85}, 30: {"t": 3.0, "class": -1, "conf": 0.4, "p": 0.5}}.get(k)
        out.append({"i": k, "t": round(k / 10, 5), "src_frame": k, "probs_raw": [0.5, 0.5, 0, 0, 0, 0, 0],
                    "probs": [0.5, 0.5, 0, 0, 0, 0, 0], "top": 0, "shown": shown, "shown_conf": 0.5, "since_t": 0.0,
                    "fps": 10.0, "infer_ms": 1.0, "event": ev, "p_distracted": 0.5})
    return out


class Every(Client):
    """A page that keeps every packet it is sent, with its keep flag (a real Client drops plain frames when behind)."""
    def __init__(self):
        super().__init__()
        self.sent = []

    def put(self, item, keep=False):
        self.sent.append((item, keep))


def fanout(states):
    hub, c = Hub(hello()), Every()
    hub.clients.add(c)
    for s in states:
        hub._fanout(s, b"JPEG")
    return hub, c.sent


# --------------------------------------------------------------------------------------------------- FUSE off: unchanged
# sha256 of the hello and of the packets (bytes + keep flags) that main a00117f's ddd.server produced for plain_states()
GOLDEN_HELLO = "355abc6a3222a8e5c5623e695b4b152008348d6e48d54f5ae33978fe2de3652f"
GOLDEN_PACKETS = "830dd7bf8111896d0cd792ada5d2c951c03e745e20c3a20a1d8055b5d68e6995"


def digest_packets(items):
    h = hashlib.sha256()
    for packet, keep in items:
        h.update(packet + bytes([keep]))
    return h.hexdigest()


def test_fuse_off_page_payload_byte_identical():
    hub, items = fanout(plain_states())
    assert hashlib.sha256(hub.hello().encode()).hexdigest() == GOLDEN_HELLO
    assert digest_packets(items) == GOLDEN_PACKETS
    assert [k for _, k in items].count(True) == 2 and [e["t"] for e in hub.events] == [1.2, 3.0]


def test_fuse_off_display_is_the_smoother():
    for s in plain_states():
        assert display_alert(s, TONES7) == (s["shown"] == 1, s["shown"], None)
    assert display_alert({"shown": 0}, TONES7) == (False, 0, None)        # attentive is shown, but it is no alert
    assert display_alert({"shown": 6}, TONES7) == (False, 6, None)        # nor is no driver


# ---------------------------------------------------------------------------------------------------- FUSE on: its decision
def fuse(alert, source, name, s=0.5):
    return {"alert": alert, "source": source, "name": name, "s": s, "t_moment": None, "moments": []}


def fuse_states():
    """The smoother: attentive throughout, then phone from 3.0 s (with its own event). FUSE: nothing, then a student-only
    alert (eat_drink) from 1.0 s while the app shows attentive, then the app's phone from 3.0 s, then a yawn cue alone."""
    out = []
    for k, st in enumerate(plain_states()):
        shown = 0 if k < 30 else 1
        f = fuse(False, None, -1) if k < 10 else fuse(True, "student", 2, 0.98) if k < 30 else \
            fuse(True, "app", 1) if k < 35 else fuse(True, "yawn", 5)
        out.append({**st, "shown": shown, "event": {"t": 3.0, "class": 1, "conf": 0.9, "p": 0.85} if k == 30 else None,
                    "fuse": f})
    return out


def test_display_alert_is_fuses_decision():
    ss = fuse_states()
    assert display_alert(ss[5], TONES7) == (False, -1, None)
    assert ss[15]["shown"] == 0 and display_alert(ss[15], TONES7) == (True, 2, "student")   # the smoother is off: FUSE alerts
    assert display_alert(ss[32], TONES7) == (True, 1, "app")
    assert ss[37]["shown"] == 1 and display_alert(ss[37], TONES7) == (True, 5, "yawn")       # FUSE's name, not the smoother's
    for s in ss:
        assert display_alert(s, TONES7) == (s["fuse"]["alert"], s["fuse"]["name"], s["fuse"]["source"])


def test_hub_follows_fuse():
    hub, items = fanout(fuse_states())
    h = json.loads(hub.hello())
    assert h["timeline"] == [[0.0, -1], [1.0, 2], [3.0, 1], [3.5, 5]]          # FUSE's classes, not the smoother's 0 / 1
    assert h["events"] == [{"t": 1.0, "class": 2, "source": "student"}, {"t": 3.0, "class": 1, "source": "app"},
                           {"t": 3.5, "class": 5, "source": "yawn"}]           # the smoother's own event at 3.0 is not kept
    assert [k for k, (_, keep) in enumerate(items) if keep] == [10, 30, 35]    # frames with a FUSE change are never dropped
    packet = items[15][0]
    n = int.from_bytes(packet[:4], "big")
    assert json.loads(packet[4:4 + n]) == fuse_states()[15]                    # the page gets the state, fuse block and all


def page_for(state, labels=META["labels"], unsure="Watching"):
    """What a correct app.js draws for a FUSE state (displayed(): FUSE's class and FUSE_TAG[source])."""
    f = state["fuse"]
    return {"fuse": {"cls": f["name"], "tag": FUSE_TAG.get(f["source"], "")}, "name": unsure if f["name"] == -1 else labels[f["name"]]}


def test_render_check_passes_fuses_drawing_and_refuses_the_smoothers():
    h = {**hello(), "tones": TONES7}
    want = {5: (False, -1, None, "Watching", ""), 15: (True, 2, "student", "Eating or drinking", "temporal"),
            32: (True, 1, "app", "On the phone", "app"), 37: (True, 5, "yawn", "Yawning", "yawn")}
    ss = fuse_states()
    for k, (alert, name, source, text, tag) in want.items():
        page = page_for(ss[k])
        assert page["name"] == text and page["fuse"]["tag"] == tag
        assert check_fuse_drawn(0, ss[k], page, h) == {"alert": alert, "name": name, "source": source}
    smoother = {"fuse": {"cls": 0, "tag": ""}, "name": "Attentive"}            # what the page drew before this change
    with pytest.raises(RuntimeError, match="FUSE says"):
        check_fuse_drawn(0, ss[15], smoother, h)
    with pytest.raises(RuntimeError, match="FUSE says"):                       # right class, no source tag
        check_fuse_drawn(0, ss[15], {**page_for(ss[15]), "fuse": {"cls": 2, "tag": ""}}, h)
    plain = {**h, "model": {k: v for k, v in META.items() if k != "alert_threshold"}}
    assert check_fuse_drawn(0, ss[5], page_for(ss[5], unsure="Not sure"), plain)["alert"] is False


def test_page_and_renderer_share_the_tags():
    js = (config.WEB / "app.js").read_text(encoding="utf-8")
    m = re.search(r"const FUSE_TAG = (\{[^}]*\});", js)
    assert m and json.loads(re.sub(r"(\w+):", r'"\1":', m.group(1)).replace("'", '"')) == FUSE_TAG
    html = (config.WEB / "index.html").read_text(encoding="utf-8")
    assert '<span class="tag" id="tag" hidden></span>' in html                # hidden unless FUSE gives a source
