"""The local server refuses foreign Hosts (DNS rebinding) and foreign WebSocket Origins (cross-site hijacking)."""
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ddd.server import Hub, make_app

PORT = 4873
HELLO = {"model": {"model": "t", "labels": []}, "standin": False, "labels": [], "source": {}, "crop": None, "config": {}}


class FakePipeline:
    def start(self): pass
    def stop(self): pass
    def toggle_pause(self): pass


@pytest.fixture()
def client():
    with TestClient(make_app(Hub(HELLO), FakePipeline(), PORT), base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c


@pytest.mark.parametrize("host", [f"127.0.0.1:{PORT}", f"localhost:{PORT}"])
def test_http_own_host_ok(client, host):
    r = client.get("/", headers={"host": host})
    assert r.status_code == 200 and "<title>Heed</title>" in r.text


@pytest.mark.parametrize("host", ["evil.example:4873", f"127.0.0.1:{PORT + 1}", "127.0.0.1", "localhost", "attacker.test"])
def test_http_foreign_host_refused(client, host):
    assert client.get("/", headers={"host": host}).status_code == 400


@pytest.mark.parametrize("host,origin", [(f"127.0.0.1:{PORT}", f"http://127.0.0.1:{PORT}"),
                                         (f"localhost:{PORT}", f"http://localhost:{PORT}")])
def test_ws_own_origin_accepted(client, host, origin):
    with client.websocket_connect("/ws", headers={"host": host, "origin": origin}) as ws:
        assert ws.receive_json()["type"] == "hello"


@pytest.mark.parametrize("host,origin", [
    (f"127.0.0.1:{PORT}", "http://evil.example"),                  # another site's page
    (f"127.0.0.1:{PORT}", f"http://127.0.0.1:{PORT + 1}"),         # another local port
    (f"127.0.0.1:{PORT}", f"https://127.0.0.1:{PORT}"),
    (f"127.0.0.1:{PORT}", "null"),                                 # file:// or sandboxed iframe
    (f"127.0.0.1:{PORT}", None),                                   # no Origin at all
    ("evil.example:4873", f"http://127.0.0.1:{PORT}"),             # DNS rebinding: foreign Host
])
def test_ws_foreign_refused_before_accept(client, host, origin):
    headers = {"host": host} | ({"origin": origin} if origin else {})
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws", headers=headers) as ws:
            ws.receive_json()
    assert e.value.code == 1008


def test_publish_after_loop_closed_is_quiet():
    # the pipeline thread may still publish while uvicorn shuts down; that must not raise (it marked sessions "error")
    import asyncio
    hub = Hub(HELLO)
    hub.loop = asyncio.new_event_loop()
    hub.loop.close()
    hub.publish({"t": 0, "shown": -1, "event": None}, b"")
    hub.set_status("stopped")
