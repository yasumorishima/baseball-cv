"""core/obp_c3d.py against a small local zip served with HTTP range requests (no real download)."""
import io
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import obp_c3d  # noqa: E402

FILES = {
    "c3d/000009/000009_000123_63_140_R_002_754.c3d": bytes(range(256)) * 9000,
    "c3d/000009/000009_000123_63_140_R_001_746.c3d": b"first" * 1000,
    "c3d/000009/000009_000123_model.c3d": b"static",
    "c3d/000004/000004_000103_75_236_R_003_972.c3d": b"other" * 1000,
}
Q1 = "000009_000123_63_140_R_001_746.c3d"
BIG = "000009_000123_63_140_R_002_754.c3d"


@pytest.fixture
def server(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in FILES.items():
            z.writestr(name, data)
    blob = buf.getvalue()
    state = {"ranges": True, "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()

        def do_GET(self):
            state["requests"] += 1
            body, code = blob, 200
            if state["ranges"]:
                a, b = self.headers["Range"].removeprefix("bytes=").split("-")
                body, code = blob[int(a):int(b) + 1], 206
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(obp_c3d, "RELEASE", f"http://127.0.0.1:{httpd.server_port}/{{mode}}.zip")
    yield state
    httpd.shutdown()
    httpd.server_close()


def test_fetch_writes_the_exact_bytes(server, tmp_path):
    paths = obp_c3d.fetch([Q1, BIG], tmp_path)
    assert [p.name for p in paths] == [Q1, BIG]
    for p in paths:
        assert p.read_bytes() == FILES[f"c3d/000009/{p.name}"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [Q1, BIG]


def test_existing_file_is_kept_without_a_request(server, tmp_path):
    (tmp_path / Q1).write_bytes(b"mine")
    obp_c3d.fetch([Q1], tmp_path)
    assert (tmp_path / Q1).read_bytes() == b"mine" and server["requests"] == 0


def test_unknown_names_stop(server, tmp_path):
    with pytest.raises(FileNotFoundError):
        obp_c3d.fetch(["000009_000123_63_140_R_099_746.c3d"], tmp_path)
    with pytest.raises(ValueError):
        obp_c3d.fetch(["000009_000123_model.c3d"], tmp_path)


def test_server_without_ranges_stops(server, tmp_path):
    server["ranges"] = False
    with pytest.raises(RuntimeError, match="range request"):
        obp_c3d.fetch([Q1], tmp_path)
    assert not list(tmp_path.iterdir())


def test_trials_are_sorted_and_exclude_models(server):
    with obp_c3d.open_release("hitting") as zf:
        assert list(obp_c3d.trial_members(zf, "hitting")) == [
            "000004_000103_75_236_R_003_972.c3d", Q1, BIG]


def test_samples_are_trials_of_their_mode():
    assert {m: obp_c3d.mode_of(n) for m, n in obp_c3d.SAMPLE.items()} == {
        "pitching": "pitching", "hitting": "hitting"}
