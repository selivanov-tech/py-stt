import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stt_eval import loadtest
from stt_eval.loadtest import Reply, summarize

SECRET = "words nobody may store"
TOKEN = "test-token-123"


class FakeService(ThreadingHTTPServer):
    """Answers /v1/transcribe with a scripted list of statuses, then 200."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.statuses: list[int] = []
        self.requests: list[dict] = []
        self.authorization: list[str | None] = []
        self.running = self.most_running = 0
        self.lock = threading.Lock()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    server: FakeService

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.requests.append({"path": self.path, **body})
            self.server.authorization.append(self.headers["Authorization"])
            self.server.running += 1
            self.server.most_running = max(self.server.most_running, self.server.running)
            status = self.server.statuses.pop(0) if self.server.statuses else 200
        time.sleep(0.05)
        with self.server.lock:
            self.server.running -= 1
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps({"text": SECRET, "error": SECRET}).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def service(monkeypatch):
    monkeypatch.delenv("STT_TOKEN", raising=False)
    with FakeService() as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


@pytest.fixture
def clips(tmp_path, monkeypatch):
    monkeypatch.setattr(loadtest, "audio_duration_s", lambda path: 10.0)
    paths = [tmp_path / "private-name-1.ogg", tmp_path / "private-name-2.ogg"]
    for path in paths:
        path.write_bytes(b"audio")
    return [str(p) for p in paths]


def test_levels_are_reached_and_requests_carry_inline_audio(service, clips, tmp_path):
    out = tmp_path / "out"
    args = [*clips, "--url", service.url, "--levels", "1,4", "--language", "ru"]
    assert loadtest.main([*args, "--out", str(out)]) == 0

    result = json.loads((out / "results.json").read_text())
    assert [(r["parallel"], r["requests"], r["ok"]) for r in result["levels"]] == [
        (1, 2, 2),
        (4, 4, 4),  # the list of two is repeated until the level can be reached
    ]
    assert service.most_running == 4
    assert len(service.requests) == 1 + 2 + 4  # the first one is the warm-up
    first = {"path": "/v1/transcribe", "audio_base64": "YXVkaW8=", "language": "ru"}
    assert service.requests[0] == first


def test_refused_and_failed_are_counted_apart(service, clips, tmp_path):
    service.statuses = [200, 429, 503, 502, 200]
    args = [*clips, "--url", service.url, "--levels", "1", "--repeat", "2"]
    assert loadtest.main([*args, "--out", str(tmp_path / "out")]) == 1

    (row,) = json.loads((tmp_path / "out/results.json").read_text())["levels"]
    assert (row["ok"], row["refused"], row["failed"]) == (1, 2, 1)
    assert row["statuses"] == {"200": 1, "429": 1, "502": 1, "503": 1}


def test_nothing_private_is_stored_or_printed(service, clips, tmp_path, capsys):
    service.statuses = [200, 500]
    out = tmp_path / "out"
    loadtest.main([*clips, "--url", service.url, "--levels", "1", "--out", str(out)])

    written = "".join(p.read_text() for p in out.iterdir()) + capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == ["results.json", "summary.md"]
    for private in (SECRET, "private-name", "YXVkaW8=", service.url):
        assert private not in written


@pytest.mark.parametrize("statuses", [[], [200, 401], [401]])
def test_the_token_is_sent_and_never_shown(service, clips, tmp_path, monkeypatch, capsys, statuses):
    monkeypatch.setenv("STT_TOKEN", TOKEN)
    service.statuses = statuses
    out = tmp_path / "out"
    loadtest.main([*clips, "--url", service.url, "--levels", "1", "--out", str(out)])

    assert set(service.authorization) == {f"Bearer {TOKEN}"}
    shown = capsys.readouterr()
    written = "".join(p.read_text() for p in out.iterdir()) if out.exists() else ""
    assert TOKEN not in shown.out + shown.err + written


def test_no_token_no_header(service, clips, tmp_path):
    loadtest.main([*clips, "--url", service.url, "--levels", "1", "--out", str(tmp_path / "o")])
    assert set(service.authorization) == {None}


def test_a_token_that_breaks_the_header_is_refused_without_showing_it(
    service, clips, monkeypatch, capsys
):
    monkeypatch.setenv("STT_TOKEN", f"{TOKEN}\n{TOKEN}")
    with pytest.raises(SystemExit):
        loadtest.main([*clips, "--url", service.url])
    assert TOKEN not in capsys.readouterr().err
    assert service.requests == []


def test_a_failed_warm_up_measures_nothing(clips, tmp_path, capsys):
    out = tmp_path / "out"
    assert loadtest.main([*clips, "--url", "http://127.0.0.1:1", "--out", str(out)]) == 1
    assert "ConnectionError" in capsys.readouterr().out
    assert not out.exists()


def test_numbers_come_from_successful_requests():
    replies = [
        Reply("200", 1.0, 30.0),
        Reply("200", 3.0, 20.0),
        Reply("200", 2.0, 10.0),
        Reply("429", 0.01, 60.0),
        Reply("ReadTimeout", 9.0, 60.0),
    ]
    row = summarize(2, replies, wall_s=4.0)
    assert (row["median_s"], row["worst_s"], row["audio_s_per_wall_s"]) == (2.0, 3.0, 15.0)
    assert (row["ok"], row["refused"], row["failed"]) == (3, 1, 1)

    nothing = summarize(2, replies[3:], wall_s=4.0)
    assert (nothing["median_s"], nothing["audio_s_per_wall_s"]) == (None, 0.0)
