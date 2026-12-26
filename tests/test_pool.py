"""Concurrency of the worker, shown with fake engines: no models are needed."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from stt_engines import ENGINES, STTEngine, Transcript
from stt_engines.pool import EnginePool
from stt_worker import app as worker

WAIT_S = 5  # upper bound for things that must happen
QUIET_S = 0.2  # how long to watch that something does not happen


class GateEngine(STTEngine):
    """Blocks inside transcribe until the test opens the gate."""

    key = "gate"
    default_model = "std"
    pooled = True
    size = 2

    built: list["GateEngine"] = []
    entered = threading.Semaphore(0)
    gate = threading.Event()

    @classmethod
    def pool_size(cls):
        return cls.size

    def __init__(self, model=None):
        super().__init__(model)
        self.built.append(self)
        self.running = 0

    def transcribe(self, audio_path, language=None):
        self.running += 1
        assert self.running == 1, "one instance served two requests at once"
        try:
            self.entered.release()
            if language == "boom":
                raise RuntimeError("boom")
            assert self.gate.wait(WAIT_S)
            return Transcript(text=audio_path, language=language)
        finally:
            self.running -= 1


class GateSerialEngine(GateEngine):
    key = "gate_serial"
    pooled = False


@pytest.fixture
def client(monkeypatch):
    for cls in (GateEngine, GateSerialEngine):
        monkeypatch.setattr(cls, "built", [])
        monkeypatch.setattr(cls, "entered", threading.Semaphore(0))
        monkeypatch.setattr(cls, "gate", threading.Event())
        monkeypatch.setitem(ENGINES, cls.key, cls)
    monkeypatch.setattr(worker, "_cache", {})
    return TestClient(worker.app)


def _post(client, engine="gate", **fields):
    return client.post("/transcribe", json={"engine": engine, "audio_path": "x.wav", **fields})


def _entered(cls, n):
    return all(cls.entered.acquire(timeout=WAIT_S) for _ in range(n))


def _busy(client):
    return client.get("/health").json()["pools"]["gate"]


def test_n_requests_run_at_once_and_the_next_one_waits(client):
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(_post, client) for _ in range(3)]
        assert _entered(GateEngine, 2)  # two are inside transcribe at the same time
        assert not GateEngine.entered.acquire(timeout=QUIET_S)  # the third is not
        assert _busy(client) == {"instances": 2, "busy": 2}
        GateEngine.gate.set()
        assert [f.result().status_code for f in futures] == [200, 200, 200]
    assert _entered(GateEngine, 1)
    assert _busy(client) == {"instances": 2, "busy": 0}
    assert len(GateEngine.built) == 2


def test_a_failed_request_frees_its_instance(client):
    for _ in range(3):  # more failures than instances
        assert _post(client, language="boom").status_code == 500
    assert _busy(client) == {"instances": 2, "busy": 0}
    GateEngine.gate.set()
    assert _post(client).status_code == 200


def test_other_engines_keep_the_one_global_lock(client):
    with ThreadPoolExecutor(2) as pool:
        # two different models of an engine without a pool still share the lock
        futures = [pool.submit(_post, client, "gate_serial", model=m) for m in ("a", "b")]
        assert _entered(GateSerialEngine, 1)
        assert not GateSerialEngine.entered.acquire(timeout=QUIET_S)
        GateSerialEngine.gate.set()
        assert [f.result().status_code for f in futures] == [200, 200]


def test_a_pooled_engine_does_not_wait_for_the_global_lock(client):
    with ThreadPoolExecutor(2) as pool:
        serial = pool.submit(_post, client, "gate_serial")
        assert _entered(GateSerialEngine, 1)  # holds the global lock
        pooled = pool.submit(_post, client)
        assert _entered(GateEngine, 1)  # loaded and running meanwhile
        GateEngine.gate.set()
        GateSerialEngine.gate.set()
        assert serial.result().status_code == pooled.result().status_code == 200


def test_the_default_model_by_name_uses_the_same_pool(client):
    GateEngine.gate.set()
    assert _post(client).json()["model"] == "std"
    assert _post(client, model="std").json()["model"] == "std"
    assert len(GateEngine.built) == 2
    assert client.get("/health").json()["loaded"] == ["gate"]


def test_every_spelling_of_a_model_shares_the_same_instances(client):
    spellings = [("gate", None), ("gate", "std"), ("gate:std", None), ("gate:std", "std")]
    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(_post, client, e, model=m) for e, m in spellings * 2]
        assert _entered(GateEngine, 2)
        assert not GateEngine.entered.acquire(timeout=QUIET_S)
        assert client.get("/health").json()["pools"]["gate"] == {"instances": 2, "busy": 2}
        GateEngine.gate.set()
        assert {f.result().status_code for f in futures} == {200}
    assert len(GateEngine.built) == 2
    assert client.get("/health").json()["loaded"] == ["gate"]


def test_a_model_inside_the_engine_string_is_the_model(client):
    GateEngine.gate.set()
    assert _post(client, "gate:other").json()["model"] == "other"
    assert _post(client, "gate", model="other").status_code == 200
    assert client.get("/health").json()["loaded"] == ["gate:other"]


def test_two_different_models_in_one_request_are_refused(client):
    assert _post(client, "gate:one", model="two").status_code == 400
    assert GateEngine.built == []


def test_health_shows_a_pool_that_is_not_loaded_yet(client):
    assert _busy(client) == {"instances": 0, "busy": 0}


def test_preload_loads_every_instance_at_start(client, monkeypatch):
    monkeypatch.setenv("STT_PRELOAD", " gate:std , mock,")
    with TestClient(worker.app) as started:
        assert _busy(started) == {"instances": 2, "busy": 0}
        assert started.get("/health").json()["loaded"] == ["gate", "mock"]


def test_a_failed_preload_stops_the_start(client, monkeypatch):
    monkeypatch.setenv("STT_PRELOAD", "no_such_engine")
    with pytest.raises(KeyError, match="no_such_engine"), TestClient(worker.app):
        pass


def test_a_pool_needs_an_instance():
    with pytest.raises(ValueError):
        EnginePool([])
