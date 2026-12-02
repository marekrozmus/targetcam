"""Nothing is downloaded until the user agrees: the manager, the detectors' behaviour without consent, the API."""
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.ai as ai_mod
import app.faces as faces_mod
import app.models as models_mod
from app.capture import CaptureService
from app.faces import FaceDetector
from app.main import create_app
from app.models import ModelManager, ModelNeeded, ModelSpec
from app.robocop import RobocopService

from .test_scan import FakeScanner, FakeThermal, StaticOrangeWebcam

SPEC = ModelSpec("demo", "Demo model", "does a demo", "demo.onnx", "https://example.test/demo.onnx", "https://example.test", 1.5, min_bytes=3)


@pytest.fixture
def folder(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(ai_mod, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(faces_mod, "MODELS_DIR", tmp_path)
    monkeypatch.delenv("TARGETCAM_ALLOW_DOWNLOADS", raising=False)
    return tmp_path


@pytest.fixture
def downloads(monkeypatch):
    """Replace the real download: records the calls and writes a small file."""
    calls: list[str] = []
    gate = threading.Event()
    gate.set()

    def fake(url, dest, **kw):
        calls.append(url)
        gate.wait(5)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"onnx-bytes")

    monkeypatch.setattr(models_mod, "download_file", fake)
    fake.calls, fake.gate = calls, gate
    return fake


def manager() -> ModelManager:
    m = ModelManager()
    m.register(SPEC)
    return m


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_without_consent_nothing_is_downloaded_and_the_feature_is_waiting(folder, downloads) -> None:
    m = manager()
    assert m.state("demo") == "absent"
    with pytest.raises(ModelNeeded) as err:
        m.downloader("demo")(SPEC.url, folder / SPEC.file)
    assert "Demo model" in str(err.value) and "1.5 MB" in str(err.value) and not err.value.declined
    assert downloads.calls == [] and m.state("demo") == "needed"


def test_agreeing_downloads_once_in_the_background(folder, downloads) -> None:
    m = manager()
    with pytest.raises(ModelNeeded):
        m.downloader("demo")(SPEC.url, folder / SPEC.file)
    m.allow("demo")
    assert wait_for(lambda: m.state("demo") == "present")
    assert downloads.calls == [SPEC.url] and (folder / SPEC.file).read_bytes() == b"onnx-bytes"
    m.downloader("demo")(SPEC.url, folder / SPEC.file)  # a detector asking again: nothing more to do
    assert len(downloads.calls) == 1


def test_a_detector_asking_while_the_download_runs_waits_for_it_instead_of_downloading_twice(folder, downloads) -> None:
    m = manager()
    downloads.gate.clear()
    m.allow("demo")
    assert wait_for(lambda: m.state("demo") == "downloading")
    done = threading.Thread(target=lambda: m.downloader("demo")(SPEC.url, folder / SPEC.file))
    done.start()
    time.sleep(0.1)
    downloads.gate.set()
    done.join(5)
    assert not done.is_alive() and len(downloads.calls) == 1 and m.state("demo") == "present"


def test_a_failed_download_is_reported_and_can_be_retried(folder, monkeypatch) -> None:
    m = manager()

    def broken(url, dest, **kw):
        raise RuntimeError("no network")

    monkeypatch.setattr(models_mod, "download_file", broken)
    m.allow("demo")
    assert wait_for(lambda: m.state("demo") == "error")
    assert "no network" in m.listing()[0]["error"]
    monkeypatch.setattr(models_mod, "download_file", lambda url, dest, **kw: dest.write_bytes(b"ok!"))
    m.allow("demo")
    assert wait_for(lambda: m.state("demo") == "present") and m.listing()[0]["error"] is None


def test_declining_stops_the_asking_until_the_user_changes_their_mind(folder, downloads) -> None:
    m = manager()
    with pytest.raises(ModelNeeded):
        m.downloader("demo")(SPEC.url, folder / SPEC.file)
    m.decline("demo")
    assert m.state("demo") == "declined"
    with pytest.raises(ModelNeeded) as err:
        m.downloader("demo")(SPEC.url, folder / SPEC.file)
    assert err.value.declined and m.state("demo") == "declined"  # does not turn into "needed" again
    m.allow("demo")
    assert wait_for(lambda: m.state("demo") == "present")


def test_allow_all_is_the_unattended_consent(folder, downloads, monkeypatch) -> None:
    monkeypatch.setenv("TARGETCAM_ALLOW_DOWNLOADS", "1")
    m = manager()
    m.downloader("demo")(SPEC.url, folder / SPEC.file)
    assert (folder / SPEC.file).exists() and downloads.calls == [SPEC.url]


def test_unknown_models_are_refused() -> None:
    m = manager()
    with pytest.raises(KeyError):
        m.allow("nope")
    with pytest.raises(KeyError):
        m.decline("nope")


def test_the_real_detectors_are_registered_with_what_the_user_needs_to_know() -> None:
    import app.emotion  # noqa: F401
    import app.objects  # noqa: F401

    by_key = {m["key"]: m for m in models_mod.models.listing()}
    assert {"yunet", "emotion", "objects"} <= set(by_key)
    for m in by_key.values():
        assert m["url"].startswith("https://") and m["source"].startswith("https://") and m["size_mb"] > 0 and m["purpose"]


def test_the_face_detector_asks_instead_of_downloading(folder, downloads) -> None:
    models_mod.models._wanted.discard("yunet")
    models_mod.models._declined.discard("yunet")
    models_mod.models._allowed.discard("yunet")
    with pytest.raises(ModelNeeded):
        FaceDetector().detect(np.zeros((120, 160, 3), np.uint8), {"face"})
    assert downloads.calls == [] and models_mod.models.state("yunet") == "needed"
    models_mod.models._wanted.discard("yunet")


def test_the_api_lists_asks_downloads_and_declines(folder, downloads, monkeypatch) -> None:
    m = manager()
    monkeypatch.setattr("app.main.models", m)
    thermal = CaptureService(camera_factory=FakeThermal)
    robo = RobocopService(camera_factory=StaticOrangeWebcam, scanner=FakeScanner([]))
    with TestClient(create_app(thermal, robo)) as c:
        listing = c.get("/api/models").json()
        assert listing[0]["key"] == "demo" and listing[0]["state"] == "absent" and listing[0]["folder"] == str(folder)
        assert c.post("/api/models/demo/decline").json()[0]["state"] == "declined"
        c.post("/api/models/demo/download")
        assert wait_for(lambda: c.get("/api/models").json()[0]["state"] == "present")
        assert c.post("/api/models/nope/download").status_code == 404
        assert c.post("/api/models/nope/decline").status_code == 404


def test_a_scan_that_needs_a_model_answers_409(folder, monkeypatch) -> None:
    thermal = CaptureService(camera_factory=FakeThermal)
    spec = SPEC
    robo = RobocopService(camera_factory=StaticOrangeWebcam, scanner=FakeScanner(error=ModelNeeded(spec)))
    with TestClient(create_app(thermal, robo)) as c:
        c.post("/api/robocop/camera", json={"index": 0})
        assert wait_for(lambda: robo.latest() is not None)
        r = c.post("/api/robocop/scan", json={"words": "face"})
        assert r.status_code == 409 and "Demo model" in r.json()["detail"]
