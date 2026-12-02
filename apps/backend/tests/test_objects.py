"""The fixed-list object detector (YOLOX). The network is faked: these tests check the word list, the letterboxing and
the decoding of YOLOX's output grid, not the quality of the real model (see the skipped test at the end)."""
import cv2
import numpy as np
import pytest

from app.ai import MODELS_DIR
from app.objects import (
    INPUT_SIZE, OBJECT_CLASSES, OBJECT_WORDS, YOLOX_FILE, ObjectDetector, decode, object_word, preprocess,
)


def test_words_synonyms_and_the_pen_that_is_not_there() -> None:
    assert object_word("cup") == "cup" and object_word("mug") == "cup" and object_word("monitor") == "tv"
    assert object_word("pen") is None and object_word("pencil") is None and object_word("giraffe") is None
    assert "cup" in OBJECT_WORDS and "pen" not in OBJECT_WORDS
    assert len(set(OBJECT_CLASSES.values())) == len(OBJECT_CLASSES) and all(0 <= v < 80 for v in OBJECT_CLASSES.values())


def test_letterbox_puts_the_picture_in_the_corner_with_grey_padding() -> None:
    frame = np.full((480, 640, 3), 200, np.uint8)
    blob, ratio = preprocess(frame)
    assert blob.shape == (1, 3, INPUT_SIZE, INPUT_SIZE) and blob.dtype == np.float32
    assert ratio == pytest.approx(1.0)
    assert blob[0, 0, 10, 10] == 200 and blob[0, 0, 600, 10] == 114  # below the 480 rows: padding
    tall, r2 = preprocess(np.zeros((1280, 640, 3), np.uint8))
    assert r2 == pytest.approx(0.5) and tall[0, 0, 10, 400] == 114  # right of the 320 columns


def yolox_row(cx: float, cy: float, w: float, h: float, cls: int, score: float, stride: int, cell: int) -> tuple[int, np.ndarray]:
    """A raw model row: the offset is relative to the grid cell, the size is a log of the stride."""
    n = INPUT_SIZE // stride
    gx, gy = cell % n, cell // n
    row = np.zeros(85, np.float32)
    row[0], row[1] = cx / stride - gx, cy / stride - gy
    row[2], row[3] = np.log(w / stride), np.log(h / stride)
    row[4] = 1.0
    row[5 + cls] = score
    offset = {8: 0, 16: 80 * 80, 32: 80 * 80 + 40 * 40}[stride]
    return offset + cell, row


def output_with(*rows) -> np.ndarray:
    out = np.zeros((1, 8400, 85), np.float32)
    for index, row in rows:
        out[0, index] = row
    return out


def test_decoding_finds_the_box_in_the_pictures_own_pixels() -> None:
    # a cup (class 41) centred at (200, 120) in the 640x640 input, 80 x 60, found on the stride-16 grid
    n = 640 // 16
    cell = (120 // 16) * n + 200 // 16
    out = output_with(yolox_row(200, 120, 80, 60, 41, 0.8, 16, cell))
    found = decode(out, ratio=0.5, class_ids={41: "mug"})  # the picture was shrunk by half: coordinates double
    assert len(found) == 1 and found[0].label == "mug" and found[0].score == pytest.approx(0.8, abs=1e-3)
    assert found[0].x == pytest.approx((200 - 40) / 0.5, abs=0.01) and found[0].w == pytest.approx(160, abs=0.01)
    assert found[0].y == pytest.approx((120 - 30) / 0.5, abs=0.01) and found[0].h == pytest.approx(120, abs=0.01)


def test_decoding_ignores_other_classes_and_weak_scores_and_merges_duplicates() -> None:
    n = 640 // 8
    c1 = (100 // 8) * n + 100 // 8
    c2 = c1 + 1  # the neighbouring cell sees the same cup
    out = output_with(
        yolox_row(100, 100, 40, 40, 41, 0.9, 8, c1),
        yolox_row(104, 100, 40, 40, 41, 0.7, 8, c2),
        yolox_row(400, 400, 50, 50, 0, 0.9, 8, (400 // 8) * n + 400 // 8),  # a person: not asked for
        yolox_row(300, 300, 50, 50, 41, 0.02, 8, (300 // 8) * n + 300 // 8),  # too weak
    )
    found = decode(out, 1.0, {41: "cup"})
    assert [d.label for d in found] == ["cup"] and found[0].score == pytest.approx(0.9, abs=1e-3)
    both = decode(out, 1.0, {41: "cup", 0: "person"})
    assert sorted(d.label for d in both) == ["cup", "person"]


class FakeNet:
    def __init__(self, output):
        self.output, self.input = output, None

    def setInput(self, blob):
        self.input = blob

    def forward(self):
        return self.output


def test_the_detector_downloads_once_and_only_when_a_listed_word_is_asked(tmp_path) -> None:
    cell = (120 // 16) * 40 + 200 // 16
    net = FakeNet(output_with(yolox_row(200, 120, 80, 60, 41, 0.8, 16, cell)))
    downloads = []

    def fake_download(url, dest):
        downloads.append((url, dest))
        dest.write_bytes(b"onnx")

    loaded = []
    det = ObjectDetector(model_dir=tmp_path, downloader=fake_download, net_factory=lambda p: loaded.append(p) or net)
    frame = np.zeros((640, 640, 3), np.uint8)
    assert det.detect(frame, ["pen", "giraffe"]) == [] and downloads == []  # nothing to look for: nothing downloaded
    found = det.detect(frame, ["cup"])
    assert [d.label for d in found] == ["cup"] and len(downloads) == 1 and downloads[0][1] == tmp_path / YOLOX_FILE
    det.detect(frame, ["cup"])
    assert len(downloads) == 1 and len(loaded) == 1
    assert net.input.shape == (1, 3, 640, 640)


def test_an_existing_model_file_is_not_downloaded_again(tmp_path) -> None:
    (tmp_path / YOLOX_FILE).write_bytes(b"onnx")
    net = FakeNet(output_with())

    def boom(url, dest):
        raise AssertionError("must not download")

    ObjectDetector(model_dir=tmp_path, downloader=boom, net_factory=lambda p: net).detect(np.zeros((48, 64, 3), np.uint8), ["cup"])


@pytest.mark.skipif(not (MODELS_DIR / YOLOX_FILE).exists(), reason="the YOLOX model has not been downloaded")
def test_the_real_model_runs_on_a_blank_picture() -> None:
    found = ObjectDetector().detect(np.full((480, 640, 3), 128, np.uint8), ["person", "cup"])
    assert isinstance(found, list)
