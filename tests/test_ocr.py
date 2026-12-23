import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402
from ocr import OCRReader  # noqa: E402
from ocr.layout import reading_order  # noqa: E402

SENTENCE = "The train leaves at 9:45 from platform 7.\nPlease bring your ticket and a warm coat."


def page(text, bg="white", fg="black"):
    img = Image.new("RGB", (900, 200), bg)
    ImageDraw.Draw(img).text((30, 40), text, fill=fg, font=ImageFont.load_default(34), spacing=16)
    return img


@pytest.fixture(scope="module")
def reader():
    return OCRReader()


def similarity(a, b):
    from difflib import SequenceMatcher
    return SequenceMatcher(None, " ".join(a.split()), " ".join(b.split())).ratio()


@pytest.mark.parametrize("bg,fg", [("white", "black"), ("#102030", "#f0f0f0")])
def test_reads_whole_sentences(reader, bg, fg):
    assert similarity(reader.read(page(SENTENCE, bg, fg)).text, SENTENCE) > 0.95


def test_blank_image_gives_no_text(reader):
    assert reader.read(np.full((300, 400), 255, np.uint8)).text == ""


def test_columns_are_read_one_after_the_other():
    left = [[0, y, 300, y + 20] for y in (0, 30, 60, 90)]
    right = [[360, y, 700, y + 20] for y in (0, 30, 60, 90)]
    order = [b for row in reading_order(right + left) for b in row]
    assert order == left + right


def test_web_app():
    client = app.test_client()
    assert client.get("/").status_code == 200
    buf = io.BytesIO()
    page(SENTENCE).save(buf, "PNG")
    buf.seek(0)
    data = client.post("/read", data={"image": (buf, "a.png")}).get_json()
    assert similarity(data["text"], SENTENCE) > 0.95
    bad = client.post("/read", data={"image": (io.BytesIO(b"not an image"), "a.png")})
    assert bad.status_code == 400 and "error" in bad.get_json()
