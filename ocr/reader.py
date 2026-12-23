"""Image in, text out."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from . import layout
from .model import greedy_decode, load_model, make_batch, prepare_line, steps_for_width

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "crnn_lines.pth"


@dataclass
class Line:
    text: str
    confidence: float
    box: list  # x0, y0, x1, y1 on the straightened image


@dataclass
class Result:
    text: str = ""  # lines joined into sentences and paragraphs
    lines: list = field(default_factory=list)

    @property
    def confidence(self):
        n = sum(len(l.text) for l in self.lines)
        return sum(l.confidence * len(l.text) for l in self.lines) / n if n else 0.0


def load_gray(image):
    """Accepts a path, file object, PIL image or numpy array; honours phone photo rotation."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    elif not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    gray = np.asarray(image.convert("L"))
    side = max(gray.shape)
    if side > 3000:
        gray = cv2.resize(gray, None, fx=3000 / side, fy=3000 / side, interpolation=cv2.INTER_AREA)
    elif side < 1000:
        f = min(3.0, 1000 / side)
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    # a margin, so text touching the edge is still found
    return cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_REPLICATE)


class OCRReader:
    def __init__(self, weights=WEIGHTS, device=None, min_confidence=0.55):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(weights, self.device)
        self.min_confidence = min_confidence

    @torch.inference_mode()
    def read_crops(self, crops, batch_size=16):
        """Read a list of grey single-line crops. Returns [(text, confidence)]."""
        images = [prepare_line(c) for c in crops]
        order = sorted(range(len(images)), key=lambda i: images[i].shape[1])
        out = [None] * len(images)
        for k in range(0, len(order), batch_size):
            ids = order[k:k + batch_size]
            logits = self.model(make_batch([images[i] for i in ids]).to(self.device)).cpu()
            steps = [steps_for_width(images[i].shape[1]) for i in ids]
            for i, r in zip(ids, greedy_decode(logits, steps)):
                out[i] = r
        return out

    def read(self, image):
        gray = load_gray(image)
        mask = layout.text_mask(gray)
        angle = layout.skew_angle(mask)
        if abs(angle) > 0.2:
            gray = layout.rotate(gray, angle)
            mask = layout.text_mask(gray)
        rows = layout.reading_order(layout.find_lines(mask))
        boxes = [(r, b) for r, row in enumerate(rows) for b in row]
        crops = []
        for _, (x0, y0, x1, y1) in boxes:
            p = max(1, int(0.08 * (y1 - y0)))
            crops.append(gray[max(0, y0 - p):y1 + p, max(0, x0 - p):x1 + p])
        found = []
        for (r, b), (text, conf) in zip(boxes, self.read_crops(crops)):
            text = " ".join(text.split())
            # one to three characters on their own are often icons, so ask for more certainty
            if text and conf >= (0.85 if len(text) < 4 else self.min_confidence):
                found.append((r, Line(text, conf, b)))
        return Result(join_lines(found), [l for _, l in found])


def join_lines(found):
    """Join wrapped lines back into sentences; start a new paragraph at real breaks."""
    rows = {}
    for r, line in found:
        rows.setdefault(r, []).append(line)
    rows = [(" ".join(l.text for l in ls), min(l.box[0] for l in ls), min(l.box[1] for l in ls),
             max(l.box[2] for l in ls), max(l.box[3] for l in ls), len(ls)) for ls in rows.values()]
    text, prev = "", None
    for row in rows:
        words, x0, y0, x1, y1, parts = row
        if prev is None:
            text = words
        else:
            _, px0, py0, px1, py1, pparts = prev
            h = max(1, min(y1 - y0, py1 - py0))
            first_word = len(words.split()[0]) * 0.5 * (y1 - y0)
            same = (-0.6 * h < y0 - py1 < 1.1 * h
                    and max(y1 - y0, py1 - py0) < 1.7 * h
                    and parts == pparts == 1
                    and px1 + first_word > x1 - 3 * h  # the last line was full
                    and x0 - px0 < 1.2 * h)
            continues = y0 < py0 and re.search(r"[a-z,;-]$", text) and words[0].islower()  # next column
            mid_sentence = -0.6 * h < y0 - py1 < 1.1 * h and words[0].islower() and text[-1] not in ".!?:"
            if same or continues or mid_sentence:
                if re.search(r"[a-z]-$", text) and words[0].islower():
                    text = text[:-1] + words
                else:
                    text += " " + words
            else:
                text += "\n" + words
        prev = row
    return text
