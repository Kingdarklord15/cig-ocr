"""Synthetic training data: sentences drawn in many fonts, then damaged like real photos."""
import glob
import random
import re
import string
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ocr.model import CHARS, prepare_line  # noqa: E402

FIX = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\t": " "})
SKIP = re.compile(r"math|symbol|emoji|dingbat|cjk|gothic|mincho|braille|webding|wingding|icon|"
                  r"music|caps|unicase|porson|barcode|blackletter|fraktur|chancery|sample", re.I)
# These families are never trained on, so test scores show how unseen fonts are handled.
TEST_FAMILIES = re.compile(r"roboto|lora|caladea|poppins|comicrelief|liberationmono|gelasio", re.I)


def find_fonts():
    """System fonts that contain every basic ASCII character: [(path, index, extra_chars)]."""
    listing = subprocess.run(["fc-list", ":", "file"], capture_output=True, text=True).stdout
    fonts = []
    for path in sorted({l.split(": ")[0].rstrip(":") for l in listing.splitlines()}):
        if SKIP.search(path) or not path.lower().endswith((".ttf", ".otf", ".ttc")):
            continue
        try:
            f = TTCollection(path).fonts[0] if path.endswith(".ttc") else TTFont(path, lazy=True)
            cmap = f.getBestCmap()
            if all(ord(c) in cmap for c in CHARS[:95]):
                fonts.append((path, "".join(c for c in CHARS[95:] if ord(c) in cmap)))
        except Exception:
            continue
    return fonts


def load_sentences(folder):
    """Plain text paragraphs from the NLTK corpora (Brown is stored as word/tag)."""
    out = []
    for path in sorted(glob.glob(f"{folder}/**/*", recursive=True)):
        p = Path(path)
        if not p.is_file() or p.suffix in (".zip", ".csv") or p.name.upper().startswith(("README", "CATS", "CONTENTS")):
            continue
        text = p.read_text("utf-8", errors="ignore").translate(FIX)
        if "brown" in path:
            text = re.sub(r"(\S+)/\S+", r"\1", text)
            text = re.sub(r" ([.,;:?!)])", r"\1", text).replace("`` ", '"').replace(" ''", '"')
            text = re.sub(r"([;?!])\1", r"\1", text).replace("( ", "(")
        for para in re.split(r"\n\s*\n", text):
            para = " ".join("".join(c for c in para if c in CHARS or c == "\n").split())
            if len(para) > 25:
                out.append(para)
    return out


class TextSource:
    def __init__(self, sentences, rng):
        self.s, self.r = sentences, rng

    def _numbers(self):
        r = self.r
        word = lambda: r.choice(self.s).split()[0].strip(string.punctuation).lower() or "a"  # noqa: E731
        return r.choice([
            lambda: f"{r.choice('₹€£$')}{r.randint(1, 99999):,}.{r.randint(0, 99):02d}",
            lambda: f"{r.randint(1, 31):02d}/{r.randint(1, 12):02d}/{r.randint(1950, 2035)}",
            lambda: f"{r.randint(1, 12)}:{r.randint(0, 59):02d} {r.choice(['AM', 'PM', 'am', 'pm'])}",
            lambda: f"+{r.randint(1, 99)} {r.randint(10000, 99999)} {r.randint(10000, 99999)}",
            lambda: f"{word()}.{word()}{r.randint(0, 99)}@{word()}.{r.choice(['com', 'in', 'org', 'ac.in'])}",
            lambda: f"https://www.{word()}.{r.choice(['com', 'org', 'in'])}/{word()}?id={r.randint(1, 999)}",
            lambda: f"{r.randint(1, 100)}% {r.choice(['off', 'of', 'more', 'less'])}",
            lambda: "".join(r.choices(string.ascii_uppercase + string.digits, k=r.randint(4, 10))),
            lambda: f"{word().title()} #{r.randint(1, 999)}: {r.randint(1, 50)} x {r.randint(1, 900)} = {r.randint(1, 9999)}",
            lambda: "".join(r.choices(CHARS[1:95], k=r.randint(3, 12))),
            lambda: f"{word()}_{word()}({word()}[{r.randint(0, 9)}]) {r.choice(['+=', '==', '<', '>', '&&', '|', '~', '^'])} {{{word()}}}",
        ])()

    def line(self):
        r, target = self.r, self.r.randint(4, 58)
        if r.random() < 0.18:
            text = self._numbers()
            while len(text) < target and r.random() < 0.6:
                text += " " + self._numbers()
            return text[:62].strip()
        words = r.choice(self.s).split()
        start = 0 if r.random() < 0.3 else r.randrange(len(words))
        text = ""
        for w in words[start:]:
            if text and len(text) + len(w) > target:
                break
            text = f"{text} {w}".strip()
        text = text[:64]
        roll = r.random()
        return text.upper() if roll < 0.10 else text.title() if roll < 0.16 else text


def render(text, font_path, rng, hard=1.0):
    """Draw one line and return a grey uint8 crop, shaped like the line finder's crops."""
    r = rng
    size = r.randint(18, 60)
    font = ImageFont.truetype(font_path, size)
    left, top, right, bottom = font.getbbox(text)
    m = size
    canvas = Image.new("L", (right - left + 2 * m, bottom - top + 2 * m), 0)
    draw = ImageDraw.Draw(canvas)
    draw.text((m - left, m - top), text, font=font, fill=255)
    if r.random() < 0.15:  # parts of the lines above and below
        other = text[::-1]
        gap = int(size * r.uniform(0.12, 0.4))
        x = r.randint(-size, size)
        if r.random() < 0.5:
            draw.text((x, m + (bottom - top) + gap), other, font=font, fill=255, anchor="lt")
        else:
            draw.text((x, m - gap), other, font=font, fill=255, anchor="lb")
    mask = np.asarray(canvas)
    h, w = mask.shape
    # small rotation, shear and stretch
    ang = np.deg2rad(r.gauss(0, 0.5 * hard) if w > 12 * h else r.gauss(0, 1.2 * hard))
    shear, sx = r.gauss(0, 0.07 * hard), r.uniform(0.85, 1.18)
    c, s = np.cos(ang), np.sin(ang)
    A = np.array([[c * sx, -s + shear, 0], [s * sx, c, 0]], np.float32)
    A[:, 2] = np.array([w * sx / 2, h / 2]) - A[:, :2] @ np.array([w / 2, h / 2])
    out_w = int(w * sx)
    mask = cv2.warpAffine(mask, A, (out_w, h), flags=cv2.INTER_LINEAR)
    pad = lambda: int(size * r.uniform(0.0, 0.22))  # noqa: E731
    core = m - int(abs(s) * w * 0.35)
    x0, x1 = max(0, int(m * sx) - pad() - int(abs(shear) * size)), out_w - int(m * sx) + pad() + int(abs(shear) * size)
    mask = mask[max(0, core - pad()):h - max(0, core - pad()), x0:x1]
    h, w = mask.shape

    if r.random() < 0.12:
        k = np.ones((2, 2), np.uint8)
        mask = cv2.dilate(mask, k) if r.random() < 0.6 or size < 34 else cv2.erode(mask, k)
    a = mask.astype(np.float32) / 255
    bg, contrast = r.uniform(150, 255), r.uniform(60, 235)
    fg = max(0.0, bg - contrast)
    if r.random() < 0.2:
        bg, fg = 255 - bg, 255 - fg
    base = np.full((h, w), bg, np.float32)
    if r.random() < 0.4 * hard:  # uneven light or a shadow
        ramp = np.linspace(r.uniform(-35, 35), r.uniform(-35, 35), w, dtype=np.float32)[None]
        base = base + ramp
        fg = fg + ramp * 0.5
    img = base * (1 - a) + fg * a
    if r.random() < 0.35 * hard:  # low resolution
        f = r.uniform(max(0.3, 13 / h), 1.0)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (w, h))
    if r.random() < 0.4 * hard:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 0.035 * h + 0.3))
    if r.random() < 0.5 * hard:
        noise = np.empty((h, w), np.float32)
        cv2.randn(noise, 0, r.uniform(2, 16))
        img = img + noise
    img = np.clip(img, 0, 255).astype(np.uint8)
    if r.random() < 0.3 * hard:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, r.randint(25, 85)])[1], 0)
    return img


class Generator:
    def __init__(self, corpus, held_out=False, seed=0):
        """Every 10th paragraph and the TEST_FAMILIES fonts are kept back for testing."""
        self.fonts = [f for f in find_fonts() if bool(TEST_FAMILIES.search(Path(f[0]).name)) == held_out]
        text = [t for i, t in enumerate(load_sentences(corpus)) if (i % 10 == 0) == held_out]
        self.rng = random.Random(seed)
        cv2.setRNGSeed(seed)
        self.text = TextSource(text, self.rng)

    def sample(self, hard=1.0):
        path, extra = self.rng.choice(self.fonts)
        text = self.text.line()
        text = "".join(c for c in text if c in CHARS[:95] or c in extra).strip()
        if len(text) < 2:
            return self.sample(hard)
        return render(text, path, self.rng, hard), text

    def training_line(self):
        img, text = self.sample()
        return prepare_line(img), text
