"""The CRNN from the original notebook, extended from 6-character codes to full text lines.

The layers are unchanged, so the original weights can be used as a starting point.
What changed: the character set (space, lowercase, punctuation) and the input width,
which now follows the length of the line instead of being squashed to 128 px.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn

IMG_H = 32
MIN_W, MAX_W = 32, 2400
CHARS = "".join(chr(c) for c in range(32, 127)) + "₹€£"
NUM_CLASSES = len(CHARS) + 1  # index 0 is the CTC blank
char2idx = {c: i + 1 for i, c in enumerate(CHARS)}


class CRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden=256):
        super().__init__()

        def conv(i, o, k=3, p=1):
            return [nn.Conv2d(i, o, k, padding=p), nn.BatchNorm2d(o), nn.ReLU()]

        self.cnn = nn.Sequential(
            *conv(1, 64), nn.MaxPool2d(2, 2),
            *conv(64, 128), nn.MaxPool2d(2, 2),
            *conv(128, 256),
            *conv(256, 256), nn.MaxPool2d((2, 1), (2, 1)),
            *conv(256, 512), nn.MaxPool2d((2, 1), (2, 1)),
            *conv(512, 512, 2, 0),
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x):
        x = self.cnn(x).squeeze(2).permute(0, 2, 1)
        x, _ = self.rnn(x)
        return self.fc(x).permute(1, 0, 2)  # time, batch, classes


def steps_for_width(w):
    """Number of output time steps the network produces for an image of width w."""
    return w // 4 - 1


def prepare_line(gray):
    """Turn a grey line crop into a 32 px high float image: dark text (-1) on light (+1).

    Training and inference both go through this function, so they always match.
    """
    h, w = gray.shape
    new_w = int(np.clip(round(w * IMG_H / h), MIN_W, MAX_W))
    interp = cv2.INTER_AREA if h > IMG_H else cv2.INTER_CUBIC
    x = cv2.resize(gray, (new_w, IMG_H), interpolation=interp).astype(np.float32)
    background = np.median(x)
    low, high = np.percentile(x, (1, 99))
    if high - background > background - low:  # light text on a dark background
        x, background, low = 255 - x, 255 - background, 255 - high
    x = (x - low) / max(background - low, 12.0)
    return np.clip(x, 0, 1) * 2 - 1


def make_batch(images):
    width = max(im.shape[1] for im in images)
    width += -width % 4
    batch = np.ones((len(images), 1, IMG_H, width), np.float32)
    for i, im in enumerate(images):
        batch[i, 0, :, :im.shape[1]] = im
    return torch.from_numpy(batch)


def greedy_decode(logits, steps):
    """CTC greedy decoding. Returns (text, confidence) for every line in the batch."""
    probs, ids = logits.softmax(2).max(2)
    out = []
    for b, n in enumerate(steps):
        chars, conf, prev = [], [], 0
        for i, p in zip(ids[:n, b].tolist(), probs[:n, b].tolist()):
            if i and i != prev:
                chars.append(CHARS[i - 1])
                conf.append(p)
            prev = i
        out.append(("".join(chars), float(np.mean(conf)) if conf else 0.0))
    return out


def load_model(path, device="cpu"):
    model = CRNN()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(device).eval()
