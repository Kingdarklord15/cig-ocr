"""Find the lines of text on a page and put them in reading order (plain OpenCV)."""
import cv2
import numpy as np


def text_mask(gray):
    """Pixels that stand out from their surroundings, for dark-on-light and light-on-dark text."""
    h, w = gray.shape
    f = min(1.0, 500 / max(h, w))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    k = max(15, int(max(small.shape) / 9)) | 1
    background = cv2.resize(cv2.medianBlur(small, min(k, 255)), (w, h))
    diff = cv2.absdiff(cv2.GaussianBlur(gray, (3, 3), 0), background)
    otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (diff > max(14, otsu * 0.85)).astype(np.uint8)


def skew_angle(mask, limit=12.0):
    """Angle in degrees that makes the rows of text most level."""
    f = min(1.0, 900 / max(mask.shape))
    m = cv2.resize(mask * 255, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(m > 90)
    if len(ys) < 50:
        return 0.0
    if len(ys) > 40000:
        pick = np.random.default_rng(0).choice(len(ys), 40000, replace=False)
        ys, xs = ys[pick], xs[pick]

    def score(a):
        t = np.deg2rad(a)
        rows = np.bincount((ys * np.cos(t) - xs * np.sin(t) + 2 * max(m.shape)).astype(int))
        return float((np.diff(rows.astype(float)) ** 2).sum())

    best = max(np.arange(-limit, limit + 0.1, 1.0), key=score)
    best = max(np.arange(best - 1, best + 1.01, 0.1), key=score)
    return float(best) if score(best) > 1.08 * score(0.0) else 0.0


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(h * s + w * c), int(h * c + w * s)
    M[:, 2] += [(W - w) / 2, (H - h) / 2]
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def find_lines(mask):
    """Group connected shapes into lines. Returns boxes [x0, y0, x1, y1]."""
    H, W = mask.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    c = stats[1:]
    if not len(c):
        return []
    w, h, area = c[:, 2], c[:, 3], c[:, 4]
    ok = (area >= 6) & (h < 0.5 * H) & ~((w > 12 * h) & (h < 12)) & ~((h > 12 * w) & (h > 0.08 * H)) \
        & ~((w > 0.5 * W) & (h > 0.12 * H))
    c = c[ok]
    if not len(c):
        return []
    boxes = np.column_stack([c[:, 0], c[:, 1], c[:, 0] + c[:, 2], c[:, 1] + c[:, 3]]).astype(int)
    heights = boxes[:, 3] - boxes[:, 1]
    tall = heights[heights >= 6]
    if not len(tall):
        return []
    typical = float(np.median(tall))
    is_main = heights >= max(5, 0.45 * typical)
    main, small = boxes[is_main], boxes[~is_main]
    main = main[np.argsort(main[:, 0])]
    n = len(main)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    x0, y0, x1, y1 = main.T
    hh = y1 - y0
    for i in range(n):  # link neighbours that sit on the same row
        reach = 1.7 * np.maximum(hh[i], hh[i + 1:])
        gap = x0[i + 1:] - x1[i]
        overlap = np.minimum(y1[i], y1[i + 1:]) - np.maximum(y0[i], y0[i + 1:])
        low, high = np.minimum(hh[i], hh[i + 1:]), np.maximum(hh[i], hh[i + 1:])
        for j in np.nonzero((gap < reach) & (overlap > 0.5 * low) & (high < 3.2 * low))[0]:
            parent[root(i + 1 + j)] = root(i)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    # a lone short shape is usually a comma or bullet, not a line of its own
    loose = [g[0] for g in groups.values() if len(g) == 1 and hh[g[0]] < 0.8 * typical]
    if len(loose) < len(groups):
        small = np.vstack([small, main[loose]])
        groups = {k: g for k, g in groups.items() if len(g) > 1 or g[0] not in loose}
    lines = [[x0[g].min(), y0[g].min(), x1[g].max(), y1[g].max()] for g in groups.values()]

    merged = True
    while merged:  # join pieces of a line that overlap each other
        merged = False
        lines.sort(key=lambda b: b[0])
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                ov = min(a[3], b[3]) - max(a[1], b[1])
                lo = min(a[3] - a[1], b[3] - b[1])
                if ov > 0.6 * lo and b[0] - a[2] < 0.3 * max(a[3] - a[1], b[3] - b[1]) \
                        and max(a[3] - a[1], b[3] - b[1]) < 3.2 * lo:
                    lines[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del lines[j]
                    merged = True
                    break
            if merged:
                break
    if len(lines) and len(small):  # give dots, commas and quotes back to their line
        L = np.array(lines, float)
        lh = L[:, 3] - L[:, 1]
        for s in small:
            cx, cy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
            dx = np.maximum(np.maximum(L[:, 0] - cx, cx - L[:, 2]), 0)
            dy = np.maximum(np.maximum(L[:, 1] - cy, cy - L[:, 3]), 0)
            near = (dx < 0.8 * lh) & (dy < 0.3 * lh)
            if near.any():
                k = np.argmin(np.where(near, dx + 2 * dy, np.inf))
                b = lines[k]
                lines[k] = [min(b[0], s[0]), min(b[1], s[1]), max(b[2], s[2]), max(b[3], s[3])]
    return [list(map(int, b)) for b in lines if b[2] - b[0] >= 0.5 * (b[3] - b[1])]


def _gaps(lo, hi):
    """Empty stretches between intervals: [(size, position)]."""
    out, end = [], None
    for a, b in sorted(zip(lo, hi)):
        if end is not None and a > end:
            out.append((a - end, (a + end) / 2))
        end = b if end is None else max(end, b)
    return out


def _is_table(left, right, h):
    """Rows that line up with short entries on one side (receipts, forms) are read across."""
    a, b = sorted((left, right), key=len)
    centres = np.array([(q[1] + q[3]) / 2 for q in b])
    aligned = np.mean([np.abs(centres - (q[1] + q[3]) / 2).min() < 0.35 * h for q in a])
    return aligned > 0.8 and min(np.median([q[2] - q[0] for q in s]) for s in (left, right)) < 9 * h


def reading_order(boxes):
    """Recursive cut into blocks: columns first, then rows. Returns a list of rows of boxes."""
    if len(boxes) <= 1:
        return [boxes] if boxes else []
    B = np.array(boxes)
    h = float(np.median(B[:, 3] - B[:, 1]))
    for size, x in sorted(_gaps(B[:, 0], B[:, 2]), reverse=True):
        left, right = [b for b in boxes if b[2] <= x], [b for b in boxes if b[0] >= x]
        if size > 0.8 * h and min(len(left), len(right)) >= 3 and not _is_table(left, right, h):
            return reading_order(left) + reading_order(right)
    # overlap of a few pixels between tightly set rows should not stop a cut
    trim = 0.2 * (B[:, 3] - B[:, 1])
    gaps = _gaps(B[:, 1] + trim, B[:, 3] - trim)
    if gaps:
        y = max(gaps)[1]
        return reading_order([b for b in boxes if (b[1] + b[3]) / 2 < y]) + \
            reading_order([b for b in boxes if (b[1] + b[3]) / 2 >= y])
    return [sorted(boxes)]
