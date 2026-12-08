"""
PROJECT 2 - Morphological closing to repair broken character strokes in scanned documents

    closing(A, B) = erosion( dilation(A, B), B )

Dilation first grows the strokes so that gaps narrower than the structuring element (SE) B are bridged;
the following erosion shrinks the outer boundary back, so the strokes keep (approximately) their
original thickness while the bridges stay.  Gaps wider than B, and the spaces between letters, are
not touched as long as B is small enough.

Pipeline:  colour scan -> grayscale -> light Gaussian blur -> threshold (Otsu / adaptive)
           -> (optional) simulated stroke damage -> closing with fixed elliptical SE (3x3, 5x5, 7x7) -> compare.
"""
from functools import lru_cache

import cv2
import numpy as np

from . import datasets as D
from .utils import encode, f

SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
FIXED_SHAPE = "ellipse"
SIZES = [3, 5, 7]
FRAGMENT_AREA = 30          # connected components smaller than this (pixels) are counted as stroke fragments


# ------------------------------------------------------------------ loading / preprocessing
def image_names():
    return [p.stem for p in D.list_images("documents")]


@lru_cache(maxsize=12)
def load(name):
    path = D.find_image("documents", name)
    bgr = D.read_bgr(path)
    w = bgr.shape[1]
    if w < 800 or w > 1400:                                    # work at a scan resolution of ~1000-1400 px width
        s = 1000 / w
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    clean = None
    cp = path.with_name(path.stem + "_clean.png")
    if cp.exists():
        clean = cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
        clean = cv2.resize(clean, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), clean


def binarize(gray, method="adaptive"):
    """text = 255 (foreground), paper = 0"""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if method == "otsu":
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 14)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)       # remove isolated specks
    keep = np.zeros(n, np.uint8)
    keep[1:] = (st[1:, cv2.CC_STAT_AREA] >= 4) * 255
    return keep[lab]


def damage(bw, amount, seed=7):
    """Simulate worn ink / low-resolution scanning: cut thin gaps (1-2 px wide) across the strokes."""
    if amount <= 0:
        return bw
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(bw)
    n_cuts = int(len(ys) / 70 * amount / 100)
    out = bw.copy()
    for i in rng.choice(len(ys), size=min(n_cuts, len(ys)), replace=False):
        a = rng.uniform(0, np.pi)
        L = rng.uniform(2.5, 5)
        p0 = (int(xs[i] - L * np.cos(a)), int(ys[i] - L * np.sin(a)))
        p1 = (int(xs[i] + L * np.cos(a)), int(ys[i] + L * np.sin(a)))
        cv2.line(out, p0, p1, 0, int(rng.choice([1, 1, 2])))
    return out


def structuring_element(shape, size):
    return cv2.getStructuringElement(SHAPES[shape], (size, size))


def closing(bw, shape, size):
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, structuring_element(shape, size))


# ------------------------------------------------------------------ measures
def stats(bw, clean=None, bw0=None, bw_damaged=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = int((hier[0][:, 3] >= 0).sum()) if hier is not None else 0
    s = dict(fg=int((bw > 0).sum()), comps=int(n - 1), fragments=int((areas < FRAGMENT_AREA).sum()),
             holes=holes, mean_area=f(areas.mean() if len(areas) else 0, 1))
    if clean is not None:                       # precision / recall with a 1-pixel boundary tolerance
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fgm, cm = bw > 0, clean > 0
        p = (fgm & (cv2.dilate(clean, k) > 0)).sum() / max(fgm.sum(), 1)
        r = (cm & (cv2.dilate(bw, k) > 0)).sum() / max(cm.sum(), 1)
        s.update(precision=f(p), recall=f(r), f1=f(2 * p * r / max(p + r, 1e-9)))
    if bw0 is not None and bw_damaged is not None:      # share of the artificially cut pixels that were restored
        cut = (bw0 > 0) & (bw_damaged == 0)
        s["repair_rate"] = f(((bw > 0) & cut).sum() / cut.sum()) if cut.sum() else None
    return s


def show(bw):                       # black text on white paper
    return 255 - bw


# ------------------------------------------------------------------ public API
def run(name, size=3, method="adaptive", dmg=40):
    bgr, gray, clean = load(name)
    bw0 = binarize(gray, method)
    bw = damage(bw0, dmg)
    out = closing(bw, FIXED_SHAPE, size)
    before, after = stats(bw, clean, bw0, bw), stats(out, clean, bw0, bw)

    sweep = []
    for sz in SIZES:
        r = closing(bw, FIXED_SHAPE, sz)
        sweep.append(dict(size=sz, **stats(r, clean, bw0, bw)))
    return dict(
        images=dict(original=encode(bgr, max_w=1100, ext=".jpg"), gray=encode(gray, max_w=1100, ext=".jpg"),
                    binary=encode(show(bw), max_w=1100), closed=encode(show(out), max_w=1100),
                    se=encode(cv2.resize(structuring_element(FIXED_SHAPE, size) * 255, None, fx=14, fy=14,
                                         interpolation=cv2.INTER_NEAREST))),
        before=before, after=after, has_clean=clean is not None,
        se=structuring_element(FIXED_SHAPE, size).tolist(), sweep=sweep,
        n_damage=int(((bw0 > 0) & (bw == 0)).sum()), size=[int(gray.shape[1]), int(gray.shape[0])])


def summary(size=3, method="adaptive", dmg=40):
    rows = []
    for nm in image_names():
        bgr, gray, clean = load(nm)
        bw0 = binarize(gray, method)
        bw = damage(bw0, dmg)
        out = closing(bw, FIXED_SHAPE, size)
        rows.append(dict(image=nm, thumb=encode(bgr, max_w=120, ext=".jpg"), before=stats(bw, clean),
                         after=stats(out, clean, bw0, bw)))
    return rows
