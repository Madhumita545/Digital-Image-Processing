"""
PROJECT 4 - Object recognition with geometric moments and Hu moment invariants

  raw moments        m_pq  = sum_x sum_y x^p y^q I(x, y)         -> area m00, centroid (m10/m00, m01/m00)
  central moments    mu_pq = sum (x - xc)^p (y - yc)^q I(x, y)   -> invariant to TRANSLATION
  normalised         eta_pq = mu_pq / mu00^(1 + (p+q)/2)          -> + invariant to SCALE
  Hu invariants      h1 ... h7 (polynomials of eta_pq)            -> + invariant to ROTATION
                     (h7 changes sign under reflection)

Pipeline: colour photo -> grayscale -> Gaussian blur -> Otsu threshold -> morphological opening/closing ->
          largest connected component (binary object mask) -> moments -> descriptor vector ->
          classifier (minimum-distance-to-class-mean or k-NN on z-scored descriptors).
"""
from functools import lru_cache

import cv2
import numpy as np

from . import datasets as D
from .utils import PALETTE as C, SERIES, encode, f, fig_b64, legend, make_fig

CLASSES = D.OBJECT_CLASSES
RAW_KEYS = ["m00", "m10", "m01", "m20", "m11", "m02", "m30", "m21", "m12", "m03"]
CEN_KEYS = ["mu20", "mu11", "mu02", "mu30", "mu21", "mu12", "mu03"]
ETA_KEYS = ["nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"]
FAMILIES = {"Raw moments": "raw", "Central moments": "central", "Normalised central": "eta", "Hu invariants": "hu"}


# ------------------------------------------------------------------ segmentation
def segment(bgr):
    """
    returns gray, contrast map, binary threshold result, cleaned object mask, Otsu threshold
    contrast map = grayscale image of the colour distance (CIELAB) between every pixel and the background colour
    (median of the image border) -> works even when object and background have the same gray level.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    border = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3),
                             lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
    dist = np.sqrt(((lab - np.median(border, 0)) ** 2).sum(-1))
    contrast = np.clip(dist / max(np.percentile(dist, 99.5), 1e-6) * 255, 0, 255).astype(np.uint8)
    t, bw = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k3)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k5)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    if n > 1:                                                   # keep only the largest object
        clean = ((lab_ == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) * 255).astype(np.uint8)
    return gray, contrast, bw, clean, float(t)


# ------------------------------------------------------------------ descriptors
def moments_of(mask):
    m = cv2.moments(mask, binaryImage=True)
    hu = cv2.HuMoments(m).ravel()
    return m, hu


def slog(v):                       # signed log for quantities spanning many orders of magnitude
    v = np.asarray(v, np.float64)
    return np.sign(v) * np.log10(1 + np.abs(v))


def hu_log(hu):                    # standard Hu log transform  -sign(h) * log10|h|
    hu = np.asarray(hu, np.float64)
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)


def descriptor(mask, family, nhu=7):
    m, hu = moments_of(mask)
    if family == "raw":
        return slog([m[k] for k in RAW_KEYS])
    if family == "central":
        return slog([m[k] for k in CEN_KEYS])
    if family == "eta":
        return np.array([m[k] for k in ETA_KEYS]) * 100
    return hu_log(hu)[:nhu]


# ------------------------------------------------------------------ dataset
@lru_cache(maxsize=1)
def dataset():
    """loads every image in data/objects/<class>/ ; the first N_TRAIN of each class are the training set"""
    items = []
    for ci, cls in enumerate(CLASSES):
        files = sorted((D.DATA / "objects" / cls).glob("*.*"))
        for i, p in enumerate(files):
            if p.suffix.lower() not in D.EXT:
                continue
            bgr = D.read_bgr(p)
            mask = segment(bgr)[3]
            items.append(dict(cls=cls, label=ci, idx=i, path=p.name, bgr=bgr, mask=mask, split="train" if i < D.N_TRAIN else "test"))
    return items


def split(items, which):
    return [it for it in items if it["split"] == which]


# ------------------------------------------------------------------ classifier
class Classifier:
    def __init__(self, method="mindist", k=3):
        self.method, self.k = method, k

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.Z, self.y = (X - self.mu) / self.sd, np.asarray(y)
        self.means = np.array([self.Z[self.y == c].mean(0) for c in range(len(CLASSES))])
        return self

    def predict(self, X):
        Z = (X - self.mu) / self.sd
        if self.method == "mindist":
            d = ((Z[:, None, :] - self.means[None]) ** 2).sum(-1)
            return d.argmin(1)
        d = ((Z[:, None, :] - self.Z[None]) ** 2).sum(-1)
        idx = np.argsort(d, 1)[:, :self.k]
        return np.array([np.bincount(self.y[r], minlength=len(CLASSES)).argmax() for r in idx])


def confusion(y, p):
    M = np.zeros((len(CLASSES), len(CLASSES)), int)
    for a, b in zip(y, p):
        M[a, b] += 1
    return M


def class_metrics(M):
    rows = []
    for i, c in enumerate(CLASSES):
        tp = M[i, i]
        pr, rc = tp / max(M[:, i].sum(), 1), tp / max(M[i].sum(), 1)
        rows.append(dict(cls=c, precision=f(pr), recall=f(rc), support=int(M[i].sum())))
    return rows


# ------------------------------------------------------------------ drawing
def object_panel(bgr, mask, size=256):
    """Draw the segmented object contour on the original photo."""
    out = bgr.copy()
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (36, 211, 238), 2, cv2.LINE_AA)
    return out




# ------------------------------------------------------------------ public API
def class_names():
    return list(CLASSES)


def inspect(cls, idx):
    items = dataset()
    it = next(i for i in items if i["cls"] == cls and i["idx"] == idx)
    gray, contrast, bw, mask, t = segment(it["bgr"])
    m, hu = moments_of(mask)
    lh = hu_log(hu)
    return dict(
        images=dict(original=encode(it["bgr"], ext=".jpg"), gray=encode(gray), contrast=encode(contrast), threshold=encode(bw), mask=encode(mask),
                    features=encode(object_panel(it["bgr"], mask), ext=".jpg")),
        otsu=round(t, 1),
        raw={k: f(m[k], 2) for k in ["m00", "m10", "m01", "m20", "m11", "m02"]},
        centroid=[f(m["m10"] / m["m00"], 1), f(m["m01"] / m["m00"], 1)],
        central={k: f(m[k], 1) for k in ["mu20", "mu11", "mu02", "mu30", "mu21", "mu12", "mu03"]},
        normalised={k: f(m[k], 6) for k in ["nu20", "nu11", "nu02", "nu30", "nu21", "nu12", "nu03"]},
        hu=[float(f"{v:.6e}") for v in hu], hu_log=[f(v, 4) for v in lh],
        area=int(m["m00"]))


@lru_cache(maxsize=1)
def descriptors_view():
    items = dataset()
    table = []
    for cls in CLASSES:
        H = np.array([descriptor(it["mask"], "hu") for it in items if it["cls"] == cls])
        mu, sd = H.mean(0), H.std(0)
        table.append(dict(cls=cls, mean=[f(v, 3) for v in mu], std=[f(v, 3) for v in sd]))
    return dict(table=table)


def _xy(items, family, nhu):
    return np.array([descriptor(it["mask"], family, nhu) for it in items]), np.array([it["label"] for it in items])


@lru_cache(maxsize=64)
def classify(method="mindist", k=3, nhu=5):
    items = dataset()
    tr, te = split(items, "train"), split(items, "test")
    Xtr, ytr = _xy(tr, "hu", nhu)
    Xte, yte = _xy(te, "hu", nhu)
    clf = Classifier(method, k).fit(Xtr, ytr)
    p_tr, p_te = clf.predict(Xtr), clf.predict(Xte)
    M = confusion(yte, p_te)

    acc = float((p_te == yte).mean())
    return dict(accuracy=f(acc), error=f(1 - acc),
                per_class=class_metrics(M),
                macro_precision=f(np.mean([r["precision"] for r in class_metrics(M)])),
                macro_recall=f(np.mean([r["recall"] for r in class_metrics(M)])))


# ------------------------------------------------------------------ invariance study
POSES = {
    "Reference": dict(rot=0, scale=1.0, dx=0, dy=0),
    "Translated": dict(rot=0, scale=1.0, dx=35, dy=25),
    "Rotated 45 deg": dict(rot=45, scale=1.0, dx=0, dy=0),
    "Scaled x0.7": dict(rot=0, scale=0.7, dx=0, dy=0),
    "Rotate+scale+shift": dict(rot=60, scale=0.8, dx=-25, dy=20),
}
STUDY = [("m00 (area)", "m00", "raw"), ("m10", "m10", "raw"), ("mu20", "mu20", "central"),
         ("eta20", "nu20", "eta"), ("Hu h1", 0, "hu"), ("Hu h2", 1, "hu")]


@lru_cache(maxsize=32)
def invariance(cls="leaf", seed=3):
    ci = CLASSES.index(cls)
    tiles, vals = [], {k: [] for k, _, _ in STUDY}
    for name, pose in POSES.items():
        img, _ = D.render_object(cls, 1000 * ci + seed, pose)
        mask = segment(img)[3]
        m, hu = moments_of(mask)
        for lab, key, fam in STUDY:
            vals[lab].append(float(m[key]) if fam != "hu" else float(hu[key]))
        tiles.append(encode(object_panel(img, mask), max_w=170, ext=".jpg"))
    rows = []
    for lab, key, fam in STUDY:
        v = np.array(vals[lab])
        base = v[0]
        rel = np.abs(v[1:] - base) / (abs(base) + 1e-30) * 100
        rows.append(dict(name=lab, family=fam, values=[float(f"{x:.4e}") for x in v], rel=[f(x, 1) for x in rel],
                         max_rel=f(rel.max(), 1)))
    return dict(poses=list(POSES), tiles=tiles, rows=rows, cls=cls)


@lru_cache(maxsize=16)
def robustness(method="mindist", k=3, nhu=5, n_train=8, n_test=8):
    """Train on canonical-pose objects only, then test with translated / rotated / scaled / all-transformed objects."""
    canon = dict(rot=0, scale=1.0, dx=0, dy=0)
    rng = np.random.default_rng(5)
    tests = {
        "No transform": lambda: canon,
        "Translation": lambda: dict(rot=0, scale=1.0, dx=rng.uniform(-30, 30), dy=rng.uniform(-30, 30)),
        "Rotation": lambda: dict(rot=rng.uniform(0, 360), scale=1.0, dx=0, dy=0),
        "Scaling": lambda: dict(rot=0, scale=rng.uniform(0.6, 1.4), dx=0, dy=0),
        "All combined": lambda: dict(rot=rng.uniform(0, 360), scale=rng.uniform(0.6, 1.3), dx=rng.uniform(-25, 25), dy=rng.uniform(-25, 25)),
    }

    def make(n, pose_fn, offset):
        out = []
        for ci, cls in enumerate(CLASSES):
            for j in range(n):
                img, _ = D.render_object(cls, 50000 + 1000 * ci + offset + j, pose_fn())
                out.append((segment(img)[3], ci))
        return out

    train = make(n_train, lambda: canon, 0)
    ytr = np.array([c for _, c in train])
    acc = {fam: {} for fam in FAMILIES}
    for ti, (tname, fn) in enumerate(tests.items()):
        test = make(n_test, fn, 100 * (ti + 1))
        yte = np.array([c for _, c in test])
        for flabel, fam in FAMILIES.items():
            Xtr = np.array([descriptor(m, fam, nhu) for m, _ in train])
            Xte = np.array([descriptor(m, fam, nhu) for m, _ in test])
            acc[flabel][tname] = f((Classifier(method, k).fit(Xtr, ytr).predict(Xte) == yte).mean())
    fig, ax = make_fig(10.5, 3.6)
    names, w = list(tests), 0.2
    for i, (flabel, d) in enumerate(acc.items()):
        ax.bar(np.arange(len(names)) + (i - 1.5) * w, [d[n] * 100 for n in names], w, color=SERIES[i], label=flabel)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_ylabel("accuracy %"); ax.set_ylim(0, 112)
    ax.set_title("Recognition accuracy when objects are transformed (training set = canonical pose only)", color=C["text"], fontsize=10)
    legend(ax, ncol=4, loc="upper right")
    return dict(figure=fig_b64(fig), acc=acc, tests=names, families=list(FAMILIES))
