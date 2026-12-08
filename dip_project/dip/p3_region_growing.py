"""
PROJECT 3 - Seed-based region growing to segment a fruit from its background

Algorithm (classical region growing, breadth-first):
    1. Pre-process: Gaussian smoothing (noise suppression) and colour-space conversion.
    2. Seed: a pixel (x, y) inside the fruit; its reference value = mean of a small window around it.
    3. Similarity criterion: a neighbour is accepted if its distance to the reference is <= tolerance
         intensity : |gray - ref|
         rgb       : Euclidean distance in RGB
         lab       : weighted CIELAB distance  sqrt((wL*dL)^2 + da^2 + db^2)   (wL < 1 reduces the effect
                     of shading, so the lit and shadowed sides of a fruit stay in one region)
       reference = "seed"    -> compare with the seed value (fixed)
                   "running" -> compare with the running mean of the region (adaptive; can drift / leak)
    4. Grow through 4- or 8-connected neighbours until no neighbour qualifies.
    5. Report the segmented area as the foreground pixel count.
"""
from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import datasets as D
from .utils import encode, f

TOLS = [3, 6, 9, 12, 16, 20, 25, 30, 34, 38, 46, 56, 70, 90]
CRITERIA = {"lab": "Colour (Lab distance)", "intensity": "Intensity (gray level)"}


# ------------------------------------------------------------------ loading
def image_names():
    return [p.stem for p in D.list_images("fruits")]


@lru_cache(maxsize=12)
def load(name):
    path = D.find_image("fruits", name)
    bgr = D.read_bgr(path)
    if max(bgr.shape[:2]) > 640:
        s = 640 / max(bgr.shape[:2])
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gt = None
    gp = path.with_name(path.stem + "_gt.png")
    if gp.exists():                                           # label map (0 = background, >0 = fruit id)
        gt = cv2.resize(cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE), (bgr.shape[1], bgr.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
    return bgr, gt


def default_seed(bgr, gt):
    h, w = bgr.shape[:2]
    if gt is None:
        return w // 2, h // 2
    first = gt[gt > 0].min()
    dt = cv2.distanceTransform((gt == first).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dt), dt.shape)
    return int(x), int(y)


def reference_mask(gt, seed):
    """ground truth of the fruit that the seed lies on (or union of all fruits if seed is outside)"""
    if gt is None:
        return None
    lab = gt[seed[1], seed[0]]
    return (gt == lab) if lab > 0 else (gt > 0)


# ------------------------------------------------------------------ feature images
def features(bgr, criterion, blur, wl=0.4):
    sm = cv2.GaussianBlur(bgr, (0, 0), blur) if blur > 0 else bgr
    if criterion == "intensity":
        return cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None], np.ones(1, np.float32)
    if criterion == "rgb":
        return sm.astype(np.float32), np.ones(3, np.float32)
    lab = cv2.cvtColor(sm.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)     # L 0..100, a/b ~ -100..100
    return lab, np.array([wl, 1, 1], np.float32)


def seed_value(feat, seed, win=7):
    x, y = seed
    r = win // 2
    patch = feat[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, feat.shape[2])
    return np.median(patch, axis=0)


# ------------------------------------------------------------------ region growing
def grow_bfs(feat, weights, seed, tol, connectivity=8, reference="seed"):
    """
    True region growing: pixels are visited from the seed outwards with a queue.
    reference="running" updates the region mean after every accepted pixel (adaptive criterion).
    """
    h, w, c = feat.shape
    ref = seed_value(feat, seed)
    region = np.zeros((h, w), np.uint8)
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        nbrs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    wt = weights.astype(np.float32)
    flat = feat * wt                                            # weighted feature space
    refw = ref * wt
    tol2 = float(tol) ** 2

    if reference == "seed":                                      # fast path: compare with a fixed reference
        ok = (((flat - refw) ** 2).sum(-1) <= tol2).astype(np.uint8).tolist()
        reg = [[0] * w for _ in range(h)]
        dq = deque([(seed[1], seed[0])])
        reg[seed[1]][seed[0]] = 1
        while dq:
            y, x = dq.popleft()
            for dy, dx in nbrs:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and not reg[yy][xx] and ok[yy][xx]:
                    reg[yy][xx] = 1
                    dq.append((yy, xx))
        return np.array(reg, np.uint8)

    mean = refw.astype(np.float64).copy()                        # adaptive: running mean of the region
    n = 1
    dq = deque([(seed[1], seed[0])])
    region[seed[1], seed[0]] = 1
    fl = flat.astype(np.float64)
    while dq:
        y, x = dq.popleft()
        for dy, dx in nbrs:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and not region[yy, xx]:
                v = fl[yy, xx]
                if np.dot(v - mean, v - mean) <= tol2:
                    region[yy, xx] = 1
                    dq.append((yy, xx))
                    n += 1
                    mean += (v - mean) / n
    return region


def grow_fast(feat, weights, seed, tol, connectivity=8):
    """Vectorised equivalent of grow_bfs(reference='seed'): threshold map + connected component of the seed.
    Used for the parameter sweeps (identical result, ~50x faster)."""
    d2 = (((feat - seed_value(feat, seed)) * weights) ** 2).sum(-1)
    lab, _ = ndi.label(d2 <= tol * tol, structure=np.ones((3, 3)) if connectivity == 8 else None)
    return (lab == lab[seed[1], seed[0]]).astype(np.uint8) if lab[seed[1], seed[0]] > 0 else np.zeros_like(lab, np.uint8)


# ------------------------------------------------------------------ evaluation
def compare(mask, ref):
    if ref is None:
        return None
    m, r = mask > 0, ref > 0
    tp, fp, fn = int((m & r).sum()), int((m & ~r).sum()), int((~m & r).sum())
    return dict(iou=f(tp / max(tp + fp + fn, 1)), dice=f(2 * tp / max(2 * tp + fp + fn, 1)),
                precision=f(tp / max(tp + fp, 1)), recall=f(tp / max(tp + fn, 1)),
                gt_area=int(r.sum()), area_error=f((int(m.sum()) - int(r.sum())) / max(int(r.sum()), 1) * 100, 2))


def region_props(mask):
    return dict(area=int(np.count_nonzero(mask)))


# ------------------------------------------------------------------ drawing helpers
def mark_seed(img, seed):
    out = img.copy()
    cv2.circle(out, seed, 9, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(out, seed, 9, (36, 211, 238), 2, cv2.LINE_AA)
    cv2.drawMarker(out, seed, (36, 211, 238), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    return out


def cutout(bgr, mask):
    bg = (bgr * 0.18).astype(np.uint8)
    out = np.where(mask[..., None] > 0, bgr, bg)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (36, 211, 238), 2, cv2.LINE_AA)
    return out


def error_map(mask, ref):
    """TP = green, FP (over-segmentation) = red, FN (missed) = blue"""
    out = np.full(mask.shape + (3,), 24, np.uint8)
    m, r = mask > 0, ref > 0
    out[m & r] = (153, 211, 52)
    out[m & ~r] = (113, 113, 248)
    out[~m & r] = (250, 165, 96)
    return out


# ------------------------------------------------------------------ public API
def run(name, criterion="lab", tol=34.0, blur=1.5, connectivity=8, reference="seed", wl=0.3,
        fx=None, fy=None):
    bgr, gt = load(name)
    h, w = bgr.shape[:2]
    seed = default_seed(bgr, gt) if fx is None else (int(np.clip(fx * w, 0, w - 1)), int(np.clip(fy * h, 0, h - 1)))
    feat, wt = features(bgr, criterion, blur, wl)
    raw = grow_bfs(feat, wt, seed, tol, connectivity, reference)
    mask = raw
    ref = reference_mask(gt, seed)
    pre = cv2.GaussianBlur(bgr, (0, 0), blur) if blur > 0 else bgr
    images = dict(original=encode(mark_seed(bgr, seed), ext=".jpg"), preprocessed=encode(mark_seed(pre, seed), ext=".jpg"),
                  segmented=encode(cutout(bgr, mask), ext=".jpg"))
    if ref is not None:
        images["error"] = encode(error_map(mask, ref))
    return dict(images=images, props=region_props(mask), compare=compare(mask, ref),
                seed=dict(x=seed[0], y=seed[1], fx=seed[0] / w, fy=seed[1] / h),
                size=[w, h])


@lru_cache(maxsize=64)
def experiments(name, criterion="lab", tol=34.0, blur=1.5, wl=0.3, connectivity=8):
    bgr, gt = load(name)
    if gt is None:
        return dict(available=False)
    seed = default_seed(bgr, gt)
    ref = reference_mask(gt, seed)
    tols = TOLS

    # (a) tolerance sweep for the three criteria
    crit_rows = []
    for crit, label in CRITERIA.items():
        feat, wt = features(bgr, crit, blur, wl)
        ious, areas = [], []
        for t in tols:
            m = grow_fast(feat, wt, seed, t, connectivity)
            ious.append(compare(m, ref)["iou"])
            areas.append(int(m.sum()))
        b = int(np.argmax(ious))
        crit_rows.append(dict(criterion=label, best_tol=tols[b], best_iou=ious[b], area_at_best=areas[b]))

    # (b) seed position experiment
    dt = cv2.distanceTransform(ref.astype(np.uint8), cv2.DIST_L2, 5)
    gray = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 2), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_in = np.where(ref, gray, np.nan)
    pos = {
        "Centre of fruit": np.unravel_index(np.argmax(dt), dt.shape),
        "Brightest spot (highlight)": np.unravel_index(np.nanargmax(g_in), g_in.shape),
        "Darkest spot (shadow side)": np.unravel_index(np.nanargmin(g_in), g_in.shape),
        "Near the edge (6 px inside)": np.unravel_index(np.argmin(np.where(ref & (dt >= 6), np.abs(dt - 6), 1e9)), dt.shape),
        "Background (wrong seed)": np.unravel_index(np.argmax(cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 5)), dt.shape),
    }
    feat, wt = features(bgr, criterion, blur, wl)
    seed_rows = []
    marked = bgr.copy()
    for i, (lab_, (y, x)) in enumerate(pos.items()):
        m = grow_fast(feat, wt, (int(x), int(y)), tol, connectivity)
        c = compare(m, ref)
        seed_rows.append(dict(seed=lab_, xy=[int(x), int(y)], iou=c["iou"], area=int(m.sum())))
        cv2.circle(marked, (int(x), int(y)), 7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.circle(marked, (int(x), int(y)), 7, (36, 211, 238), -1, cv2.LINE_AA)
        cv2.putText(marked, str(i + 1), (int(x) + 9, int(y) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(marked, str(i + 1), (int(x) + 9, int(y) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    return dict(available=True, criteria=crit_rows, seeds=seed_rows, seed_map=encode(marked, ext=".jpg"),
                gt_area=int(ref.sum()))


def summary(criterion="lab", tol=34.0, blur=1.5, wl=0.3, connectivity=8):
    """Summarize segmentation area and reference metrics for each test image."""
    rows = []
    for nm in image_names():
        bgr, gt = load(nm)
        seed = default_seed(bgr, gt)
        ft, wt = features(bgr, criterion, blur, wl)
        m = grow_fast(ft, wt, seed, tol, connectivity)
        ref = reference_mask(gt, seed)
        rows.append(dict(image=nm, thumb=encode(cutout(bgr, m), max_w=150, ext=".jpg"), area=int(m.sum()),
                         compare=compare(m, ref)))
    return rows
