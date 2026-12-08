"""
Test-image management.

  data/natural/    real photographs (bundled with scikit-image)          -> Project 1
  data/documents/  real scans (scikit-image) + realistic synthetic scans  -> Project 2
  data/fruits/     photo-style fruit images + ground-truth label masks    -> Project 3
  data/objects/    5 object categories x 14 images                        -> Project 4

The program works with ANY image you drop into those folders (.jpg/.png/...).
For fruits you may add `<name>_gt.png` (white = fruit) to enable the accuracy comparison,
for documents `<name>_clean.png` (white = clean text) enables the gap-repair F1 score.

No internet is required: fruits, documents and objects are rendered procedurally with
shading, specular highlights, textured backgrounds, soft shadows, sensor noise and JPEG
artefacts so that they behave like real photographs / scans.
"""
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"      # DejaVu fonts ship with matplotlib

OBJECT_CLASSES = ["orange", "banana", "leaf", "key", "starfish"]
N_PER_CLASS = 14           # images per class on disk
N_TRAIN = 8                # first 8 -> training set, remaining 6 -> test set


# --------------------------------------------------------------------------- file helpers
def list_images(folder):
    d = DATA / folder
    if not d.exists():
        return []
    files = [p for p in d.rglob("*") if p.suffix.lower() in EXT
             and not p.stem.endswith(("_gt", "_clean"))]
    return sorted(files)


def find_image(folder, name):
    for p in list_images(folder):
        if p.stem == name:
            return p
    raise FileNotFoundError(f"{name} not found in data/{folder}")


def read_bgr(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return img


def read_gray(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


# --------------------------------------------------------------------------- procedural textures
def smooth_noise(h, w, cell, rng):
    gh, gw = max(2, h // cell + 2), max(2, w // cell + 2)
    g = rng.random((gh, gw)).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def fbm(h, w, rng, cells=(96, 48, 24, 12, 6), decay=0.55):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for c in cells:
        out += amp * smooth_noise(h, w, c, rng)
        tot += amp
        amp *= decay
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-9)


def lerp(a, b, t):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return a + (b - a) * t[..., None]


def make_background(h, w, kind, rng):
    """Returns float32 RGB background (0..255)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "wood":
        n = fbm(h, w, rng, cells=(160, 50, 18))
        t = 0.5 + 0.5 * np.sin(y * 0.22 + 7 * n + 1.2 * np.sin(x * 0.004))
        t = 0.65 * t + 0.35 * fbm(h, w, rng, cells=(5, 3))
        bg = lerp((92, 58, 30), (170, 118, 66), t)
    elif kind == "white":
        n = fbm(h, w, rng, cells=(200, 80))
        bg = lerp((226, 228, 232), (246, 246, 244), n)
    elif kind == "slate":
        n = fbm(h, w, rng, cells=(120, 40, 10))
        bg = lerp((58, 70, 86), (92, 105, 120), n)
    elif kind == "green":
        n = fbm(h, w, rng, cells=(90, 45, 22))
        bg = lerp((26, 70, 32), (92, 150, 66), n)
        bg = cv2.GaussianBlur(bg, (0, 0), 6)
    elif kind == "cloth":
        n = fbm(h, w, rng, cells=(150, 40))
        weave = 0.5 + 0.5 * np.sin(x * 1.5) * np.sin(y * 1.5)
        bg = lerp((205, 188, 158), (232, 218, 190), 0.6 * n + 0.4 * weave)
    else:  # paper
        n = fbm(h, w, rng, cells=(100, 30, 8))
        bg = lerp((214, 206, 190), (240, 234, 220), n)
    return bg.astype(np.float32)


def finish_photo(rgb, rng, noise=3.0, blur=0.7):
    """camera-like finishing: slight defocus, sensor noise -> BGR uint8"""
    img = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), blur) if blur > 0 else rgb.astype(np.float32)
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- 1. natural photographs
def build_natural():
    from skimage import data
    out = DATA / "natural"
    out.mkdir(parents=True, exist_ok=True)
    items = {
        "astronaut": data.astronaut(), "coffee_cup": data.coffee(), "cat": data.chelsea(),
        "rocket": data.rocket(), "cameraman": data.camera(),
        "histology": data.immunohistochemistry(),
    }
    for name, im in items.items():
        if im.ndim == 2:
            im = np.stack([im] * 3, -1)
        bgr = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2BGR)
        if max(bgr.shape[:2]) > 560:
            s = 560 / max(bgr.shape[:2])
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])


# --------------------------------------------------------------------------- 2. scanned documents
def _font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), size)


DOC_STYLES = {
    "memo_serif": dict(font="DejaVuSerif.ttf", bold="DejaVuSerif-Bold.ttf", size=23, paper=(236, 228, 208), seed=11),
    "report_sans": dict(font="DejaVuSans.ttf", bold="DejaVuSans-Bold.ttf", size=22, paper=(244, 244, 240), seed=12),
    "typewriter": dict(font="DejaVuSansMono.ttf", bold="DejaVuSansMono-Bold.ttf", size=23, paper=(228, 220, 196), seed=13),
    "newsprint": dict(font="DejaVuSerif.ttf", bold="DejaVuSerif-Bold.ttf", size=21, paper=(214, 208, 190), seed=14),
    "receipt": dict(font="DejaVuSansMono.ttf", bold="DejaVuSansMono-Bold.ttf", size=22, paper=(248, 247, 242), seed=15),
}
DOC_TEXT = {
    "memo_serif": ("MEMORANDUM", [
        "To: All students of the Digital Image Processing course",
        "From: Department of Electronics and Communication",
        "Subject: Submission of the mini project and viva schedule", "",
        "Morphological operators such as dilation, erosion, opening and closing are",
        "widely used to clean binary images. Closing fills small holes and joins",
        "narrow breaks that appear when a document is scanned at low resolution or",
        "printed with a worn ribbon. Please submit the project report together with",
        "the source code, the test images and a short note on the structuring",
        "elements you experimented with before the end of the month. Late",
        "submissions will not be evaluated for the internal assessment."]),
    "report_sans": ("Quarterly Inspection Report", [
        "Section 4.2  Optical character recognition accuracy", "",
        "Characters with broken strokes lower recognition rates because a single",
        "letter is split into several connected components. Reading 1250 pages gave",
        "an error rate of 7.4% before repair and 2.9% after morphological closing.",
        "The remaining errors were caused by merged letters when the structuring",
        "element was larger than the gap between neighbouring characters.", "",
        "Table 3: pages 0120 - 0187, total 68 pages, defects 342, repaired 311."]),
    "typewriter": ("INVOICE NO. 004721", [
        "Customer: R. Krishnan & Sons, Bengaluru 560001",
        "Date: 14 March 1998        Terms: net 30 days", "",
        "Item                         Qty      Rate      Amount",
        "Copper wire 2.5 sq.mm         40     182.50     7300.00",
        "Switch board 6 module         12     245.00     2940.00",
        "Insulation tape               60      18.75     1125.00",
        "Cable ties (pack of 100)      25      62.40     1560.00", "",
        "Total payable                                  12925.00"]),
    "receipt": ("CITY BOOK DEPOT", [
        "12, MG Road, Bengaluru     GSTIN 29AABCU9603R1ZM", "",
        "Bill no: 55731            Date: 02/09/2026   18:42",
        "--------------------------------------------------",
        "Digital Image Processing, 4th ed.      1   1450.00",
        "Python for Data Analysis               1    899.00",
        "Graph sheets (pack of 5)               2     60.00",
        "Pencil HB                             10     50.00",
        "--------------------------------------------------",
        "TOTAL                                       2459.00",
        "Thank you, visit again!"]),
    "newsprint": ("THE DAILY SCAN", [
        "Researchers develop faster method to restore old newspapers",
        "Archivists have long struggled with faded print where thin strokes of",
        "letters disappear after decades of storage. A new pipeline first converts",
        "each page to a binary image, then applies a morphological closing with a",
        "carefully chosen structuring element so that the hairline gaps inside the",
        "characters are bridged without gluing neighbouring letters together.",
        "The team reports that searchable text improved noticeably on a test set",
        "of nineteenth century pages digitised by the national library."]),
}


def build_document(name, style):
    rng = np.random.default_rng(style["seed"])
    W, H = 1100, 760
    alpha_img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(alpha_img)
    title, lines = DOC_TEXT[name]
    ft, fb, = _font(style["font"], style["size"]), _font(style["bold"], style["size"] + 9)
    y = 52
    d.text((60, y), title, font=fb, fill=255)
    y += style["size"] + 40
    for ln in lines:
        d.text((60, y), ln, font=ft, fill=255)
        y += int(style["size"] * 1.55)
    if name == "newsprint":                         # ruled lines like a newspaper
        d.line([(60, 100), (W - 60, 100)], fill=255, width=2)
    clean = np.asarray(alpha_img, np.float32) / 255.0

    # faded toner: thin dropout gaps inside the strokes, plus slow density variations
    pix = fbm(H, W, rng, cells=(4, 3, 2), decay=0.8)
    thr = np.quantile(pix, 0.07)
    keep = np.clip((pix - thr) / 0.05, 0, 1)
    density = 0.78 + 0.22 * fbm(H, W, rng, cells=(160, 60))
    ink = clean * keep * density

    paper = lerp(np.array(style["paper"]) * 0.97, np.array(style["paper"]) * 1.03,
                 fbm(H, W, rng, cells=(120, 30, 6)))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vign = 1 - 0.10 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    paper *= vign[..., None]
    rgb = paper * (1 - ink[..., None]) + np.array((28, 28, 34), np.float32) * ink[..., None]

    # slightly skewed scan
    ang = rng.uniform(-0.9, 0.9)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    rgb = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    clean_r = cv2.warpAffine(clean, M, (W, H), flags=cv2.INTER_LINEAR)
    out = finish_photo(rgb, rng, noise=4.0, blur=0.8)
    return out, ((clean_r > 0.5) * 255).astype(np.uint8)


def build_documents():
    from skimage import data
    out = DATA / "documents"
    out.mkdir(parents=True, exist_ok=True)
    for nm, im in (("scan_page", data.page()),):
        cv2.imwrite(str(out / f"{nm}.png"), im)
    for name, style in DOC_STYLES.items():
        img, clean = build_document(name, style)
        cv2.imwrite(str(out / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(str(out / f"{name}_clean.png"), clean)


# --------------------------------------------------------------------------- 3. fruit photographs
FRUIT_SPECS = [
    # name, background, [(fruit kind, (cx, cy) fraction, radius fraction of height)], options
    ("apple_red_wood", "wood", [("apple_red", (0.50, 0.52), 0.27)], dict(bright=1.00, grad=0.15, noise=3, seed=1)),
    ("orange_white", "white", [("orange", (0.50, 0.50), 0.28)], dict(bright=1.00, grad=0.10, noise=3, seed=2)),
    ("apple_green_slate", "slate", [("apple_green", (0.48, 0.50), 0.27)], dict(bright=1.05, grad=0.20, noise=3, seed=3)),
    ("orange_cloth_dim", "cloth", [("orange", (0.52, 0.50), 0.26)], dict(bright=0.55, grad=0.25, noise=7, seed=4)),
    ("apples_touching_green", "green", [("apple_red", (0.36, 0.52), 0.20), ("apple_red", (0.64, 0.50), 0.21)],
     dict(bright=0.95, grad=0.10, noise=4, seed=5)),
    ("orange_uneven_light", "white", [("orange", (0.55, 0.50), 0.28)], dict(bright=1.10, grad=0.65, noise=4, seed=6)),
]


def _albedo(kind, h, w, rng):
    s = fbm(h, w, rng, cells=(40, 16, 8))
    fine = fbm(h, w, rng, cells=(4, 2), decay=0.9)
    if kind == "apple_red":
        mix = np.clip((s - 0.42) * 2.4, 0, 1)
        col = lerp((176, 26, 32), (214, 176, 58), mix) * (0.86 + 0.28 * s)[..., None]
    elif kind == "apple_green":
        mix = np.clip((s - 0.35) * 2.0, 0, 1)
        col = lerp((116, 164, 38), (196, 204, 84), mix)
        blush = np.clip((fbm(h, w, rng, cells=(70, 30)) - 0.65) * 3, 0, 1) * 0.35
        col = lerp(col, (190, 70, 40), blush)
    else:  # orange
        col = lerp((236, 124, 20), (252, 156, 42), s)
    col *= (0.96 + 0.08 * fine)[..., None]
    return col, fine


def render_fruit_scene(spec, size=(480, 360)):
    name, bg_kind, fruits, opt = spec
    W, H = size
    rng = np.random.default_rng(opt["seed"])
    bg = make_background(H, W, bg_kind, rng)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = bg.copy()
    label = np.zeros((H, W), np.uint8)
    L = np.array([-0.5, -0.6, 0.62], np.float32)
    L /= np.linalg.norm(L)
    Hh = L + np.array([0, 0, 1], np.float32)
    Hh /= np.linalg.norm(Hh)
    stems = []
    for i, (kind, (fx, fy), rf) in enumerate(fruits):
        cx, cy, R = fx * W, fy * H, rf * H
        dx, dy = xx - cx, yy - cy
        th, dist = np.arctan2(dy, dx), np.hypot(dx, dy)
        r = np.ones_like(th)
        for k in (2, 3, 5):
            r += rng.uniform(0.005, 0.018) * np.cos(k * th + rng.uniform(0, 6.28))
        if kind.startswith("apple"):
            r *= 1 - 0.07 * np.exp(-((th + np.pi / 2) / 0.45) ** 2)
        r *= R
        rho = dist / r
        inside = np.clip(1.0 - (rho - 0.985) / 0.03, 0, 1)         # anti-aliased coverage
        # soft contact shadow
        sh = np.exp(-(((xx - (cx + 0.10 * R)) / (1.05 * R)) ** 2 + ((yy - (cy + 0.95 * R)) / (0.26 * R)) ** 2))
        sh = cv2.GaussianBlur(sh, (0, 0), 0.12 * R)
        img *= (1 - 0.40 * sh)[..., None]
        # shading
        nx, ny = dx / r, dy / r
        nz = np.sqrt(np.clip(1 - np.minimum(rho, 0.999) ** 2, 0.02, 1))
        n = np.stack([nx, ny, nz], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        diff = np.clip(n @ L, 0, 1)
        albedo, fine = _albedo(kind, H, W, rng)
        shade = 0.30 + 0.70 * diff
        if kind == "orange":
            shade *= 0.90 + 0.22 * fine                               # dimpled peel
            shin, ks = 22, 0.28
        else:
            shin, ks = 55, 0.55
        spec = np.clip(n @ Hh, 0, 1) ** shin * ks
        col = albedo * shade[..., None] + 255 * spec[..., None]
        a = inside[..., None]
        img = img * (1 - a) + col * a
        # ground-truth label (later fruit overwrites earlier in overlaps)
        label[inside > 0.5] = i + 1
        if kind.startswith("apple"):
            stems.append(((int(cx), int(cy - 0.80 * R)), (int(cx + 0.06 * R), int(cy - 1.12 * R)), max(2, int(R / 22))))
    for p0, p1, t in stems:
        im8 = np.clip(img, 0, 255).astype(np.uint8).copy()
        cv2.line(im8, p0, p1, (92, 58, 34), t, cv2.LINE_AA)
        img = im8.astype(np.float32)
    # global lighting: brightness + illumination gradient
    g = 1 + opt["grad"] * ((xx / W) * 2 - 1)
    img = img * opt["bright"] * g[..., None]
    return finish_photo(img, rng, noise=opt["noise"], blur=0.7), label


def build_fruits():
    out = DATA / "fruits"
    out.mkdir(parents=True, exist_ok=True)
    for spec in FRUIT_SPECS:
        img, label = render_fruit_scene(spec)
        cv2.imwrite(str(out / f"{spec[0]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / f"{spec[0]}_gt.png"), label * 100)      # label map: 0 bg, 100 fruit1, 200 fruit2


# --------------------------------------------------------------------------- 4. objects dataset
def _poly(mask, pts, val=255):
    cv2.fillPoly(mask, [np.round(np.asarray(pts)).astype(np.int32)], val, cv2.LINE_AA)


def canonical_object(kind, rng, S=256):
    """Returns (mask uint8 0/255, texture float32 RGB) of an object centred on the canvas."""
    c = S // 2
    mask = np.zeros((S, S), np.uint8)
    tex = np.zeros((S, S, 3), np.float32)
    n = fbm(S, S, rng, cells=(30, 10, 4))
    fine = fbm(S, S, rng, cells=(3, 2), decay=0.9)
    th = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    if kind == "orange":
        R = 60 * rng.uniform(0.95, 1.05)
        r = R * (1 + 0.02 * np.cos(3 * th + rng.uniform(0, 6)) + 0.012 * np.cos(5 * th + rng.uniform(0, 6)))
        _poly(mask, np.c_[c + r * np.cos(th), c + r * np.sin(th)])
        tex[:] = lerp((236, 124, 22), (252, 156, 44), n) * (0.93 + 0.1 * fine)[..., None]
        cv2.circle(tex, (c, c - int(R * 0.80)), 4, (70, 100, 40), -1, cv2.LINE_AA)
    elif kind == "banana":
        Rb, span = 88 * rng.uniform(0.95, 1.08), rng.uniform(0.62, 0.70) * np.pi
        a0 = np.pi / 2 - span / 2
        s = np.linspace(0, 1, 90)
        ang = a0 + span * s
        cx, cy = c, c - Rb * 0.58
        T = 34 * rng.uniform(0.9, 1.12)
        t = 5 + T * np.sin(np.pi * s) ** 0.6
        px, py = cx + Rb * np.cos(ang), cy + Rb * np.sin(ang)
        nxv, nyv = np.cos(ang), np.sin(ang)
        outer = np.c_[px + nxv * t / 2, py + nyv * t / 2]
        inner = np.c_[px - nxv * t / 2, py - nyv * t / 2]
        _poly(mask, np.vstack([outer, inner[::-1]]))
        tex[:] = lerp((236, 202, 56), (248, 224, 96), n) * (0.95 + 0.08 * fine)[..., None]
        ridge = np.c_[px, py].astype(np.int32)
        cv2.polylines(tex, [ridge], False, (196, 160, 36), 2, cv2.LINE_AA)
        for e in (0, -1):
            cv2.circle(tex, (int(px[e]), int(py[e])), 6, (70, 48, 26), -1, cv2.LINE_AA)
    elif kind == "leaf":
        Ll, W = 82 * rng.uniform(0.95, 1.08), 38 * rng.uniform(0.9, 1.12)
        s = np.linspace(0, 1, 80)
        wd = W * np.sin(np.pi * s) ** 0.75 * (1.15 - 0.30 * s)
        bend = rng.uniform(-9, 9) * np.sin(np.pi * s)
        x = c - Ll + 2 * Ll * s
        up, lo = np.c_[x, c + bend - wd], np.c_[x, c + bend + wd]
        _poly(mask, np.vstack([up, lo[::-1]]))
        cv2.line(mask, (int(c - Ll), c), (int(c - Ll - 20), c + 6), 255, 4, cv2.LINE_AA)
        tex[:] = lerp((44, 120, 46), (104, 176, 62), n) * (0.94 + 0.1 * fine)[..., None]
        rib = np.c_[x, c + bend].astype(np.int32)
        cv2.polylines(tex, [rib], False, (156, 204, 104), 2, cv2.LINE_AA)
        for k in range(6, 74, 9):
            for sg in (-1, 1):
                p0 = (int(x[k]), int(c + bend[k]))
                p1 = (int(x[k] + 14), int(c + bend[k] + sg * wd[k] * 0.85))
                cv2.line(tex, p0, p1, (34, 96, 38), 1, cv2.LINE_AA)
        cv2.line(tex, (int(c - Ll), c), (int(c - Ll - 20), c + 6), (92, 70, 40), 4, cv2.LINE_AA)
    elif kind == "key":
        ring_r, hole_r = 30 * rng.uniform(0.95, 1.1), 12 * rng.uniform(0.9, 1.15)
        hx = c - 52
        cv2.circle(mask, (hx, c), int(ring_r), 255, -1, cv2.LINE_AA)
        shaft_len = 100 * rng.uniform(0.95, 1.08)
        cv2.rectangle(mask, (hx + 20, c - 7), (int(hx + 20 + shaft_len), c + 7), 255, -1)
        x0 = int(hx + 20 + shaft_len)
        for k in range(3):
            tx = x0 - 8 - k * 17
            th_ = int(rng.uniform(11, 21))
            cv2.rectangle(mask, (tx - 7, c + 6), (tx, c + 6 + th_), 255, -1)
        cv2.circle(mask, (hx, c), int(hole_r), 0, -1, cv2.LINE_AA)
        tex[:] = lerp((196, 160, 62), (226, 196, 100), n) * (0.94 + 0.1 * fine)[..., None]
    else:  # starfish
        R = 76 * rng.uniform(0.95, 1.06)
        ph = rng.uniform(0, 2 * np.pi)
        th2 = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        r = R * (0.40 + 0.60 * np.abs(np.cos(2.5 * (th2 - ph))) ** 1.1)
        r *= 1 + 0.03 * np.cos(7 * th2 + rng.uniform(0, 6))
        _poly(mask, np.c_[c + r * np.cos(th2), c + r * np.sin(th2)])
        tex[:] = lerp((214, 86, 58), (240, 128, 84), n) * (0.92 + 0.12 * fine)[..., None]
        for k in range(5):
            a = ph + k * 2 * np.pi / 5
            for rr in np.arange(14, R * 0.9, 9):
                cv2.circle(tex, (int(c + rr * np.cos(a)), int(c + rr * np.sin(a))),
                           2, (250, 214, 168), -1, cv2.LINE_AA)
    return mask, tex


OBJ_BG = {
    "orange": ["white", "slate", "paper"], "banana": ["slate", "green", "paper"],
    "leaf": ["white", "cloth", "paper"], "key": ["slate", "green", "white"],
    "starfish": ["white", "cloth", "slate"],
}


def render_object(kind, seed, pose=None, S=256):
    """
    One 256x256 colour photo of an object.  `seed` fixes the (shape jitter, texture, background); `pose`
    = dict(rot=degrees, scale=float, dx=px, dy=px) is the geometric transform being studied.
    Returns (bgr uint8 image, true mask uint8).
    """
    rng = np.random.default_rng(seed)
    mask, tex = canonical_object(kind, rng, S)
    bg_kind = OBJ_BG[kind][int(rng.integers(len(OBJ_BG[kind])))]
    bg = make_background(S, S, bg_kind, rng)
    if pose is None:
        pose = dict(rot=rng.uniform(0, 360), scale=rng.uniform(0.80, 1.22),
                    dx=rng.uniform(-28, 28), dy=rng.uniform(-28, 28))
    for _ in range(12):                                   # shrink until the object fits inside the frame
        M = cv2.getRotationMatrix2D((S / 2, S / 2), pose["rot"], pose["scale"])
        M[:, 2] += (pose["dx"], pose["dy"])
        m = cv2.warpAffine(mask, M, (S, S), flags=cv2.INTER_LINEAR)
        if m[:4].any() or m[-4:].any() or m[:, :4].any() or m[:, -4:].any():
            pose = dict(pose, scale=pose["scale"] * 0.9, dx=pose["dx"] * 0.8, dy=pose["dy"] * 0.8)
        else:
            break
    t = cv2.warpAffine(tex, M, (S, S), flags=cv2.INTER_LINEAR)
    mf = m.astype(np.float32) / 255
    # pseudo 3-D shading from the distance transform (rounded, lit from the upper left)
    dt = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    h = np.sqrt(dt / max(dt.max(), 1.0))
    gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
    nrm = np.stack([-gx * 1.6, -gy * 1.6, np.ones_like(h)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    light = np.array([-0.5, -0.6, 0.62], np.float32)
    light /= np.linalg.norm(light)
    shade = 0.50 + 0.62 * np.clip(nrm @ light, 0, 1)
    col = t * shade[..., None] + 255 * (np.clip(nrm @ ((light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1])), 0, 1) ** 40 * 0.35)[..., None]
    sh = cv2.GaussianBlur(np.roll(np.roll(mf, 7, 0), 5, 1), (0, 0), 6)
    out = bg * (1 - 0.22 * sh)[..., None]
    out = out * (1 - mf[..., None]) + col * mf[..., None]
    return finish_photo(out, rng, noise=3.0, blur=0.6), m


def build_objects():
    out = DATA / "objects"
    for ci, cls in enumerate(OBJECT_CLASSES):
        (out / cls).mkdir(parents=True, exist_ok=True)
        for i in range(N_PER_CLASS):
            img, _ = render_object(cls, seed=1000 * ci + i)
            cv2.imwrite(str(out / cls / f"{cls}_{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])


# --------------------------------------------------------------------------- entry point
def ensure_datasets(force=False):
    """Create any missing dataset folder (takes a few seconds the first time)."""
    jobs = [("natural", build_natural), ("documents", build_documents),
            ("fruits", build_fruits), ("objects", build_objects)]
    for folder, fn in jobs:
        if force or not list_images(folder):
            print(f"[data] generating {folder} ...")
            fn()


if __name__ == "__main__":
    ensure_datasets(force=True)
    print("done ->", DATA)
