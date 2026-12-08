"""
PROJECT 1 - Image sharpening with second-order derivatives (Laplacian)

    g(x, y) = f(x, y) - c * Laplacian[f](x, y)          (kernel with a NEGATIVE centre)

The Laplacian  d2f/dx2 + d2f/dy2  responds to intensity discontinuities (edges, fine detail) with
positive/negative "overshoots" on either side of an edge, and is zero in flat areas.  Subtracting it
from the original (for a negative-centre kernel) darkens the dark side and brightens the bright side
of every edge -> edges look crisper.  Strength `c` controls how much of the response is added back.

Experiment design (the reference-based evaluation)
    reference  : the sharp grayscale image
    input      : reference + optional Gaussian blur (soft capture) + optional Gaussian noise
    output     : sharpened input
  MSE / PSNR / SSIM are measured against the sharp reference, for both the input and the output,
  so we can tell whether the sharpening actually restored detail (or only amplified noise).
"""
from functools import lru_cache

import cv2
import numpy as np
from matplotlib.patches import Rectangle
from skimage.metrics import structural_similarity as ssim_fn

from . import datasets as D
from .utils import PALETTE as C, encode, f, fig_b64, legend, make_fig

KERNELS = {"lap4": "3x3 kernel", "log5": "5x5 kernel", "log7": "7x7 kernel"}


# ------------------------------------------------------------------ core algorithm
def laplacian_kernel(kind):
    """Negative-centre second-derivative kernels."""
    if kind == "lap4":
        return np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    if kind == "lap8":
        return np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)
    n = int(kind[3:])                                  # LoG of size n x n
    sigma = n / 5.0
    r = n // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    q = (x ** 2 + y ** 2) / (2 * sigma ** 2)
    k = -(1 / (np.pi * sigma ** 4)) * (1 - q) * np.exp(-q)
    k -= k.mean()                                      # zero DC response (flat areas -> 0)
    k *= 8.0 / np.abs(k).sum()                         # same overall gain as the 3x3 4-neighbour kernel
    return k.astype(np.float32)


def laplacian_response(gray, kind):
    return cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, laplacian_kernel(kind),
                        borderType=cv2.BORDER_REPLICATE)


def sharpen(gray, kind="lap4", strength=1.0, gamma=1.0):
    """returns (sharpened uint8, laplacian response float32)"""
    lap = laplacian_response(gray, kind)
    out = np.clip(gray.astype(np.float32) - strength * lap, 0, 255)
    if abs(gamma - 1.0) > 1e-3:
        out = 255.0 * (out / 255.0) ** (1.0 / gamma)
    return np.clip(out, 0, 255).astype(np.uint8), lap


def sharpen_colour(bgr, kind, strength, gamma):
    """sharpen only the luminance so that colours are not distorted"""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    ycc[..., 0] = sharpen(ycc[..., 0], kind, strength, gamma)[0]
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def degrade(img, blur, noise):
    out = img.astype(np.float32)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if noise > 0:
        out = out + np.random.default_rng(0).normal(0, noise, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ metrics
def metrics(ref, img):
    r, i = ref.astype(np.float64), img.astype(np.float64)
    mse = float(np.mean((r - i) ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    ssim = float(ssim_fn(ref, img, data_range=255))
    gx, gy = cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
    return dict(mse=f(mse, 2), psnr=f(psnr, 2), ssim=f(ssim, 4),
                sharp=f(cv2.Laplacian(img, cv2.CV_64F).var(), 1),
                grad=f(np.mean(np.hypot(gx, gy)), 2), contrast=f(img.std(), 2))


@lru_cache(maxsize=16)
def load(name):
    bgr = D.read_bgr(D.find_image("natural", name))
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def image_names():
    return [p.stem for p in D.list_images("natural")]


# ------------------------------------------------------------------ plots
def histogram_figure(ref, inp, out, lap):
    fig, (a1, a2) = make_fig(10.5, 3.1, 1, 2, gridspec_kw=dict(width_ratios=[1.5, 1]))
    x = np.arange(256)
    for img, lab, col in ((ref, "original", C["cyan"]), (out, "enhanced", C["amber"])):
        h = np.bincount(img.ravel(), minlength=256) / img.size * 100
        a1.plot(x, h, color=col, lw=1.2, label=lab)
        a1.fill_between(x, h, color=col, alpha=0.12)
    a1.set_title("Intensity histograms", color=C["text"], fontsize=10)
    a1.set_xlabel("gray level"); a1.set_ylabel("% of pixels"); a1.set_xlim(0, 255)
    legend(a1)
    p = max(np.percentile(np.abs(lap), 99.5), 1)
    a2.hist(lap.ravel(), bins=int(np.clip(2 * p, 21, 121)), range=(-p, p), color=C["pink"], alpha=0.85, log=True)
    a2.set_title("Laplacian response (log scale)", color=C["text"], fontsize=10)
    a2.set_xlabel("response value"); a2.set_ylabel("pixels")
    return fig_b64(fig)


# ------------------------------------------------------------------ explanation text
def verdict(base, out, blur, noise, kernel, strength):
    gain = (out["sharp"] / max(base["sharp"], 1e-9) - 1) * 100
    if blur == 0 and noise == 0:
        if out["ssim"] < 0.80:
            return dict(status="warn", text=(
                f"Sharpness increased by {gain:+.0f}%, but SSIM is only {out['ssim']:.2f}: the result is changed a lot. "
                f"With this strength the edges overshoot (bright/dark halos) and noise is amplified, so the enhancement "
                f"starts to FAIL. Reduce the strength."))
        return dict(status="good", text=(
            f"IMPROVED. Edge sharpness (variance of Laplacian) increased by {gain:+.0f}% while SSIM = {out['ssim']:.2f} "
            f"shows the image content is preserved. Subtracting the Laplacian response steepens every edge."))
    return dict(status="info", text=f"Sharpness changed by {gain:+.0f}%.")


# ------------------------------------------------------------------ public API (called by Flask)
def run(name, kernel="lap4", strength=1.0, gamma=1.0, blur=0.0, noise=0.0):
    bgr, gray = load(name)
    deg_gray, deg_bgr = degrade(gray, blur, noise), degrade(bgr, blur, noise)
    out, lap = sharpen(deg_gray, kernel, strength, gamma)
    enh_colour = sharpen_colour(deg_bgr, kernel, strength, gamma)
    m_in, m_out = metrics(gray, deg_gray), metrics(gray, out)
    p = max(np.percentile(np.abs(lap), 99.5), 1)
    lap_view = np.clip(128 + lap / p * 127, 0, 255).astype(np.uint8)       # signed view, 128 = zero
    return dict(
        images=dict(original=encode(bgr), gray=encode(gray), input=encode(deg_gray),
                    laplacian=encode(lap_view), sharpened=encode(out), colour=encode(enh_colour)),
        hist=histogram_figure(gray, deg_gray, out, lap),
        metrics=dict(input=m_in, sharpened=m_out),
        verdict=verdict(m_in, m_out, blur, noise, kernel, strength),
        size=[int(gray.shape[1]), int(gray.shape[0])],
    )


@lru_cache(maxsize=64)
def experiments(name, kernel="lap4", strength=1.0, gamma=1.0):
    """Same image, three groups of settings: kernel size, strength, gamma (everything else = current value)."""
    _, gray = load(name)
    groups = []
    spec = [("Kernel size", [(KERNELS[k], dict(kernel=k, strength=strength, gamma=gamma)) for k in KERNELS]),
            ("Sharpening strength", [(f"c = {c}", dict(kernel=kernel, strength=c, gamma=gamma)) for c in (0.5, 1.0, 2.0)]),
            ("Gamma", [(f"gamma = {g}", dict(kernel=kernel, strength=strength, gamma=g)) for g in (0.7, 1.0, 1.5)])]
    for title, variants in spec:
        items = []
        for label, kw in variants:
            out, _ = sharpen(gray, kw["kernel"], kw["strength"], kw["gamma"])
            m = metrics(gray, out)
            items.append(dict(label=label, image=encode(out, max_w=260, ext=".jpg"), mse=m["mse"], psnr=m["psnr"],
                              ssim=m["ssim"], sharp=m["sharp"]))
        groups.append(dict(title=title, items=items))
    return dict(groups=groups, original_sharp=metrics(gray, gray)["sharp"])


def summary(kernel="lap4", strength=1.0, gamma=1.0, blur=0.0, noise=0.0):
    rows = []
    for nm in image_names():
        bgr, gray = load(nm)
        out, _ = sharpen(gray, kernel, strength, gamma)
        a, b = metrics(gray, gray), metrics(gray, out)
        rows.append(dict(image=nm, thumb=encode(bgr, max_w=120, ext=".jpg"), mse=b["mse"], psnr=b["psnr"], ssim=b["ssim"],
                         sharp_in=a["sharp"], sharp_out=b["sharp"]))
    return rows
