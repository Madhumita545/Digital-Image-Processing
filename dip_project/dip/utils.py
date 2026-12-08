"""
Shared helpers: image -> base64 encoding for the web page and a dark matplotlib theme.
Matplotlib's object-oriented API (Figure) is used instead of pyplot so the code is thread-safe
inside the Flask server.
"""
import base64
import io

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

PALETTE = dict(
    bg="#0b1020", panel="#121a33", grid="#26325c", text="#dbe4ff", muted="#8b97c4",
    cyan="#22d3ee", violet="#a78bfa", amber="#fbbf24", pink="#f472b6",
    green="#34d399", red="#f87171", blue="#60a5fa",
)
SERIES = [PALETTE[k] for k in ("cyan", "violet", "amber", "pink", "green", "red", "blue")]


def encode(img, max_w=None, ext=".png", quality=90):
    """numpy image (gray or BGR) -> data-URI string that an <img> tag can display."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if max_w and img.shape[1] > max_w:
        s = max_w / img.shape[1]
        img = cv2.resize(img, (max_w, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, params)
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def make_fig(w=9.0, h=3.2, nrows=1, ncols=1, **kw):
    fig = Figure(figsize=(w, h), dpi=110, facecolor=PALETTE["panel"])
    axes = fig.subplots(nrows, ncols, **kw)
    for ax in np.atleast_1d(axes).ravel():
        style_ax(ax)
    return fig, axes


def style_ax(ax, title=None):
    ax.set_facecolor(PALETTE["panel"])
    for s in ax.spines.values():
        s.set_color(PALETTE["grid"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    ax.grid(True, color=PALETTE["grid"], alpha=0.5, lw=0.6)
    if title:
        ax.set_title(title, color=PALETTE["text"], fontsize=10, pad=8)


def legend(ax, **kw):
    leg = ax.legend(facecolor=PALETTE["bg"], edgecolor=PALETTE["grid"], fontsize=8, **kw)
    for t in leg.get_texts():
        t.set_color(PALETTE["text"])
    return leg


def fig_b64(fig):
    fig.tight_layout()
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def f(x, nd=4):
    """JSON-safe float (inf/nan -> None)."""
    x = float(x)
    return None if (np.isinf(x) or np.isnan(x)) else round(x, nd)
