"""
Digital Image Processing Project - Flask web application
Run:   python app.py      then open  http://127.0.0.1:5000
"""
import traceback
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from dip import datasets
from dip import p1_sharpening as p1
from dip import p2_closing as p2
from dip import p3_region_growing as p3
from dip import p4_moments as p4

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

def q(name, default, cast=str):
    v = request.args.get(name)
    if v is None or v == "":
        return default
    if cast is bool:
        return v.lower() in ("1", "true", "yes", "on")
    return cast(v)


def api(fn):
    """wrap a view so errors are returned as JSON (shown in the page) instead of an HTML traceback"""
    def wrapper(*a, **k):
        try:
            return jsonify(fn(*a, **k))
        except Exception as e:                                   # pragma: no cover
            traceback.print_exc()
            return jsonify(error=f"{type(e).__name__}: {e}"), 500
    wrapper.__name__ = fn.__name__
    return wrapper


@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------- project 1
@app.route("/api/p1/meta")
@api
def p1_meta():
    return dict(images=p1.image_names(), kernels=p1.KERNELS)


@app.route("/api/p1/run")
@api
def p1_run():
    return p1.run(q("image", p1.image_names()[0]), q("kernel", "lap4"), q("strength", 0.5, float), q("gamma", 1.0, float))


@app.route("/api/p1/experiments")
@api
def p1_exp():
    return p1.experiments(q("image", p1.image_names()[0]), q("kernel", "lap4"), q("strength", 0.5, float), q("gamma", 1.0, float))


@app.route("/api/p1/summary")
@api
def p1_sum():
    return dict(rows=p1.summary(q("kernel", "lap4"), q("strength", 0.5, float), q("gamma", 1.0, float)))


# ---------------------------------------------------------------- project 2
@app.route("/api/p2/meta")
@api
def p2_meta():
    return dict(images=p2.image_names(), sizes=p2.SIZES, shape=p2.FIXED_SHAPE)


@app.route("/api/p2/run")
@api
def p2_run():
    return p2.run(q("image", p2.image_names()[0]), q("size", 3, int), q("method", "adaptive"), q("damage", 40, float))


@app.route("/api/p2/summary")
@api
def p2_sum():
    return dict(rows=p2.summary(q("size", 3, int), q("method", "adaptive"), q("damage", 40, float)))


# ---------------------------------------------------------------- project 3
@app.route("/api/p3/meta")
@api
def p3_meta():
    return dict(images=p3.image_names(), criteria=p3.CRITERIA)


def _p3_common():
    return dict(criterion=q("criterion", "lab"), tol=q("tol", 34.0, float), blur=q("blur", 1.5, float),
                wl=q("wl", 0.3, float), connectivity=q("connectivity", 8, int))


@app.route("/api/p3/run")
@api
def p3_run():
    fx, fy = q("fx", None, float), q("fy", None, float)
    return p3.run(q("image", p3.image_names()[0]), reference=q("reference", "seed"),
                  fx=fx, fy=fy, **_p3_common())


@app.route("/api/p3/experiments")
@api
def p3_exp():
    return p3.experiments(q("image", p3.image_names()[0]), **_p3_common())


@app.route("/api/p3/summary")
@api
def p3_sum():
    return dict(rows=p3.summary(**_p3_common()))


# ---------------------------------------------------------------- project 4
@app.route("/api/p4/meta")
@api
def p4_meta():
    return dict(classes=p4.class_names())


@app.route("/api/p4/inspect")
@api
def p4_inspect():
    return p4.inspect(q("cls", "orange"), q("idx", 0, int))


@app.route("/api/p4/descriptors")
@api
def p4_desc():
    return p4.descriptors_view()


@app.route("/api/p4/classify")
@api
def p4_cls():
    return p4.classify(q("method", "knn"), q("k", 1, int), q("nhu", 5, int))


@app.route("/api/p4/invariance")
@api
def p4_inv():
    return p4.invariance(q("cls", "leaf"), q("seed", 3, int))


@app.route("/api/p4/robustness")
@api
def p4_rob():
    return p4.robustness(q("method", "knn"), q("k", 1, int), q("nhu", 5, int))


if __name__ == "__main__":
    datasets.ensure_datasets()                         # builds data/ on first run if it is missing
    print("\n  Digital Image Processing Project  ->  http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
