# Digital Image Processing Project (Python + Flask)

A website with four interactive experiments. Click a card, move the sliders, and the Python backend
recomputes the output images, histograms, metrics and plots. The Python code is in the `dip/` folder.

| # | Topic | Main file |
|---|-------|-----------|
| 1 | Image sharpening with the Laplacian (second-order derivative) | `dip/p1_sharpening.py` |
| 2 | Morphological closing to repair broken characters in scanned documents | `dip/p2_closing.py` |
| 3 | Seed-based region growing to segment apples / oranges | `dip/p3_region_growing.py` |
| 4 | Object recognition with geometric moments and Hu invariants | `dip/p4_moments.py` |

## Run
```bash
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000
```
No internet is needed. The `data/` folder is included; if you delete it, it is regenerated on start
(or run `python -m dip.datasets`).

## Folder layout
```
app.py                 Flask server + JSON API
dip/datasets.py        builds / loads the test images
dip/utils.py           image encoding + matplotlib dark theme
dip/p1..p4_*.py        the four algorithms (pure Python / OpenCV / NumPy)
templates/index.html   page   |   static/style.css, static/app.js   look & behaviour
data/natural|documents|fruits|objects   test images
```

## Test images
* `data/natural` - 6 real photographs (astronaut, coffee cup, cat, rocket, cameraman, histology) from scikit-image.
* `data/documents` - 1 real scan (scikit-image `page`) + 5 rendered scans (paper texture, faded toner dropouts,
  noise, skew, JPEG). Each rendered scan has `<name>_clean.png` (ground-truth text).
* `data/fruits` - 3 real fruit photographs from Wikimedia Commons with hand-traced reference masks. Image attributions
  and licenses are in `data/fruits/SOURCES.md`.
* `data/objects/<class>/` - 5 classes (orange, banana, leaf, key, starfish) x 14 images with random pose.

**Use your own photos:** copy any .jpg/.png into the matching folder and refresh the page. For real fruit photos
you can add `<name>_gt.png` (white = fruit, drawn by hand) to enable IoU / Dice; for real scans add
`<name>_clean.png`. Real fruit/object photos on plain backgrounds work best.

## Requirements checklist
Project 1: 6 images, original/enhanced, histograms, kernel size / strength / gamma experiments, MSE-PSNR-SSIM, explanation.
Project 2: 6 documents, original/preprocessed/output, 3 SE shapes x 3 sizes, explanation, object count / foreground pixels / connectivity.
Project 3: 6 images, original/preprocessed/segmented, tolerance / criterion / seed experiments, comparison with annotation (IoU, Dice), limitations (light, noise, overlap).
Project 4: 5 categories x 14 images, grayscale + threshold + morphology, moments and Hu features, descriptor comparison, nearest-neighbour classification, accuracy / precision / recall / error, invariance study.
