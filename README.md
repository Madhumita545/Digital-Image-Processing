# Digital Image Processing Project

A Python and Flask web application for learning and experimenting with digital image processing. Choose an experiment, adjust its controls, and view processed images and measurements in your browser.

## Experiments

- **Laplacian image sharpening:** Adjust the kernel, sharpening strength, and gamma. Compare histograms and MSE, PSNR, SSIM, and sharpness measures.
- **Document repair:** Use thresholding and morphological closing to reconnect broken character strokes in scanned documents.
- **Fruit segmentation:** Select a seed pixel and use region growing to segment fruit images. Compare results with reference masks using IoU and Dice when available.
- **Object recognition:** Classify objects using geometric moments and Hu invariant descriptors, with nearest-neighbour classification and recognition metrics.

## Run the application

The application source code is in the `dip_project` folder. From the repository root, run:

```bash
cd dip_project
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start the app:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> in your browser.

## Technologies

Python, Flask, OpenCV, NumPy, SciPy, scikit-image, Matplotlib, and Pillow.

See [`dip_project/README.md`](dip_project/README.md) for project structure, sample data details, and instructions for adding images.
