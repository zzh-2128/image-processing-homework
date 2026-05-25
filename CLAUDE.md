# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

"图像处理与计算机视觉综合作业" — a comprehensive image processing GUI application for a Computer Vision Fundamentals course. Built with Python 3.8+, OpenCV-Python, NumPy, and Matplotlib.

**Constraint:** Core algorithms must be manually implemented based on textbook principles. High-level wrapper libraries that do the work for you (e.g., one-call SIFT, pre-built segmentation pipelines) are prohibited.

## Architecture

The application follows a modular architecture with a GUI shell:

- `main.py` — entry point and GUI controller; routes user actions to the appropriate module
- Each module is a separate Python file implementing one chapter of image processing:
  - `basic_operations.py` — image I/O, channel split/merge, grayscale conversion, attribute queries
  - `geometric_transform.py` — scale, translate, rotate, affine, perspective transforms
  - `filter.py` — spatial domain filtering: noise generation, smoothing, sharpening
  - `segmentation.py` — thresholding, edge detection, region-based segmentation
  - `morphology.py` — erode, dilate, open, close, morphological gradient
  - `feature_extraction.py` — corner detection, SIFT/SURF, ORB features
  - `pyramid_fusion.py` — Gaussian/Laplacian pyramids, image blending
  - `comprehensive_app.py` — end-to-end vision task combining multiple modules

Common utilities (file validation, parameter parsing, display helpers) live in a shared `utils.py`.

## GUI Framework

The assignment requires an interactive GUI: file upload, module selection, parameter adjustment, real-time result display. Choose a framework that suits the complexity:

- **Tkinter** (stdlib, no extra dependency) — simplest, sufficient for this scope
- **PyQt5/PySide6** — richer widgets but heavier dependency
- **Gradio** — modern web-based UI, good for real-time preview

## Commands

```bash
# Run the application
python main.py

# Install dependencies
pip install opencv-python numpy matplotlib
# Optional, if using a heavier GUI framework:
pip install PyQt5       # or: PySide6
pip install gradio      # or: streamlit
```

No tests, linting, or build steps are configured (course project, not a package).

## Key Constraints

1. **No black-box library calls for core algorithms.** You must implement the underlying math (convolution kernels, interpolation, threshold logic, morphological structuring element traversal, etc.) rather than calling `cv2.whatever()` and moving on. OpenCV can be used for image I/O, display, and non-core utilities.
2. **Each function and core algorithm must be commented** with its principle, inputs, and outputs (course requirement).
3. **Graceful error handling** for invalid file types, bad parameters, and edge cases — the app must not crash.
4. **Module 7 (pyramid/fusion) or Module 8 (comprehensive app)** is the advanced requirement; at least one of these must be fully implemented.
