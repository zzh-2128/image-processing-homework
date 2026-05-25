"""模块8: 综合应用 —— 自由组合流水线，用户自选处理步骤。"""

import numpy as np
import cv2
from utils import ensure_grayscale, ensure_binary
from core.convolution import convolve2d, generate_gaussian_kernel
from core.thresholding import otsu_threshold, adaptive_threshold, global_threshold
from core.morphology_ops import erode, dilate, morphological_open
from core.features import harris_corner_detect, fast_corners
from modules.segmentation import _canny_edge, _sobel_edge
from modules.geometric_transform import _compute_perspective_matrix
from core.interpolation import backward_warp

# 流水线可用步骤定义
PIPELINE_STEPS = [
    'grayscale',       # 灰度转换
    'gaussian_blur',   # 高斯平滑
    'canny_edge',      # Canny 边缘
    'sobel_edge',      # Sobel 边缘
    'otsu_binary',     # Otsu 二值化
    'adaptive_binary', # 自适应二值化
    'global_binary',   # 固定阈值二值化
    'erode',           # 腐蚀
    'dilate',          # 膨胀
    'morph_open',      # 开运算
    'perspective',     # 透视校正
    'harris_corner',   # Harris 角点
    'fast_corner',     # FAST 角点
    'hist_equalize',   # 直方图均衡
    'negative',        # 负片
    'laplacian_edge',  # 拉普拉斯边缘
]


def process(image: np.ndarray, params: dict) -> dict:
    """
    灵活流水线处理

    params:
        'steps': list[str] — 启用的步骤列表 (按此顺序执行)
        'step_params': dict[str, dict] — 每个步骤的参数
        'show_steps': bool — 是否返回中间结果

    Returns:
        {'result': np.ndarray, 'steps': list[dict]}
    """
    active_steps = params.get('steps', [])
    step_params = params.get('step_params', {})
    show_steps = params.get('show_steps', False)

    current = image.copy()
    intermediate = []
    info = {}

    for step in active_steps:
        sp = step_params.get(step, {})

        if step == 'grayscale':
            current = _to_grayscale(current)
            info[step] = 'done'
        elif step == 'gaussian_blur':
            current = _gauss_blur(current, sp.get('sigma', 1.0))
            info[step] = f'sigma={sp.get("sigma", 1.0)}'
        elif step == 'canny_edge':
            current = _canny_wrap(current, sp.get('low', 50), sp.get('high', 150))
            info[step] = f'low={sp.get("low",50)} high={sp.get("high",150)}'
        elif step == 'sobel_edge':
            current = _sobel_wrap(current)
            info[step] = 'done'
        elif step == 'otsu_binary':
            current = _otsu_wrap(current)
            info[step] = 'done'
        elif step == 'adaptive_binary':
            current = _adaptive_wrap(current, sp.get('block_size', 11), sp.get('c', 2))
            info[step] = f'block={sp.get("block_size",11)} c={sp.get("c",2)}'
        elif step == 'global_binary':
            current = _global_binary_wrap(current, sp.get('threshold', 127))
            info[step] = f'threshold={sp.get("threshold",127)}'
        elif step == 'erode':
            current = _erode_wrap(current, sp.get('size', 3), sp.get('shape', 'rect'))
            info[step] = f'size={sp.get("size",3)}'
        elif step == 'dilate':
            current = _dilate_wrap(current, sp.get('size', 3), sp.get('shape', 'rect'))
            info[step] = f'size={sp.get("size",3)}'
        elif step == 'morph_open':
            current = _open_wrap(current, sp.get('size', 3))
            info[step] = f'size={sp.get("size",3)}'
        elif step == 'perspective':
            current = _persp_wrap(current, sp)
            info[step] = 'done'
        elif step == 'harris_corner':
            current = _harris_wrap(current, sp.get('k', 0.04))
            info[step] = f'k={sp.get("k",0.04)}'
        elif step == 'fast_corner':
            current = _fast_wrap(current, sp.get('n', 12), sp.get('threshold', 30))
            info[step] = f'n={sp.get("n",12)}'
        elif step == 'hist_equalize':
            current = _hist_eq_wrap(current)
            info[step] = 'done'
        elif step == 'negative':
            current = 255 - current
            info[step] = 'done'
        elif step == 'laplacian_edge':
            current = _laplacian_wrap(current)
            info[step] = 'done'

        if show_steps:
            img = current.copy()
            if img.ndim == 2:
                img = np.stack([img, img, img], axis=2)
            intermediate.append({'name': step, 'image': img})

    return {'result': current, 'steps': intermediate, 'info': info}


# ---- 各步骤实现 (包装为返回三通道) ----

def _ensure_3ch(img):
    if img.ndim == 2:
        return np.stack([img, img, img], axis=2)
    return img


def _to_grayscale(img):
    g = ensure_grayscale(img)
    return np.stack([g, g, g], axis=2)


def _gauss_blur(img, sigma):
    g = ensure_grayscale(img)
    k = generate_gaussian_kernel(max(3, int(sigma * 4) | 1), sigma)
    b = convolve2d(g.astype(np.float64), k, 'reflect')
    b = np.clip(b, 0, 255).astype(np.uint8)
    return np.stack([b, b, b], axis=2)


def _canny_wrap(img, low, high):
    g = ensure_grayscale(img)
    e = _canny_edge(g, low, high)
    return np.stack([e, e, e], axis=2)


def _sobel_wrap(img):
    g = ensure_grayscale(img)
    e = _sobel_edge(g)
    return np.stack([e, e, e], axis=2)


def _otsu_wrap(img):
    g = ensure_grayscale(img)
    _, b = otsu_threshold(g)
    return np.stack([b, b, b], axis=2)


def _adaptive_wrap(img, bs, c):
    g = ensure_grayscale(img)
    b = adaptive_threshold(g, max(3, bs | 1), c)
    return np.stack([b, b, b], axis=2)


def _global_binary_wrap(img, t):
    g = ensure_grayscale(img)
    b = global_threshold(g, t)
    return np.stack([b, b, b], axis=2)


def _erode_wrap(img, size, shape):
    bin = ensure_binary(img)
    e = erode(bin, size, shape)
    return np.stack([e, e, e], axis=2)


def _dilate_wrap(img, size, shape):
    bin = ensure_binary(img)
    d = dilate(bin, size, shape)
    return np.stack([d, d, d], axis=2)


def _open_wrap(img, size):
    bin = ensure_binary(img)
    o = morphological_open(bin, size)
    return np.stack([o, o, o], axis=2)


def _persp_wrap(img, sp):
    h, w = img.shape[:2]
    src = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
    dst = sp.get('dst_points', [[0, 0], [300, 0], [300, 400], [0, 400]])
    M = _compute_perspective_matrix(src, dst)
    M_inv = np.linalg.inv(M)
    oh, ow = sp.get('out_h', 400), sp.get('out_w', 300)
    return backward_warp(img, M_inv, (oh, ow), 'bilinear')


def _harris_wrap(img, k):
    g = ensure_grayscale(img)
    corners = harris_corner_detect(g, k)
    out = img.copy()
    for cy, cx in corners[:300]:
        cv2.circle(out, (cx, cy), 3, (0, 0, 255), -1)
    return out


def _fast_wrap(img, n, th):
    g = ensure_grayscale(img)
    corners = fast_corners(g, n, th)
    out = img.copy()
    for cy, cx in corners[:300]:
        cv2.circle(out, (cx, cy), 3, (0, 255, 0), -1)
    return out


def _hist_eq_wrap(img):
    g = ensure_grayscale(img)
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    cdf = np.cumsum(hist)
    cdf_n = (cdf - cdf.min()) / max(cdf.max() - cdf.min(), 1) * 255
    eq = cdf_n[g].astype(np.uint8)
    return np.stack([eq, eq, eq], axis=2)


def _laplacian_wrap(img):
    g = ensure_grayscale(img)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    e = np.abs(convolve2d(g.astype(np.float64), k, 'reflect'))
    e = np.clip(e, 0, 255).astype(np.uint8)
    return np.stack([e, e, e], axis=2)
