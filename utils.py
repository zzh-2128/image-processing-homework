"""共享工具函数：文件验证、图像转换、安全处理包装。"""

import os
import traceback
from typing import Optional, Callable

import numpy as np
import cv2

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def validate_image(path: str) -> Optional[np.ndarray]:
    """验证文件是否为可读图像，返回加载的图像或 None。
    使用 np.fromfile + cv2.imdecode 以支持含中文的文件路径 (OpenCV 的 Unicode 缺陷)。"""
    if not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None
    raw = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return img


def safe_process(process_fn: Callable, image: np.ndarray, params: dict) -> dict:
    """安全执行处理函数，捕获异常并返回统一格式的 dict。"""
    try:
        result = process_fn(image.copy(), params)
        return {'success': True, 'result': result}
    except Exception as e:
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """BGR → RGB 转换（仅用于显示）。"""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """若为彩色图像则转为灰度（手动加权公式），否则直接返回。"""
    if len(image.shape) == 2:
        return image
    # Y = 0.299R + 0.587G + 0.114B (OpenCV 为 BGR 排列)
    b, g, r = image[:, :, 0].astype(np.float64), image[:, :, 1].astype(np.float64), image[:, :, 2].astype(np.float64)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray.astype(np.uint8)


def ensure_binary(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """将灰度图像转为二值图像 (0 和 255)。"""
    if len(image.shape) == 3:
        image = ensure_grayscale(image)
    binary = np.zeros_like(image, dtype=np.uint8)
    binary[image > threshold] = 255
    return binary


def clamp_odd(value: int, min_val: int = 3, max_val: int = 31) -> int:
    """将值钳制为奇数。"""
    v = max(min_val, min(value, max_val))
    if v % 2 == 0:
        v += 1
    return v


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Unicode 安全读取图像 (OpenCV imread 不支持中文路径)。"""
    if not os.path.isfile(path):
        return None
    raw = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str, image: np.ndarray) -> bool:
    """Unicode 安全保存图像 (OpenCV imwrite 不支持中文路径)。"""
    ext = os.path.splitext(path)[1].lower()
    if ext not in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}:
        ext = '.png'
        path = path + ext
    retval, buf = cv2.imencode(ext, image)
    if retval:
        buf.tofile(path)
    return retval
