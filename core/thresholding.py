"""阈值分割算法 —— 向量化 Otsu 与积分图加速自适应阈值。"""

import numpy as np


def otsu_threshold(image: np.ndarray) -> tuple:
    """
    Otsu 自动阈值分割算法 (向量化实现)

    原理:
        最大化类间方差: σ²_between = w0 * w1 * (μ0 - μ1)²
        遍历 0-255 所有可能阈值，取使类间方差最大者。

    输入:
        image: 灰度图像 (H, W) uint8

    输出:
        threshold: 最佳阈值
        binary: 二值化图像

    参考: Otsu N. IEEE Trans. SMC, 1979.
    """
    total = image.size
    hist, _ = np.histogram(image, bins=256, range=(0, 256))
    prob = hist / total
    cdf = np.cumsum(prob)
    cdf_mean = np.cumsum(prob * np.arange(256))
    global_mean = cdf_mean[-1]

    w0 = cdf
    w1 = 1.0 - w0
    valid = (w0 > 0) & (w1 > 0)
    sigma = np.zeros(256)
    mu0 = np.divide(cdf_mean, w0, out=np.zeros(256), where=valid)
    mu1 = np.divide(global_mean - cdf_mean, w1, out=np.zeros(256), where=valid)
    sigma[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2

    best = int(np.argmax(sigma))
    binary = (image > best).astype(np.uint8) * 255
    return best, binary


def adaptive_threshold(image: np.ndarray, block_size: int = 11, c: int = 2) -> np.ndarray:
    """
    自适应阈值分割 (积分图 O(1) 加速)

    原理:
        用积分图 (Integral Image) 在 O(1) 时间内计算任意矩形区域的和，
        从而快速获得每个像素的局部均值。
        pixel > (local_mean - C) ? 255 : 0

    输入:
        image: 灰度图像 (H, W) uint8
        block_size: 局部块尺寸 (奇数)
        c: 常数修正值

    输出:
        binary: 二值化图像
    """
    h, w = image.shape
    half = block_size // 2

    # 构建积分图 (H+1, W+1): integral[i+1, j+1] = sum(image[0:i+1, 0:j+1])
    integral = np.zeros((h + 1, w + 1), dtype=np.int64)
    integral[1:, 1:] = np.cumsum(np.cumsum(image.astype(np.int64), axis=0), axis=1)

    # 每个像素的块边界 (批量计算)
    i_idx = np.arange(h)
    j_idx = np.arange(w)

    top = np.maximum(0, i_idx - half).reshape(-1, 1)    # (H, 1)
    bottom = np.minimum(h, i_idx + half + 1).reshape(-1, 1)
    left = np.maximum(0, j_idx - half).reshape(1, -1)   # (1, W)
    right = np.minimum(w, j_idx + half + 1).reshape(1, -1)

    # 块面积 (H, W)
    block_area = (bottom - top) * (right - left)
    block_area = block_area.astype(np.float64)

    # 块和 = integral[bottom,right] - integral[bottom,left] - integral[top,right] + integral[top,left]
    block_sum = (integral[bottom, right] - integral[bottom, left] -
                 integral[top, right] + integral[top, left])

    local_mean = block_sum / block_area

    binary = np.zeros((h, w), dtype=np.uint8)
    binary[image > (local_mean - c)] = 255
    return binary


def global_threshold(image: np.ndarray, threshold: int = 127) -> np.ndarray:
    """全局固定阈值分割。"""
    binary = np.zeros_like(image, dtype=np.uint8)
    binary[image > threshold] = 255
    return binary
