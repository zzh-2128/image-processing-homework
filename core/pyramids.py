"""图像金字塔 —— 高斯金字塔与拉普拉斯金字塔的手动实现。"""

import numpy as np
from core.convolution import convolve2d, generate_gaussian_kernel


def gaussian_pyramid(image: np.ndarray, levels: int = 4) -> list:
    """
    高斯金字塔 (手动实现)

    原理:
        Level 0 = 原图
        Level i+1 = 对 Level i 用高斯核卷积后进行 ×2 下采样
        每一级尺寸为上一级的一半，分辨率逐步降低。

    输入:
        image: 输入图像 (H, W) 或 (H, W, C)
        levels: 金字塔层数 (含原图)

    输出:
        pyramid: [Level0, Level1, ..., Level{N-1}] 图像列表
    """
    pyramid = [image.astype(np.float64)]
    kernel = generate_gaussian_kernel(5, 1.0)

    for _ in range(levels - 1):
        current = pyramid[-1]
        if len(current.shape) == 3:
            blurred = np.stack([convolve2d(current[:, :, c], kernel, 'reflect') for c in range(current.shape[2])], axis=2)
        else:
            blurred = convolve2d(current, kernel, 'reflect')
        # 下采样：每隔一个像素取一个
        downsampled = blurred[::2, ::2]
        pyramid.append(downsampled)

    return pyramid


def laplacian_pyramid(gaussian_pyr: list) -> list:
    """
    拉普拉斯金字塔 (手动实现)

    原理:
        对高斯金字塔每一层 (除顶层):
            - 将下一层上采样 ×2 (双线性插值)
            - 用当前层减去上采样结果
            - 差值即为拉普拉斯层 (保留高频信息)
        顶层拉普拉斯 = 顶层高斯

    输入:
        gaussian_pyr: 高斯金字塔列表

    输出:
        laplacian_pyr: 拉普拉斯金字塔列表
    """
    laplacian_pyr = []

    for i in range(len(gaussian_pyr) - 1):
        current = gaussian_pyr[i]
        next_level = gaussian_pyr[i + 1]

        # 上采样下一层到当前层尺寸
        upsampled = _upsample_2x(next_level, current.shape[:2])

        # 拉普拉斯层 = 当前高斯层 - 上采样后的下一层
        if len(current.shape) == 3:
            laplacian = current - upsampled
        else:
            laplacian = current - upsampled

        laplacian_pyr.append(laplacian)

    # 顶层拉普拉斯 = 顶层高斯
    laplacian_pyr.append(gaussian_pyr[-1])

    return laplacian_pyr


def _upsample_2x(image: np.ndarray, target_shape: tuple) -> np.ndarray:
    """
    ×2 上采样 (双线性插值手动实现)

    输入:
        image: 要上采样的图像
        target_shape: 目标尺寸 (H, W)

    输出:
        upsampled: 上采样后图像
    """
    h, w = target_shape
    src_h, src_w = image.shape[:2]

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    sy = yy.astype(np.float64) * (src_h - 1) / max(h - 1, 1)
    sx = xx.astype(np.float64) * (src_w - 1) / max(w - 1, 1)

    if image.ndim == 2:
        result = np.zeros((h, w), dtype=np.float64)
        for i in range(h):
            for j in range(w):
                result[i, j] = _bilinear_single(image, sx[i, j], sy[i, j])
        return result
    else:
        result = np.zeros((h, w, image.shape[2]), dtype=np.float64)
        for c in range(image.shape[2]):
            for i in range(h):
                for j in range(w):
                    result[i, j, c] = _bilinear_single(image[:, :, c], sx[i, j], sy[i, j])
        return result


def _bilinear_single(img: np.ndarray, x: float, y: float) -> float:
    """单点双线性插值。"""
    h, w = img.shape
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    x0, y0 = max(0, x0), max(0, y0)
    dx, dy = x - x0, y - y0
    return (img[y0, x0] * (1 - dx) * (1 - dy) +
            img[y0, x1] * dx * (1 - dy) +
            img[y1, x0] * (1 - dx) * dy +
            img[y1, x1] * dx * dy)


def reconstruct_from_laplacian(laplacian_pyr: list) -> np.ndarray:
    """
    从拉普拉斯金字塔重建图像

    原理:
        从最顶层开始，逐层上采样并与对应拉普拉斯层相加。
        result = expand(prev_result) + laplacian[i]

    输入:
        laplacian_pyr: 拉普拉斯金字塔

    输出:
        reconstructed: 重建的图像
    """
    result = laplacian_pyr[-1]
    for i in range(len(laplacian_pyr) - 2, -1, -1):
        target_shape = laplacian_pyr[i].shape[:2]
        upsampled = _upsample_2x(result, target_shape)
        result = upsampled + laplacian_pyr[i]
    return np.clip(result, 0, 255).astype(np.uint8)
