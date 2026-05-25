"""插值算法 —— 最近邻、双线性、双三次插值的手动实现。"""

import numpy as np


def nearest_neighbor(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    最近邻插值

    原理: 目标像素取距离最近的源像素值，x, y 坐标四舍五入取整。

    输入:
        image: 源图像 (H, W) 或 (H, W, C)
        x: 目标点在源图像中的 x 坐标 (浮点, 形状任意)
        y: 目标点在源图像中的 y 坐标 (浮点, 形状任意)

    输出:
        sampled: 采样值，形状与 x 相同 (若 image 有 C 通道则最后一维为 C)
    """
    h, w = image.shape[:2]
    xi = np.clip(np.round(x).astype(int), 0, w - 1)
    yi = np.clip(np.round(y).astype(int), 0, h - 1)
    return image[yi, xi]


def bilinear_interpolate(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    双线性插值 (手动实现)

    原理: 目标像素值由其周围 4 个最近源像素加权平均得到。
          先在 x 方向线性插值两次，再在 y 方向线性插值一次。
          权重由目标点到各源像素的距离决定。

    输入:
        image: 源图像 (H, W) 或 (H, W, C)
        x: 目标点在源图像中的 x 坐标 (浮点)
        y: 目标点在源图像中的 y 坐标 (浮点)

    输出:
        sampled: 双线性插值结果
    """
    h, w = image.shape[:2]

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1

    # 边界裁剪
    x0 = np.clip(x0, 0, w - 1)
    x1 = np.clip(x1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    y1 = np.clip(y1, 0, h - 1)

    dx = x - x0.astype(np.float64)
    dy = y - y0.astype(np.float64)

    dx = dx.reshape(-1, 1) if image.ndim == 3 else dx
    dy = dy.reshape(-1, 1) if image.ndim == 3 else dy

    # 获取 4 个角点值
    q00 = image[y0.flatten(), x0.flatten()]
    q01 = image[y1.flatten(), x1.flatten()]
    q10 = image[y0.flatten(), x1.flatten()]
    q11 = image[y1.flatten(), x0.flatten()]

    # 双线性加权
    result = (q00 * (1 - dx) * (1 - dy) +
              q10 * dx * (1 - dy) +
              q01 * dx * dy +
              q11 * (1 - dx) * dy)
    return result


def backward_warp(src: np.ndarray, M_inv: np.ndarray, out_shape: tuple, method: str = 'bilinear') -> np.ndarray:
    """
    反向映射几何变换

    原理: 对输出图像每个像素，通过逆变换矩阵 M_inv 找到对应源图像坐标，
          再用插值获取像素值。避免正向映射产生的空洞问题。

    输入:
        src: 源图像 (H, W, C)
        M_inv: 3x3 逆变换矩阵 (从目标到源)
        out_shape: 输出图像尺寸 (H, W)
        method: 插值方法 ('nearest' | 'bilinear')

    输出:
        dst: 变换后图像 (out_shape[0], out_shape[1], C)
    """
    out_h, out_w = out_shape
    h, w = src.shape[:2]
    channels = src.shape[2] if src.ndim == 3 else 1

    # 生成目标像素网格
    yy, xx = np.meshgrid(np.arange(out_h), np.arange(out_w), indexing='ij')
    ones = np.ones_like(xx, dtype=np.float64)
    coords = np.stack([xx.ravel(), yy.ravel(), ones.ravel()], axis=1)  # (N, 3)

    # 反向映射
    src_coords = M_inv @ coords.T  # (3, N)
    sx = src_coords[0] / src_coords[2]
    sy = src_coords[1] / src_coords[2]

    # 检查哪些点在源图像内
    valid = (sx >= 0) & (sx < w - 1) & (sy >= 0) & (sy < h - 1)

    if channels == 1:
        dst = np.zeros((out_h, out_w), dtype=src.dtype)
        if method == 'nearest':
            dst[yy.ravel()[valid], xx.ravel()[valid]] = nearest_neighbor(src, sx[valid], sy[valid])
        else:
            for idx in np.where(valid)[0]:
                dst[yy.ravel()[idx], xx.ravel()[idx]] = bilinear_single(
                    src[:, :, 0] if src.ndim == 3 else src,
                    float(sx[idx]), float(sy[idx]))
    else:
        dst = np.zeros((out_h, out_w, channels), dtype=src.dtype)
        for c in range(channels):
            ch_data = src[:, :, c]
            if method == 'nearest':
                dst[yy.ravel()[valid], xx.ravel()[valid], c] = nearest_neighbor(ch_data, sx[valid], sy[valid])
            else:
                for idx in np.where(valid)[0]:
                    dst[yy.ravel()[idx], xx.ravel()[idx], c] = bilinear_single(
                        ch_data, float(sx[idx]), float(sy[idx]))
    return dst


def bilinear_single(image: np.ndarray, x: float, y: float) -> float:
    """单点双线性插值（标量版本，用于逐像素循环）。"""
    h, w = image.shape
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    x0, y0 = max(0, x0), max(0, y0)

    dx = x - x0
    dy = y - y0

    return (image[y0, x0] * (1 - dx) * (1 - dy) +
            image[y0, x1] * dx * (1 - dy) +
            image[y1, x0] * (1 - dx) * dy +
            image[y1, x1] * dx * dy)
