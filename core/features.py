"""特征提取 —— 向量化 Harris 角点、FAST 角点、简化 ORB 描述符。"""

import numpy as np
from core.convolution import convolve2d, generate_gaussian_kernel


def harris_corner_detect(image: np.ndarray, k: float = 0.04,
                         threshold_ratio: float = 0.01, window_size: int = 5) -> np.ndarray:
    """
    Harris 角点检测 (向量化实现)

    原理:
        1. Sobel 梯度 → Ix, Iy
        2. 结构张量 M = [[ΣIx², ΣIxIy], [ΣIxIy, ΣIy²]]
           用高斯核卷积替代局部窗口求和（等价且更平滑）
        3. R = det(M) - k * trace(M)²
        4. 阈值 + 非极大值抑制

    输入:
        image: 灰度图像 (H, W) uint8
        k: Harris 常数 (0.04-0.06)
        threshold_ratio: R > ratio * max(R)
        window_size: NMS 半径

    输出:
        corners: (N, 2) 角点坐标 [y, x]
    """
    img = image.astype(np.float64)

    # 1. Sobel 梯度 (使用向量化卷积)
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    ix = convolve2d(img, sobel_x, 'reflect')
    iy = convolve2d(img, sobel_y, 'reflect')

    # 2. 梯度乘积
    ixx = ix * ix
    iyy = iy * iy
    ixy = ix * iy

    # 3. 局部窗口求和 (用高斯核卷积代替逐像素循环)
    gauss = generate_gaussian_kernel(window_size, sigma=window_size / 2.0)
    sxx = convolve2d(ixx, gauss, 'reflect')
    syy = convolve2d(iyy, gauss, 'reflect')
    sxy = convolve2d(ixy, gauss, 'reflect')

    # 4. Harris 响应
    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    r = det_m - k * trace_m * trace_m

    # 5. 阈值 + 非极大值抑制
    threshold = threshold_ratio * np.max(r)
    h, w = r.shape
    corners = []
    nms_r = 3
    for i in range(nms_r, h - nms_r):
        for j in range(nms_r, w - nms_r):
            if r[i, j] > threshold and r[i, j] == np.max(r[i - nms_r:i + nms_r + 1, j - nms_r:j + nms_r + 1]):
                corners.append([i, j])

    return np.array(corners, dtype=np.int32)


def fast_corners(image: np.ndarray, n: int = 12, threshold: int = 30) -> np.ndarray:
    """
    FAST 角点检测

    原理:
        检查半径 3 圆周上 16 个像素，若 N 个连续像素均比中心亮/暗
        超过 threshold，则该点为角点。

    输入:
        image: 灰度图像 (H, W) uint8
        n: 连续像素数阈值
        threshold: 亮度差阈值

    输出:
        corners: (N, 2) [y, x]
    """
    h, w = image.shape
    offsets = [(0, 3), (1, 3), (2, 2), (3, 1),
               (3, 0), (3, -1), (2, -2), (1, -3),
               (0, -3), (-1, -3), (-2, -2), (-3, -1),
               (-3, 0), (-3, 1), (-2, 2), (-1, 3)]

    corners = []
    for i in range(3, h - 3):
        for j in range(3, w - 3):
            center = int(image[i, j])
            circle = [int(image[i + dy, j + dx]) for dy, dx in offsets]
            brighter = [v > center + threshold for v in circle]
            darker = [v < center - threshold for v in circle]
            if _has_n_contiguous(brighter, n) or _has_n_contiguous(darker, n):
                corners.append([i, j])

    return np.array(corners, dtype=np.int32) if corners else np.zeros((0, 2), dtype=np.int32)


def _has_n_contiguous(values: list, n: int) -> bool:
    """环形布尔列表中是否有 n 个连续 True。"""
    doubled = values + values
    count = 0
    for v in doubled:
        if v:
            count += 1
            if count >= n:
                return True
        else:
            count = 0
    return False


def simplified_orb_describe(image: np.ndarray, keypoints: np.ndarray,
                            patch_size: int = 31) -> tuple:
    """
    简化 BRIEF 描述符

    原理:
        对每个关键点 patch 内，比较随机采样点对的亮度，生成 256-bit 二进制描述符。

    输入:
        image: 灰度图像 (H, W)
        keypoints: (N, 2) [y, x]
        patch_size: 描述符区域大小

    输出:
        valid_kps: (M, 2)
        descriptors: (M, 256) uint8
    """
    half = patch_size // 2
    h, w = image.shape

    np.random.seed(42)
    points_a = np.random.randint(0, patch_size, (256, 2))
    points_b = np.random.randint(0, patch_size, (256, 2))

    valid_kps = []
    descriptors = []

    for kp in keypoints:
        cy, cx = int(kp[0]), int(kp[1])
        if cy - half < 0 or cy + half >= h or cx - half < 0 or cx + half >= w:
            continue
        valid_kps.append([cy, cx])

        va = image[cy - half + points_a[:, 0], cx - half + points_a[:, 1]]
        vb = image[cy - half + points_b[:, 0], cx - half + points_b[:, 1]]
        desc = (va < vb).astype(np.uint8)
        descriptors.append(desc)

    if not valid_kps:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0, 256), dtype=np.uint8)

    return np.array(valid_kps, dtype=np.int32), np.array(descriptors, dtype=np.uint8)
