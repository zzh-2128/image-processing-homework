"""模块4: 图像分割 —— 阈值分割、边缘检测、区域分割。"""

import numpy as np
from core.convolution import convolve2d, generate_gaussian_kernel
from core.thresholding import otsu_threshold, adaptive_threshold, global_threshold
from utils import ensure_grayscale


def process(image: np.ndarray, params: dict) -> dict:
    """
    图像分割处理

    params:
        'method': str — 'otsu' | 'adaptive' | 'global' | 'canny' | 'sobel_edge' | 'region_grow'
        'threshold': int — 全局阈值 (0-255)
        'block_size': int — 自适应阈值块尺寸
        'c': int — 自适应阈值常数
        'canny_low': int — Canny 低阈值
        'canny_high': int — Canny 高阈值
        'seed': list — 区域生长种子点 [y, x]
        'region_threshold': int — 区域生长相似性阈值

    Returns:
        {'result': np.ndarray}
    """
    method = params.get('method', 'otsu')
    gray = ensure_grayscale(image)

    if method == 'otsu':
        best_t, binary = otsu_threshold(gray)
        result = _binary_to_display(binary)
    elif method == 'adaptive':
        block_size = params.get('block_size', 11)
        c_val = params.get('c', 2)
        binary = adaptive_threshold(gray, block_size, c_val)
        result = _binary_to_display(binary)
    elif method == 'global':
        t = params.get('threshold', 127)
        binary = global_threshold(gray, t)
        result = _binary_to_display(binary)
    elif method == 'canny':
        low = params.get('canny_low', 50)
        high = params.get('canny_high', 150)
        edges = _canny_edge(gray, low, high)
        result = _binary_to_display(edges)
    elif method == 'sobel_edge':
        edges = _sobel_edge(gray)
        result = _binary_to_display(edges)
    elif method == 'region_grow':
        seed = tuple(params.get('seed', [gray.shape[0] // 2, gray.shape[1] // 2]))
        thresh = params.get('region_threshold', 20)
        region = _region_growing(gray, seed, thresh)
        result = _binary_to_display(region.astype(np.uint8) * 255)
    else:
        result = image.copy()

    return {'result': result}


def _binary_to_display(binary: np.ndarray) -> np.ndarray:
    """将二值图转为三通道 BGR 用于显示。"""
    if len(binary.shape) == 2:
        return np.stack([binary, binary, binary], axis=2)
    return binary


def _sobel_edge(image: np.ndarray) -> np.ndarray:
    """
    Sobel 边缘检测 (手动实现)

    原理: 分别用 Gx 和 Gy 核卷积，梯度幅值 = sqrt(Gx² + Gy²)，
          然后阈值化为二值边缘图。
    """
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)

    gx = convolve2d(image.astype(np.float64), sobel_x, 'reflect')
    gy = convolve2d(image.astype(np.float64), sobel_y, 'reflect')
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    # 自动确定阈值
    threshold = np.mean(magnitude) * 1.5
    edges = np.zeros_like(magnitude, dtype=np.uint8)
    edges[magnitude > threshold] = 255
    return edges


def _canny_edge(image: np.ndarray, low: int, high: int) -> np.ndarray:
    """
    Canny 边缘检测 (手动实现完整流水线)

    原理:
        1. 高斯平滑 — 抑制噪声
        2. Sobel 梯度计算 — 获取幅值和方向
        3. 非极大值抑制 — 细化边缘
        4. 双阈值检测 — 区分强/弱边缘
        5. 边缘跟踪 (滞后阈值) — 连接弱边缘到强边缘

    输入:
        image: 灰度图像 (H, W)
        low, high: 双阈值

    输出:
        edges: 二值边缘图
    """
    # Step 1: 高斯平滑
    gauss = generate_gaussian_kernel(5, 1.4)
    smoothed = convolve2d(image.astype(np.float64), gauss, 'reflect')

    # Step 2: 梯度计算
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    gx = convolve2d(smoothed, sobel_x, 'reflect')
    gy = convolve2d(smoothed, sobel_y, 'reflect')
    mag = np.sqrt(gx ** 2 + gy ** 2)
    theta = np.arctan2(gy, gx)  # 方向

    # Step 3: 非极大值抑制
    h, w = mag.shape
    nms = np.zeros_like(mag)
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            q, r = _get_neighbors(mag, theta[i, j], i, j)
            if mag[i, j] >= q and mag[i, j] >= r:
                nms[i, j] = mag[i, j]

    # Step 4+5: 双阈值 + 滞后跟踪
    edges = np.zeros_like(nms, dtype=np.uint8)
    strong = 255
    weak = 75

    strong_i, strong_j = np.where(nms > high)
    weak_i, weak_j = np.where((nms >= low) & (nms <= high))

    edges[strong_i, strong_j] = strong
    edges[weak_i, weak_j] = weak

    # 边缘跟踪: 与强边缘相连的弱边缘提升为强边缘
    for ii in range(1, h - 1):
        for jj in range(1, w - 1):
            if edges[ii, jj] == weak:
                if np.any(edges[ii - 1:ii + 2, jj - 1:jj + 2] == strong):
                    edges[ii, jj] = strong
                else:
                    edges[ii, jj] = 0

    edges[edges != strong] = 0
    return edges


def _get_neighbors(mag: np.ndarray, angle: float, i: int, j: int) -> tuple:
    """根据梯度方向获取两个邻域像素 (用于 NMS)。"""
    angle = angle % np.pi
    # 0° (水平边缘)
    if (angle < np.pi / 8) or (angle >= 7 * np.pi / 8):
        return mag[i, j - 1], mag[i, j + 1]
    # 45°
    elif np.pi / 8 <= angle < 3 * np.pi / 8:
        return mag[i - 1, j + 1], mag[i + 1, j - 1]
    # 90° (垂直边缘)
    elif 3 * np.pi / 8 <= angle < 5 * np.pi / 8:
        return mag[i - 1, j], mag[i + 1, j]
    # 135°
    else:
        return mag[i - 1, j - 1], mag[i + 1, j + 1]


def _region_growing(image: np.ndarray, seed: tuple, threshold: int) -> np.ndarray:
    """
    区域生长分割 (手动实现)

    原理:
        从种子点开始，检查 4 邻域像素与当前区域均值的差值。
        若差值 < threshold，则将像素加入区域并更新均值。
        重复直到没有新像素可以加入。

    输入:
        image: 灰度图像
        seed: 种子点 (y, x)
        threshold: 相似性阈值 (灰度差)

    输出:
        region_mask: 布尔掩码
    """
    h, w = image.shape
    region = np.zeros((h, w), dtype=bool)
    sy, sx = seed
    if sy < 0 or sy >= h or sx < 0 or sx >= w:
        return region

    region[sy, sx] = True
    region_mean = float(image[sy, sx])
    region_size = 1

    # 使用队列进行 BFS 扩展
    from collections import deque
    queue = deque([(sy, sx)])
    visited = np.zeros((h, w), dtype=bool)
    visited[sy, sx] = True

    while queue:
        y, x = queue.popleft()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                visited[ny, nx] = True
                diff = abs(float(image[ny, nx]) - region_mean)
                if diff < threshold:
                    region[ny, nx] = True
                    queue.append((ny, nx))
                    region_size += 1
                    region_mean = region_mean + (float(image[ny, nx]) - region_mean) / region_size

    return region
