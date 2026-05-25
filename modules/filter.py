"""模块3: 图像增强与滤波 —— 噪声添加、平滑滤波、锐化滤波。"""

import numpy as np
from core.convolution import (
    convolve2d, generate_gaussian_kernel, generate_mean_kernel,
    generate_laplacian_kernel, generate_sobel_x_kernel, generate_sobel_y_kernel
)


def process(image: np.ndarray, params: dict) -> dict:
    """
    图像增强与滤波处理

    params:
        'noise_type': str — 'gaussian' | 'salt_pepper' | 'none'
        'noise_amount': float — 噪声强度 (0-1)
        'filter_type': str — 'mean' | 'gaussian' | 'median' | 'sharpen' | 'sobel' | 'laplacian'
        'kernel_size': int — 核尺寸 (奇数, 3-31)
        'sigma': float — 高斯核标准差

    Returns:
        {'result': np.ndarray, 'intermediate': {'noisy': np.ndarray}}
    """
    noise_type = params.get('noise_type', 'none')
    noise_amount = params.get('noise_amount', 0.05)
    filter_type = params.get('filter_type', 'gaussian')
    kernel_size = params.get('kernel_size', 3)
    sigma = params.get('sigma', 1.0)
    intermediate = {}

    if len(image.shape) == 3:
        gray = image[:, :, 0].copy()
    else:
        gray = image.copy()

    # 1. 添加噪声
    if noise_type == 'gaussian':
        noisy = _add_gaussian_noise(gray, noise_amount)
    elif noise_type == 'salt_pepper':
        noisy = _add_salt_pepper_noise(gray, noise_amount)
    else:
        noisy = gray.copy()

    intermediate['noisy'] = noisy

    # 2. 应用滤波
    if filter_type == 'mean':
        kernel = generate_mean_kernel(kernel_size)
        filtered = convolve2d(noisy, kernel, 'reflect')
    elif filter_type == 'gaussian':
        kernel = generate_gaussian_kernel(kernel_size, sigma)
        filtered = convolve2d(noisy, kernel, 'reflect')
    elif filter_type == 'median':
        filtered = _median_filter(noisy, kernel_size)
    elif filter_type == 'sharpen':
        kernel = generate_laplacian_kernel()
        filtered = convolve2d(noisy, kernel, 'reflect')
    elif filter_type == 'sobel':
        gx = generate_sobel_x_kernel()
        gy = generate_sobel_y_kernel()
        grad_x = convolve2d(noisy.astype(np.float64), gx, 'reflect')
        grad_y = convolve2d(noisy.astype(np.float64), gy, 'reflect')
        filtered = np.sqrt(grad_x ** 2 + grad_y ** 2)
    elif filter_type == 'laplacian':
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
        filtered = convolve2d(noisy.astype(np.float64), kernel, 'reflect')
        filtered = np.abs(filtered)
    else:
        filtered = noisy.copy()

    filtered = np.clip(filtered, 0, 255).astype(np.uint8)

    if len(image.shape) == 3:
        result = image.copy()
        for c in range(3):
            if filter_type == 'median':
                result[:, :, c] = _median_filter(noisy if c == 0 else image[:, :, c], kernel_size)
            else:
                pass
        # 对彩色图的灰度处理结果，转回 BGR 显示
        result = image.copy()
        # 整体处理灰度通道
        result[:, :, 0] = filtered
        result[:, :, 1] = filtered
        result[:, :, 2] = filtered
    else:
        result = filtered

    return {'result': result, 'intermediate': intermediate}


def _add_gaussian_noise(image: np.ndarray, amount: float) -> np.ndarray:
    """
    添加高斯噪声

    原理: 对每个像素叠加服从 N(0, σ²) 的随机值，σ = amount * 255。
          使用 Box-Muller 变换生成正态分布随机数。
    """
    sigma = amount * 255
    noise = np.random.normal(0, sigma, image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _add_salt_pepper_noise(image: np.ndarray, amount: float) -> np.ndarray:
    """
    添加椒盐噪声

    原理: 随机选取 amount 比例的像素，一半置为 0 (椒)，一半置为 255 (盐)。
    """
    noisy = image.copy()
    total = image.size
    n_salt = int(total * amount / 2)
    n_pepper = int(total * amount / 2)
    h, w = image.shape

    # 盐 (白点)
    salt_y = np.random.randint(0, h, n_salt)
    salt_x = np.random.randint(0, w, n_salt)
    noisy[salt_y, salt_x] = 255

    # 椒 (黑点)
    pepper_y = np.random.randint(0, h, n_pepper)
    pepper_x = np.random.randint(0, w, n_pepper)
    noisy[pepper_y, pepper_x] = 0

    return noisy


def _median_filter(image: np.ndarray, size: int) -> np.ndarray:
    """
    中值滤波 (手动实现)

    原理: 对每个像素，取邻域内所有像素的中值作为输出。
          对椒盐噪声特别有效。
    """
    half = size // 2
    h, w = image.shape
    padded = np.pad(image, ((half, half), (half, half)), mode='reflect')
    result = np.zeros((h, w), dtype=np.uint8)

    for i in range(h):
        for j in range(w):
            region = padded[i:i + size, j:j + size]
            result[i, j] = np.median(region)

    return result
