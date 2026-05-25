"""形态学操作 —— NumPy 向量化实现，消除 Python 级循环。"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _structuring_element(size: int, shape: str = 'rect') -> np.ndarray:
    """生成结构元素 (SE)。shape: 'rect' | 'cross' | 'ellipse'"""
    if shape == 'rect':
        return np.ones((size, size), dtype=bool)
    elif shape == 'cross':
        se = np.zeros((size, size), dtype=bool)
        center = size // 2
        se[center, :] = True
        se[:, center] = True
        return se
    elif shape == 'ellipse':
        se = np.zeros((size, size), dtype=bool)
        center = size // 2
        radius = center
        yy, xx = np.meshgrid(np.arange(size) - center, np.arange(size) - center, indexing='ij')
        se = (xx ** 2 + yy ** 2) <= radius ** 2
        return se
    return np.ones((size, size), dtype=bool)


def erode(image: np.ndarray, kernel_size: int = 3,
          kernel_shape: str = 'rect', iterations: int = 1) -> np.ndarray:
    """
    腐蚀操作 (向量化实现)

    原理: 用滑动窗口提取邻域，SE 覆盖区域内全部为 255 才保留。
          向量化: 将 SE 展开为布尔掩码检查窗口内所有 SE 像素。

    输入:
        image: 二值图像 (H, W)，值为 0 或 255
        kernel_size: 结构元素尺寸 (奇数)
        kernel_shape: 结构元素形状
        iterations: 迭代次数

    输出:
        eroded: 腐蚀后二值图像
    """
    se = _structuring_element(kernel_size, kernel_shape)
    half = kernel_size // 2
    binary = (image > 0)

    for _ in range(iterations):
        h, w = binary.shape
        padded = np.pad(binary, half, mode='constant', constant_values=False)

        # 向量化提取窗口 (H, W, kH, kW)
        windows = sliding_window_view(padded, (kernel_size, kernel_size))[:h, :w]

        # SE 区域外视为通过: ~se_4d | windows, 然后 all
        se_4d = se.reshape(1, 1, kernel_size, kernel_size)
        new = np.all(~se_4d | windows, axis=(2, 3))
        binary = new

    return binary.astype(np.uint8) * 255


def dilate(image: np.ndarray, kernel_size: int = 3,
           kernel_shape: str = 'rect', iterations: int = 1) -> np.ndarray:
    """
    膨胀操作 (向量化实现)

    原理: SE 覆盖区域任一像素为 255 则输出 255。
          向量化: 用 any 替代逐像素检查。

    输入:
        image: 二值图像 (H, W)
        kernel_size: 结构元素尺寸 (奇数)
        kernel_shape: 结构元素形状
        iterations: 迭代次数

    输出:
        dilated: 膨胀后二值图像
    """
    se = _structuring_element(kernel_size, kernel_shape)
    half = kernel_size // 2
    binary = (image > 0)

    for _ in range(iterations):
        h, w = binary.shape
        padded = np.pad(binary, half, mode='constant', constant_values=False)

        # 向量化提取窗口 (H, W, kH, kW)
        windows = sliding_window_view(padded, (kernel_size, kernel_size))[:h, :w]

        # SE 区域内任一为 True 即可
        se_4d = se.reshape(1, 1, kernel_size, kernel_size)
        new = np.any(se_4d & windows, axis=(2, 3))
        binary = new

    return binary.astype(np.uint8) * 255


def morphological_open(image: np.ndarray, kernel_size: int = 3,
                       kernel_shape: str = 'rect') -> np.ndarray:
    """开运算 = 先腐蚀后膨胀。"""
    return dilate(erode(image, kernel_size, kernel_shape), kernel_size, kernel_shape)


def morphological_close(image: np.ndarray, kernel_size: int = 3,
                        kernel_shape: str = 'rect') -> np.ndarray:
    """闭运算 = 先膨胀后腐蚀。"""
    return erode(dilate(image, kernel_size, kernel_shape), kernel_size, kernel_shape)


def morphological_gradient(image: np.ndarray, kernel_size: int = 3,
                           kernel_shape: str = 'rect') -> np.ndarray:
    """形态学梯度 = 膨胀 - 腐蚀。"""
    d = dilate(image, kernel_size, kernel_shape).astype(np.int16)
    e = erode(image, kernel_size, kernel_shape).astype(np.int16)
    return np.clip(d - e, 0, 255).astype(np.uint8)
