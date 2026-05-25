"""模块1: 图像基础操作 —— 读取、存储、通道分离/合并、灰度转换、属性获取。"""

import numpy as np
import cv2
from utils import ensure_grayscale


def process(image: np.ndarray, params: dict) -> dict:
    """
    图像基础操作处理

    params:
        'operation': str — 操作类型
            'grayscale'   — 灰度转换
            'split'       — 通道分离 (B, G, R)
            'info'        — 图像属性信息
            'negative'    — 负片效果
            'histogram'   — 直方图均衡 (手动)
            'flip_h'      — 水平翻转
            'flip_v'      — 垂直翻转

    Returns:
        {'result': np.ndarray, 'info': dict}
    """
    op = params.get('operation', 'grayscale')
    result = image.copy()
    info = {}

    h, w = image.shape[:2]
    info['尺寸'] = f'{w} × {h}'
    info['通道数'] = image.shape[2] if len(image.shape) == 3 else 1
    info['数据类型'] = str(image.dtype)

    if op == 'grayscale':
        result = cv2.cvtColor(ensure_grayscale(image), cv2.COLOR_GRAY2BGR)
        info['操作'] = '灰度转换 (Y = 0.299R + 0.587G + 0.114B)'

    elif op == 'split':
        # 手动通道分离 (BGR 顺序)
        if len(image.shape) == 3:
            b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
            # 将每个通道显示为三通道灰度图
            info['B通道均值'] = f'{np.mean(b):.2f}'
            info['G通道均值'] = f'{np.mean(g):.2f}'
            info['R通道均值'] = f'{np.mean(r):.2f}'
            # 返回拼接显示: B | G | R
            b_disp = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
            g_disp = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            r_disp = cv2.cvtColor(r, cv2.COLOR_GRAY2BGR)
            result = np.hstack([b_disp, g_disp, r_disp])
            info['操作'] = '通道分离 (B | G | R)'
        else:
            info['操作'] = '灰度图只有单通道'

    elif op == 'info':
        info['最小值'] = int(np.min(image))
        info['最大值'] = int(np.max(image))
        info['均值'] = f'{np.mean(image):.2f}'
        info['标准差'] = f'{np.std(image):.2f}'
        info['操作'] = '图像属性'

    elif op == 'negative':
        result = 255 - image
        info['操作'] = '负片变换'

    elif op == 'histogram':
        # 手动直方图均衡
        gray = ensure_grayscale(image)
        result_gray = _histogram_equalize(gray)
        result = cv2.cvtColor(result_gray, cv2.COLOR_GRAY2BGR)
        info['操作'] = '直方图均衡化 (手动实现)'

    elif op == 'flip_h':
        result = image[:, ::-1]
        info['操作'] = '水平翻转'

    elif op == 'flip_v':
        result = image[::-1, :]
        info['操作'] = '垂直翻转'

    return {'result': result, 'info': info}


def _histogram_equalize(gray: np.ndarray) -> np.ndarray:
    """
    直方图均衡化 (手动实现)

    原理:
        1. 计算累积分布函数 (CDF)
        2. CDF 归一化后映射到 0-255
        3. 用映射表替换每个像素值
    """
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    cdf = np.cumsum(hist)
    cdf_normalized = (cdf - cdf.min()) / (cdf.max() - cdf.min()) * 255
    cdf_normalized = cdf_normalized.astype(np.uint8)
    return cdf_normalized[gray]
