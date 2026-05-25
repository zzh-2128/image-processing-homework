"""模块5: 形态学操作 —— 腐蚀、膨胀、开运算、闭运算、形态学梯度。"""

import numpy as np
from core.morphology_ops import erode, dilate, morphological_open, morphological_close, morphological_gradient
from utils import ensure_binary


def process(image: np.ndarray, params: dict) -> dict:
    """
    形态学操作处理

    params:
        'operation': str — 'erode' | 'dilate' | 'open' | 'close' | 'gradient'
        'kernel_size': int — 结构元素尺寸 (奇数, 3-15)
        'kernel_shape': str — 结构元素形状 ('rect' | 'cross' | 'ellipse')
        'iterations': int — 迭代次数 (1-5)

    Returns:
        {'result': np.ndarray}
    """
    op = params.get('operation', 'erode')
    size = params.get('kernel_size', 3)
    shape = params.get('kernel_shape', 'rect')
    iters = params.get('iterations', 1)

    # 转为二值图像
    binary = ensure_binary(image, 127)

    if op == 'erode':
        result_bin = erode(binary, size, shape, iters)
    elif op == 'dilate':
        result_bin = dilate(binary, size, shape, iters)
    elif op == 'open':
        result_bin = morphological_open(binary, size, shape)
    elif op == 'close':
        result_bin = morphological_close(binary, size, shape)
    elif op == 'gradient':
        result_bin = morphological_gradient(binary, size, shape)
    else:
        result_bin = binary.copy()

    return {'result': np.stack([result_bin, result_bin, result_bin], axis=2)}
