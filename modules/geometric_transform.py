"""模块2: 图像几何变换 —— 缩放、平移、旋转、仿射变换、透视变换。"""

import numpy as np
from core.interpolation import backward_warp


def process(image: np.ndarray, params: dict) -> dict:
    """
    图像几何变换处理

    params:
        'transform': str — 'scale' | 'translate' | 'rotate' | 'affine' | 'perspective'
        'scale_x': float — X 方向缩放因子
        'scale_y': float — Y 方向缩放因子
        'tx': int — X 平移量
        'ty': int — Y 平移量
        'angle': float — 旋转角度 (度)
        'interpolation': str — 'nearest' | 'bilinear'

    Returns:
        {'result': np.ndarray}
    """
    transform = params.get('transform', 'scale')
    method = params.get('interpolation', 'bilinear')
    h, w = image.shape[:2]

    if transform == 'scale':
        sx = params.get('scale_x', 1.0)
        sy = params.get('scale_y', 1.0)
        out_h, out_w = int(h * sy), int(w * sx)
        M = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)
        M_inv = np.linalg.inv(M)
        result = backward_warp(image, M_inv, (out_h, out_w), method)

    elif transform == 'translate':
        tx = params.get('tx', 0)
        ty = params.get('ty', 0)
        M = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
        M_inv = np.linalg.inv(M)
        result = backward_warp(image, M_inv, (h, w), method)

    elif transform == 'rotate':
        angle = params.get('angle', 0)
        rad = np.radians(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        cx, cy = w / 2.0, h / 2.0

        # 平移至原点 → 旋转 → 平移回原位
        T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
        R = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]], dtype=np.float64)
        T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
        M = T2 @ R @ T1
        M_inv = np.linalg.inv(M)

        # 计算输出边界
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64).T
        transformed = M @ corners
        tx, ty = transformed[0] / transformed[2], transformed[1] / transformed[2]
        min_x, max_x = np.min(tx), np.max(tx)
        min_y, max_y = np.min(ty), np.max(ty)
        out_w = int(np.ceil(max_x - min_x))
        out_h = int(np.ceil(max_y - min_y))

        # 调整矩阵使所有点落入输出范围
        offset = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float64)
        M_final = offset @ M
        M_inv = np.linalg.inv(M_final)
        result = backward_warp(image, M_inv, (out_h, out_w), method)

    elif transform == 'affine':
        # 使用 3 对对应点手动解算仿射矩阵 (6 参数)
        h_img, w_img = image.shape[:2]
        src_pts = params.get('src_points', [[0, 0], [w_img - 1, 0], [0, h_img - 1]])
        dst_pts = params.get('dst_points', [[0, 0], [w_img - 1, 0], [0, h_img - 1]])
        M = _compute_affine_matrix(src_pts, dst_pts)
        M_inv = np.linalg.inv(M)
        out_w, out_h = params.get('out_size', (w_img, h_img))
        result = backward_warp(image, M_inv, (out_h, out_w), method)

    elif transform == 'perspective':
        # 使用 4 对对应点手动解算透视矩阵 (8 参数)
        h_img, w_img = image.shape[:2]
        src_pts = params.get('src_points',
                             [[0, 0], [w_img - 1, 0], [w_img - 1, h_img - 1], [0, h_img - 1]])
        dst_pts = params.get('dst_points',
                             [[0, 0], [w_img - 1, 0], [w_img - 1, h_img - 1], [0, h_img - 1]])
        M = _compute_perspective_matrix(src_pts, dst_pts)
        M_inv = np.linalg.inv(M)
        out_w, out_h = params.get('out_size', (w_img, h_img))
        result = backward_warp(image, M_inv, (out_h, out_w), method)

    else:
        result = image.copy()

    return {'result': result}


def _compute_affine_matrix(src: list, dst: list) -> np.ndarray:
    """
    手动计算仿射变换矩阵 (6 参数)

    原理:
        3 对对应点构建 6×6 线性方程组 Ax = b，
        解出仿射矩阵 6 个参数。

        [x' y' 1]^T = [[a, b, tx], [c, d, ty], [0, 0, 1]] · [x, y, 1]^T
    """
    A = []
    b = []
    for (sx, sy), (dx, dy) in zip(src, dst):
        A.append([sx, sy, 1, 0, 0, 0])
        A.append([0, 0, 0, sx, sy, 1])
        b.append(dx)
        b.append(dy)
    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    params = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.array([[params[0], params[1], params[2]],
                     [params[3], params[4], params[5]],
                     [0, 0, 1]], dtype=np.float64)


def _compute_perspective_matrix(src: list, dst: list) -> np.ndarray:
    """
    手动计算透视变换矩阵 (8 参数)

    原理:
        4 对对应点构建 8×8 线性方程组，使用齐次坐标。
        [x'·w, y'·w, w]^T = H · [x, y, 1]^T
        消去 w 得到两个方程，8 个方程解 8 个未知数。
    """
    A = []
    for (sx, sy), (dx, dy) in zip(src, dst):
        A.append([sx, sy, 1, 0, 0, 0, -dx * sx, -dx * sy])
        A.append([0, 0, 0, sx, sy, 1, -dy * sx, -dy * sy])
    A = np.array(A, dtype=np.float64)
    b = np.array([dx for (dx, _) in dst] + [dy for (_, dy) in dst], dtype=np.float64)
    h = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.array([[h[0], h[1], h[2]],
                     [h[3], h[4], h[5]],
                     [h[6], h[7], 1.0]], dtype=np.float64)
