"""模块7: 图像金字塔与融合 —— 高斯金字塔、拉普拉斯金字塔、图像融合。"""

import numpy as np
import cv2
from core.pyramids import gaussian_pyramid, laplacian_pyramid, reconstruct_from_laplacian
from utils import ensure_grayscale, imread_unicode


def process(image: np.ndarray, params: dict) -> dict:
    """
    图像金字塔与融合处理

    params:
        'operation': str — 'gaussian_pyr' | 'laplacian_pyr' | 'blend'
        'levels': int — 金字塔层数 (2-6)
        'blend_image_path': str — 融合目标图像路径 (用于 blend)
        'blend_mode': str — 'simple' | 'pyramid' (金字塔融合)
        'alpha': float — 简单混合权重 (0-1)

    Returns:
        {'result': np.ndarray}
    """
    op = params.get('operation', 'gaussian_pyr')
    levels = min(params.get('levels', 4), 6)
    gray = ensure_grayscale(image)

    if op == 'gaussian_pyr':
        gp = gaussian_pyramid(gray, levels)
        result = _visualize_pyramid(gp)

    elif op == 'laplacian_pyr':
        gp = gaussian_pyramid(gray, levels)
        lp = laplacian_pyramid(gp)
        result = _visualize_pyramid(lp, normalize=True)

    elif op == 'blend':
        blend_path = params.get('blend_image_path', None)
        blend_mode = params.get('blend_mode', 'simple')
        alpha = params.get('alpha', 0.5)

        if blend_path:
            img2 = imread_unicode(blend_path)
            if img2 is not None:
                # 统一尺寸
                h, w = image.shape[:2]
                img2 = cv2.resize(img2, (w, h))
                gray2 = ensure_grayscale(img2)

                if blend_mode == 'pyramid':
                    result_gray = _pyramid_blend(gray, gray2, levels)
                else:
                    result_gray = np.clip(gray.astype(np.float64) * alpha +
                                          gray2.astype(np.float64) * (1 - alpha), 0, 255).astype(np.uint8)

                # 彩色融合 (逐通道金字塔混合)
                result = _pyramid_blend_color(image, img2, levels) if blend_mode == 'pyramid' else \
                         np.clip(image.astype(np.float64) * alpha + img2.astype(np.float64) * (1 - alpha),
                                 0, 255).astype(np.uint8)
            else:
                result = image.copy()
        else:
            result = image.copy()

    else:
        result = gray.copy()

    return {'result': result}


def _visualize_pyramid(pyramid: list, normalize: bool = False) -> np.ndarray:
    """将金字塔可视化拼接为一张图像。"""
    max_h = pyramid[0].shape[0]
    total_w = 0
    rows = []

    for i, level in enumerate(pyramid):
        if normalize:
            lv = np.clip((level - level.min()) / max(level.max() - level.min(), 1) * 255, 0, 255).astype(np.uint8)
        else:
            lv = np.clip(level, 0, 255).astype(np.uint8)

        if lv.shape[0] < max_h:
            lv = cv2.resize(lv, (int(lv.shape[1] * max_h / lv.shape[0]), max_h))

        if len(lv.shape) == 2:
            lv = np.stack([lv, lv, lv], axis=2)

        total_w += lv.shape[1]
        rows.append(lv)

    # 填充所有行到最大宽度
    result = []
    for r in rows:
        if r.shape[1] < total_w:
            pad = np.zeros((r.shape[0], total_w - r.shape[1], 3), dtype=np.uint8)
            r = np.hstack([r, pad])
        result.append(r)

    return np.vstack(result)


def _pyramid_blend(img1: np.ndarray, img2: np.ndarray, levels: int) -> np.ndarray:
    """
    图像金字塔融合 (手动实现)

    原理:
        1. 为两幅图像建立拉普拉斯金字塔
        2. 对掩码建立高斯金字塔
        3. 逐层加权混合: L_result[i] = mask[i] * L1[i] + (1-mask[i]) * L2[i]
        4. 从混合金字塔重建图像
    """
    gp1 = gaussian_pyramid(img1.astype(np.float64), levels)
    gp2 = gaussian_pyramid(img2.astype(np.float64), levels)
    lp1 = laplacian_pyramid(gp1)
    lp2 = laplacian_pyramid(gp2)

    # 掩码: 左半为 1, 右半为 0, 高斯平滑过渡
    h, w = img1.shape
    mask = np.zeros((h, w), dtype=np.float64)
    mask[:, :w // 2] = 1.0

    # 掩码高斯金字塔
    mask_gp = gaussian_pyramid(mask, levels)

    # 逐层混合
    blended_lp = []
    for l1, l2, m in zip(lp1, lp2, mask_gp):
        if m.shape != l1.shape[:2]:
            from core.pyramids import _upsample_2x
            m = _upsample_2x(m if m.ndim == 2 else m[:, :, 0], l1.shape[:2])
        blended = m * l1 + (1 - m) * l2
        blended_lp.append(blended)

    return reconstruct_from_laplacian(blended_lp)


def _pyramid_blend_color(img1: np.ndarray, img2: np.ndarray, levels: int) -> np.ndarray:
    """彩色图像逐通道金字塔融合。"""
    result = np.zeros_like(img1)
    for c in range(3):
        result[:, :, c] = _pyramid_blend(img1[:, :, c].astype(float),
                                         img2[:, :, c].astype(float), levels)
    return result
