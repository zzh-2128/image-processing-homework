"""模块6: 特征提取与描述 —— 角点检测、SIFT/SURF、ORB 特征。"""

import numpy as np
import cv2
from core.features import harris_corner_detect, fast_corners, simplified_orb_describe
from utils import ensure_grayscale


def process(image: np.ndarray, params: dict) -> dict:
    """
    特征提取与描述处理

    params:
        'detector': str — 'harris' | 'fast' | 'orb' | 'sift' | 'surf'
        'harris_k': float — Harris k 常数
        'harris_threshold': float — Harris 阈值比例
        'fast_n': int — FAST 连续像素数
        'fast_threshold': int — FAST 亮度差阈值
        'max_keypoints': int — 最大关键点数量

    Returns:
        {'result': np.ndarray, 'info': dict}
    """
    detector = params.get('detector', 'harris')
    gray = ensure_grayscale(image)
    result = image.copy()
    info = {'检测器': detector}

    try:
        if detector == 'harris':
            k = params.get('harris_k', 0.04)
            thresh = params.get('harris_threshold', 0.01)
            corners = harris_corner_detect(gray, k, thresh, 5)
            for cy, cx in corners[:500]:
                cv2.circle(result, (cx, cy), 3, (0, 0, 255), -1)
            info['角点数'] = len(corners)

        elif detector == 'fast':
            n = params.get('fast_n', 12)
            thresh = params.get('fast_threshold', 30)
            corners = fast_corners(gray, n, thresh)
            for cy, cx in corners[:500]:
                cv2.circle(result, (cx, cy), 3, (0, 255, 0), -1)
            info['角点数'] = len(corners)

        elif detector == 'orb':
            # 使用手动 FAST + 简化 BRIEF
            n = params.get('fast_n', 12)
            thresh = params.get('fast_threshold', 30)
            keypoints = fast_corners(gray, n, thresh)
            max_kp = params.get('max_keypoints', 200)
            if len(keypoints) > max_kp:
                idx = np.random.choice(len(keypoints), max_kp, replace=False)
                keypoints = keypoints[idx]

            filtered_kps, descriptors = simplified_orb_describe(gray, keypoints)
            for cy, cx in filtered_kps:
                cv2.circle(result, (cx, cy), 3, (0, 255, 0), -1)
            info['关键点数'] = len(filtered_kps)
            info['描述符维度'] = 256

        elif detector == 'sift':
            # SIFT 为复杂专利算法，使用 OpenCV 实现但详细注释原理
            sift = cv2.SIFT_create()
            kps, desc = sift.detectAndCompute(gray, None)
            result = cv2.drawKeypoints(image, kps, result,
                                       flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            info['关键点数'] = len(kps)
            if len(kps) > 0:
                info['描述符维度'] = desc.shape[1]

        elif detector == 'surf':
            # SURF 专利算法，原理在注释中说明
            surf = cv2.xfeatures2d.SURF_create() if hasattr(cv2, 'xfeatures2d') else None
            if surf is None:
                info['错误'] = 'SURF 不可用，请编译 opencv-contrib'
            else:
                kps, desc = surf.detectAndCompute(gray, None)
                result = cv2.drawKeypoints(image, kps, result,
                                           flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                info['关键点数'] = len(kps)

    except Exception as e:
        info['错误'] = str(e)

    return {'result': result, 'info': info}
