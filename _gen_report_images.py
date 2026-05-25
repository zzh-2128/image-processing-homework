"""生成实验报告所需效果图"""
import os
import cv2
import numpy as np
from utils import validate_image, imwrite_unicode, ensure_grayscale

SAVE = r"E:\桌面\图像处理 课设\report_images"
os.makedirs(SAVE, exist_ok=True)

def save(name, img):
    """保存并返回相对路径引用"""
    p = os.path.join(SAVE, name)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=2)
    imwrite_unicode(p, img)
    return f"report_images/{name}"

img = validate_image(r"E:\桌面\图像处理 课设\banana.png")

# ---- M1: 基础操作 ----
from modules.basic_operations import process as basic_p
gray = ensure_grayscale(img)
save("m1_grayscale.png", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
r = basic_p(img, {'operation': 'histogram'})
save("m1_histeq.png", r['result'])
r = basic_p(img, {'operation': 'negative'})
save("m1_negative.png", r['result'])
r = basic_p(img, {'operation': 'info'})
# info just returns the same image with metadata, skip visual

# ---- M2: 几何变换 ----
from modules.geometric_transform import process as geom_p
r = geom_p(img, {'transform': 'rotate', 'angle': 30, 'interpolation': 'bilinear'})
save("m2_rotate.png", r['result'])
r = geom_p(img, {'transform': 'scale', 'scale_x': 0.5, 'scale_y': 0.5, 'interpolation': 'bilinear'})
save("m2_scale.png", r['result'])

# ---- M3: 滤波 ----
from modules.filter import process as filt_p
r = filt_p(img, {'noise_type': 'gaussian', 'noise_amount': 0.08, 'filter_type': 'gaussian', 'kernel_size': 5, 'sigma': 1.5})
save("m3_gaussian.png", r['result'])
r = filt_p(img, {'noise_type': 'salt_pepper', 'noise_amount': 0.05, 'filter_type': 'median', 'kernel_size': 5, 'sigma': 1.0})
save("m3_median.png", r['result'])
r = filt_p(img, {'noise_type': 'none', 'noise_amount': 0, 'filter_type': 'sobel', 'kernel_size': 3, 'sigma': 1.0})
save("m3_sobel.png", r['result'])
r = filt_p(img, {'noise_type': 'none', 'noise_amount': 0, 'filter_type': 'sharpen', 'kernel_size': 3, 'sigma': 1.0})
save("m3_sharpen.png", r['result'])

# ---- M4: 分割 ----
from modules.segmentation import process as seg_p
r = seg_p(img, {'method': 'otsu'})
save("m4_otsu.png", r['result'])
r = seg_p(img, {'method': 'canny', 'canny_low': 50, 'canny_high': 150})
save("m4_canny.png", r['result'])
r = seg_p(img, {'method': 'adaptive', 'block_size': 11, 'c': 2})
save("m4_adaptive.png", r['result'])

# ---- M5: 形态学 ----
from modules.morphology import process as morph_p
r = morph_p(img, {'operation': 'erode', 'kernel_size': 5, 'kernel_shape': 'rect', 'iterations': 1})
save("m5_erode.png", r['result'])
r = morph_p(img, {'operation': 'dilate', 'kernel_size': 5, 'kernel_shape': 'rect', 'iterations': 1})
save("m5_dilate.png", r['result'])
r = morph_p(img, {'operation': 'open', 'kernel_size': 5, 'kernel_shape': 'rect', 'iterations': 1})
save("m5_open.png", r['result'])
r = morph_p(img, {'operation': 'gradient', 'kernel_size': 3, 'kernel_shape': 'rect', 'iterations': 1})
save("m5_gradient.png", r['result'])

# ---- M6: 特征提取 ----
from modules.feature_extraction import process as feat_p
r = feat_p(img, {'detector': 'harris', 'harris_k': 0.04, 'harris_threshold': 0.01})
save("m6_harris.png", r['result'])
r = feat_p(img, {'detector': 'fast', 'fast_n': 12, 'fast_threshold': 40})
save("m6_fast.png", r['result'])
r = feat_p(img, {'detector': 'sift', 'max_keypoints': 100})
save("m6_sift.png", r['result'])

# ---- M7: 金字塔与融合 ----
from modules.pyramid_fusion import process as pyr_p
r = pyr_p(img, {'operation': 'gaussian_pyr', 'levels': 4})
save("m7_gaussian_pyr.png", r['result'])
r = pyr_p(img, {'operation': 'laplacian_pyr', 'levels': 4})
save("m7_laplacian_pyr.png", r['result'])

# ---- M8: 综合应用 ----
from modules.comprehensive_app import process as comp_p
params = {
    'steps': ['grayscale', 'gaussian_blur', 'canny_edge', 'otsu_binary', 'morph_open'],
    'step_params': {
        'gaussian_blur': {'sigma': 1.0},
        'canny_edge': {'low': 50, 'high': 150},
        'morph_open': {'size': 3},
    },
    'show_steps': True,
}
r = comp_p(img, params)
save("m8_pipeline_result.png", r['result'])
for i, s in enumerate(r['steps']):
    save(f"m8_step{i+1}_{s['name']}.png", s['image'])

print("All images generated!")
