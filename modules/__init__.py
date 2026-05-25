"""处理模块注册表 —— 每个模块暴露 process(image, params) -> dict 接口。"""

from modules import basic_operations
from modules import geometric_transform
from modules import filter as filter_module
from modules import segmentation
from modules import morphology
from modules import feature_extraction
from modules import pyramid_fusion
from modules import comprehensive_app

MODULE_REGISTRY = {
    'basic':          ('模块1: 图像基础操作', basic_operations.process),
    'geometric':      ('模块2: 图像几何变换', geometric_transform.process),
    'filter':         ('模块3: 图像增强与滤波', filter_module.process),
    'segmentation':   ('模块4: 图像分割', segmentation.process),
    'morphology':     ('模块5: 形态学操作', morphology.process),
    'feature':        ('模块6: 特征提取与描述', feature_extraction.process),
    'pyramid':        ('模块7: 图像金字塔与融合', pyramid_fusion.process),
    'comprehensive':  ('模块8: 综合应用', comprehensive_app.process),
}
