# 图像处理与计算机视觉综合系统

计算机视觉基础课程综合作业 —— 基于 Python 的手动算法实现图像处理系统，附带 Tkinter 交互界面。

## 功能模块

| 模块 | 说明 | 核心算法 |
|---|---|---|
| **基础操作** | 图像读写、通道分离/合并、灰度转换、属性查询 | 手动加权灰度 (Y = 0.299R + 0.587G + 0.114B) |
| **几何变换** | 缩放、平移、旋转、仿射、透视变换 | 最近邻 / 双线性 / 双三次插值 |
| **滤波增强** | 高斯噪声/椒盐噪声、均值/高斯/中值滤波、锐化 | 手动二维卷积 (NumPy 向量化) |
| **图像分割** | 阈值分割、边缘检测 (Sobel/Canny/Laplacian)、区域生长 | 向量化 Otsu、积分图加速自适应阈值 |
| **形态学** | 腐蚀、膨胀、开/闭运算、形态学梯度 | NumPy 向量化结构元素遍历 |
| **特征提取** | Harris/FAST 角点检测、SIFT/SURF、ORB 描述符 | 向量化 Harris/FAST、简化的 ORB |
| **金字塔融合** | 高斯金字塔、拉普拉斯金字塔、多尺度图像融合 | 手动升降采样 + 差分 |
| **综合应用** | 自由组合处理流水线，支持步骤自定义 | — |

## 项目结构

```
├── main.py                  # 主入口
├── utils.py                 # 工具函数 (图像读写、参数验证)
├── core/                    # 核心算法 (手动实现)
│   ├── convolution.py       #   二维卷积
│   ├── interpolation.py     #   插值算法
│   ├── thresholding.py      #   阈值分割
│   ├── morphology_ops.py    #   形态学操作
│   ├── features.py          #   特征提取
│   └── pyramids.py          #   图像金字塔
├── modules/                 # 处理模块 (调用 core 层)
├── gui/                     # Tkinter 图形界面
└── report_images/           # 实验报告效果图
```

## 环境配置

```bash
conda env create -f environment.yml
conda activate image-processing
```

或手动安装：

```bash
pip install opencv-python numpy matplotlib Pillow
```

## 运行

```bash
python main.py
```

## 设计原则

- **手动实现核心算法**：卷积、插值、阈值分割、形态学操作、特征提取等均基于数学原理手动实现，不调用 OpenCV 高级封装
- **NumPy 向量化**：消除 Python 级像素循环，性能提升 50-100x
- **中文路径支持**：通过 `np.fromfile` + `cv2.imdecode` 绕过 OpenCV 的 Unicode 缺陷
