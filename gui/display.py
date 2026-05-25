"""图像显示组件 —— Matplotlib 双图对比画布。"""

import tkinter as tk
import matplotlib
import matplotlib.font_manager as fm
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
import cv2

# ---- 配置 matplotlib 中文字体 ----
_CHINESE_FONT = None
_CANDIDATE_FONTS = ['Microsoft YaHei', 'SimHei', 'Microsoft JhengHei', 'STXihei']

for _fname in _CANDIDATE_FONTS:
    for _font in fm.fontManager.ttflist:
        if _font.name == _fname:
            _CHINESE_FONT = _font.fname
            break
    if _CHINESE_FONT:
        break

if _CHINESE_FONT:
    _font_prop = fm.FontProperties(fname=_CHINESE_FONT)
    matplotlib.rcParams['font.family'] = _font_prop.get_name()
else:
    _font_prop = None

matplotlib.rcParams['axes.unicode_minus'] = False


def _set_font(element, size=12):
    """为 matplotlib 文本对象设置中文字体属性。"""
    if _font_prop:
        element.set_fontproperties(_font_prop)
    element.set_fontsize(size)


class ImageDisplay(tk.Frame):
    """双图对比显示: 左=原图, 右=处理结果。"""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)

        self.figure = Figure(figsize=(8, 5), dpi=100)
        self.ax_orig = self.figure.add_subplot(1, 2, 1)
        self.ax_result = self.figure.add_subplot(1, 2, 2)

        _set_font(self.ax_orig.set_title('原始图像'), 12)
        _set_font(self.ax_result.set_title('处理结果'), 12)

        for ax in [self.ax_orig, self.ax_result]:
            ax.set_xticks([])
            ax.set_yticks([])

        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self)
        self.toolbar.update()

        self._orig_img = None
        self._result_img = None
        self._orig_title = '原始图像'
        self._result_title = '处理结果'

    def show_original(self, image: np.ndarray, title: str = None):
        """显示原始图像。"""
        self._orig_img = image
        if title:
            self._orig_title = title
        self._redraw()

    def show_result(self, image: np.ndarray, title: str = None):
        """显示处理结果。"""
        self._result_img = image
        if title:
            self._result_title = title
        self._redraw()

    def show_steps(self, steps: list):
        """显示步骤中间结果 (多图网格)。"""
        n = len(steps)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        self.figure.clear()

        for i, step in enumerate(steps):
            ax = self.figure.add_subplot(rows, cols, i + 1)
            img = step['image']
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            _set_font(ax.set_title(step.get('name', f'步骤{i+1}')), 9)
            ax.set_xticks([])
            ax.set_yticks([])

        self.figure.tight_layout()
        self.canvas.draw()
        # 将当前结果也保存为结果图
        if steps:
            self._result_img = steps[-1]['image']

    def _redraw(self):
        """重绘画布。"""
        self.ax_orig.clear()
        self.ax_result.clear()

        if self._orig_img is not None:
            if self._orig_img.ndim == 2:
                self.ax_orig.imshow(self._orig_img, cmap='gray')
            else:
                self.ax_orig.imshow(cv2.cvtColor(self._orig_img, cv2.COLOR_BGR2RGB))
        _set_font(self.ax_orig.set_title(self._orig_title), 12)
        self.ax_orig.set_xticks([])
        self.ax_orig.set_yticks([])

        if self._result_img is not None:
            if self._result_img.ndim == 2:
                self.ax_result.imshow(self._result_img, cmap='gray')
            else:
                self.ax_result.imshow(cv2.cvtColor(self._result_img, cv2.COLOR_BGR2RGB))
        _set_font(self.ax_result.set_title(self._result_title), 12)
        self.ax_result.set_xticks([])
        self.ax_result.set_yticks([])

        self.figure.tight_layout()
        self.canvas.draw()

    def clear(self):
        """清除显示。"""
        self._orig_img = None
        self._result_img = None
        for ax in [self.ax_orig, self.ax_result]:
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
        self.canvas.draw()

    def get_figure(self):
        return self.figure
