"""主窗口 —— 整合菜单栏、侧边栏、图像显示和参数面板。"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import numpy as np
import cv2

from modules import MODULE_REGISTRY
from utils import validate_image, safe_process, imwrite_unicode
from gui.display import ImageDisplay
from gui.panels import (
    BasicOpsPanel, GeometricPanel, FilterPanel, SegmentationPanel,
    MorphologyPanel, FeaturePanel, PyramidPanel, ComprehensivePanel
)


class MainWindow:
    """图像处理系统主窗口。"""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title('图像处理与计算机视觉综合系统')
        self.root.geometry('1200x750')
        self.root.minsize(1000, 650)

        self.current_image = None
        self.current_module = None
        self.panels = {}
        self._bind_click = False

        self._build_menu()
        self._build_layout()

    # ---------- 菜单栏 ----------
    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label='打开图像 (Ctrl+O)', command=self._open_image)
        file_menu.add_command(label='保存结果 (Ctrl+S)', command=self._save_result)
        file_menu.add_separator()
        file_menu.add_command(label='退出', command=self.root.quit)
        menubar.add_cascade(label='文件', menu=file_menu)

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label='关于', command=self._about)
        menubar.add_cascade(label='帮助', menu=help_menu)

        self.root.config(menu=menubar)
        self.root.bind('<Control-o>', lambda e: self._open_image())
        self.root.bind('<Control-s>', lambda e: self._save_result())

    # ---------- 主布局 ----------
    def _build_layout(self):
        # 顶部状态栏
        self.status_var = tk.StringVar(value='就绪 — 请打开一张图像')
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                              bd=1, relief=tk.SUNKEN, anchor=tk.W, padx=10, height=1)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # 左侧边栏
        sidebar = tk.Frame(self.root, width=180, bg='#f0f0f0')
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 2))
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text='功能模块', font=('Microsoft YaHei', 12, 'bold'),
                 bg='#f0f0f0').pack(pady=10)

        self.module_buttons = {}
        for key, (name, _) in MODULE_REGISTRY.items():
            btn = tk.Button(sidebar, text=name, width=20, height=1,
                            anchor='w', padx=10,
                            command=lambda k=key: self._switch_module(k))
            btn.pack(pady=2, padx=8, fill=tk.X)
            self.module_buttons[key] = btn

        # 右侧主区域
        right_frame = tk.Frame(self.root)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 图像显示区
        self.display = ImageDisplay(right_frame)
        self.display.pack(fill=tk.BOTH, expand=True, padx=5, pady=(5, 0))

        # 参数面板区 — 高度自适应内容
        panel_container = tk.Frame(right_frame)
        panel_container.pack(fill=tk.X, padx=5, pady=5)

        # 构建所有面板
        panel_classes = {
            'basic': BasicOpsPanel,
            'geometric': GeometricPanel,
            'filter': FilterPanel,
            'segmentation': SegmentationPanel,
            'morphology': MorphologyPanel,
            'feature': FeaturePanel,
            'pyramid': PyramidPanel,
            'comprehensive': ComprehensivePanel,
        }

        for key, cls in panel_classes.items():
            panel = cls(panel_container, on_apply=lambda p, k=key: self._apply(k, p))
            self.panels[key] = panel

        # 启动时默认显示模块1
        self._switch_module('basic')

        # 底部控制栏
        ctrl = tk.Frame(right_frame)
        ctrl.pack(fill=tk.X, padx=5, pady=(0, 5))
        tk.Button(ctrl, text='重置', command=self._reset, width=10).pack(side=tk.LEFT, padx=2)
        tk.Button(ctrl, text='保存结果', command=self._save_result, width=10).pack(side=tk.RIGHT, padx=2)

    # ---------- 模块切换 ----------
    def _switch_module(self, module_key: str):
        name, _ = MODULE_REGISTRY[module_key]
        self.current_module = module_key

        # 复位所有按钮颜色
        for btn in self.module_buttons.values():
            btn.config(bg='SystemButtonFace')
        self.module_buttons[module_key].config(bg='#4CAF50', fg='white')

        # 显示当前面板，隐藏其他
        for key, panel in self.panels.items():
            panel.pack_forget()
        self.panels[module_key].pack(fill=tk.X)

        # 绑定/解绑图像点击 (透视/仿射/区域生长需要)
        self._bind_click = module_key in ('geometric', 'segmentation')
        if self._bind_click:
            self.display.canvas.mpl_connect('button_press_event', self._on_canvas_click)

        self.status_var.set(f'当前模块: {name}')

    # ---------- 画布点击 ----------
    def _on_canvas_click(self, event):
        if event.xdata is None or event.ydata is None or not self._bind_click:
            return
        if self.current_module not in self.panels:
            return
        x, y = int(event.xdata), int(event.ydata)
        if self.current_image is not None:
            h, w = self.current_image.shape[:2]
            x, y = min(x, w - 1), min(y, h - 1)
        self.panels[self.current_module].on_image_click(x, y)

    # ---------- 文件操作 ----------
    def _open_image(self):
        path = filedialog.askopenfilename(
            title='选择图像',
            filetypes=[('图像文件', '*.jpg *.jpeg *.png *.bmp *.tiff *.tif'), ('所有文件', '*.*')]
        )
        if not path:
            return
        img = validate_image(path)
        if img is None:
            messagebox.showerror('错误', '无法读取图像文件，请检查文件格式。')
            return
        self.current_image = img
        self.display.show_original(img, f'原始图像 ({img.shape[1]}×{img.shape[0]})')
        self.display.show_result(np.zeros_like(img), '处理结果')
        h, w = img.shape[:2]
        self.status_var.set(f'已加载: {path.split("/")[-1]} ({w}×{h}, {img.shape[2] if img.ndim==3 else 1}通道)')

    def _save_result(self):
        if self.display._result_img is None:
            messagebox.showwarning('提示', '没有可保存的处理结果。')
            return
        path = filedialog.asksaveasfilename(
            title='保存结果',
            defaultextension='.png',
            filetypes=[('PNG 图像', '*.png'), ('JPEG 图像', '*.jpg'), ('所有文件', '*.*')]
        )
        if path:
            img = self.display._result_img
            if imwrite_unicode(path, img):
                messagebox.showinfo('成功', f'结果已保存至:\n{path}')
            else:
                messagebox.showerror('错误', '保存失败，请检查路径。')

    # ---------- 处理调度 ----------
    def _apply(self, module_key: str, params: dict):
        if self.current_image is None:
            messagebox.showwarning('提示', '请先打开一张图像。')
            return

        self.status_var.set('处理中...')
        self.root.update_idletasks()

        name, process_fn = MODULE_REGISTRY[module_key]

        def run():
            result = safe_process(process_fn, self.current_image, params)
            self.root.after(0, lambda: self._show_result(name, result, params))

        threading.Thread(target=run, daemon=True).start()

    def _show_result(self, name: str, result: dict, params: dict):
        if result['success']:
            data = result['result']
            img = data.get('result', data) if isinstance(data, dict) else data
            if isinstance(img, dict):
                img = img.get('result', self.current_image)
            self.display.show_result(img, f'{name} 结果')

            # 检查是否有中间步骤
            if isinstance(data, dict) and data.get('steps'):
                self.display.show_steps(data['steps'])

            # 显示额外信息
            if isinstance(data, dict) and data.get('info'):
                info = data['info']
                info_text = ' | '.join(f'{k}: {v}' for k, v in info.items())
                self.status_var.set(f'{name} 完成 — {info_text}')
            else:
                self.status_var.set(f'{name} 完成')
        else:
            messagebox.showerror('处理错误', result.get('error', '未知错误'))
            self.status_var.set(f'{name} 处理失败')

    def _reset(self):
        if self.current_module and self.current_module in self.panels:
            self.panels[self.current_module].reset()
        if self.current_image is not None:
            self.display.show_result(np.zeros_like(self.current_image), '处理结果')
        self.status_var.set('已重置 — 就绪')

    def _about(self):
        messagebox.showinfo('关于', '图像处理与计算机视觉综合系统\n\n'
                            '基于 Python + OpenCV + NumPy 实现\n'
                            '核心算法手动实现，不调用高级封装库\n\n'
                            '版本 1.0')

    def run(self):
        self.root.mainloop()
