"""各模块参数面板 —— 每个模块一个 Panel 子类。"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from gui.widgets import LabeledSlider, LabeledEntry, LabeledCombobox
from modules.comprehensive_app import PIPELINE_STEPS


class ModulePanel(tk.Frame):
    """参数面板基类。"""
    module_name: str = '未命名模块'
    module_desc: str = ''

    def __init__(self, parent, on_apply: Callable[[dict], None], **kwargs):
        super().__init__(parent, **kwargs)
        self.on_apply = on_apply
        self._point_count = 0
        self._collected_points = []
        self._build_ui()

    def _build_ui(self):
        raise NotImplementedError

    def get_params(self) -> dict:
        raise NotImplementedError

    def reset(self):
        pass

    def on_image_click(self, x: int, y: int):
        """子类可重写以处理图像点击。"""
        pass


class BasicOpsPanel(ModulePanel):
    module_name = '模块1: 图像基础操作'
    module_desc = '图像读取、存储、通道分离、灰度转换、图像属性获取'

    def _build_ui(self):
        header = tk.Label(self, text=self.module_desc, fg='gray', wraplength=280)
        header.pack(fill=tk.X, pady=(5, 10))
        self.op_var = tk.StringVar(value='grayscale')
        ops = [
            ('灰度转换', 'grayscale'),
            ('通道分离 (B|G|R)', 'split'),
            ('图像属性', 'info'),
            ('负片效果', 'negative'),
            ('直方图均衡化', 'histogram'),
            ('水平翻转', 'flip_h'),
            ('垂直翻转', 'flip_v'),
        ]
        for text, val in ops:
            ttk.Radiobutton(self, text=text, variable=self.op_var, value=val).pack(anchor=tk.W)
        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def get_params(self):
        return {'operation': self.op_var.get()}


class GeometricPanel(ModulePanel):
    module_name = '模块2: 图像几何变换'
    module_desc = '缩放、平移、旋转、仿射变换、透视变换 —— 点击图像选点'

    def _build_ui(self):
        tk.Label(self, text=self.module_desc, fg='gray', wraplength=280).pack(fill=tk.X, pady=(5, 10))

        self.transform_var = tk.StringVar(value='scale')
        for text, val in [('缩放', 'scale'), ('平移', 'translate'), ('旋转', 'rotate'),
                          ('仿射变换 (3对点)', 'affine'), ('透视变换 (4对点)', 'perspective')]:
            ttk.Radiobutton(self, text=text, variable=self.transform_var, value=val,
                            command=self._on_transform_change).pack(anchor=tk.W)

        self.params_frame = tk.Frame(self)
        self.params_frame.pack(fill=tk.X, pady=5)

        self.method_combo = LabeledCombobox(self, '插值方法:', ['nearest', 'bilinear'], 'bilinear')
        self.method_combo.pack(fill=tk.X, pady=2)

        self.point_label = tk.Label(self, text='未选点', fg='blue')
        self.point_label.pack()
        tk.Button(self, text='重置选点', command=self._reset_points, width=10).pack(pady=2)

        self._on_transform_change()
        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def _on_transform_change(self):
        for w in self.params_frame.winfo_children():
            w.destroy()
        t = self.transform_var.get()
        self._reset_points()

        if t == 'scale':
            self._entry_sx = LabeledEntry(self.params_frame, '缩放 X:', '1.0', 6)
            self._entry_sx.pack(fill=tk.X)
            self._entry_sy = LabeledEntry(self.params_frame, '缩放 Y:', '1.0', 6)
            self._entry_sy.pack(fill=tk.X)
        elif t == 'translate':
            self._entry_tx = LabeledEntry(self.params_frame, '平移 X(px):', '50', 6)
            self._entry_tx.pack(fill=tk.X)
            self._entry_ty = LabeledEntry(self.params_frame, '平移 Y(px):', '50', 6)
            self._entry_ty.pack(fill=tk.X)
        elif t == 'rotate':
            self._entry_angle = LabeledEntry(self.params_frame, '角度(度):', '45', 6)
            self._entry_angle.pack(fill=tk.X)

    def _reset_points(self):
        self._point_count = 0
        self._collected_points = []
        n = 3 if self.transform_var.get() == 'affine' else 4
        self.point_label.config(text=f'请点击图像选择 {n} 对点 (当前: 0/{n})')

    def on_image_click(self, x: int, y: int):
        t = self.transform_var.get()
        if t not in ('affine', 'perspective'):
            return
        need = 3 if t == 'affine' else 4
        self._collected_points.append([x, y])
        self._point_count += 1
        self.point_label.config(text=f'已选 {self._point_count}/{need} 对点: {self._collected_points}')
        if self._point_count >= need:
            self.on_apply(self.get_params())

    def get_params(self):
        params = {
            'transform': self.transform_var.get(),
            'interpolation': self.method_combo.get(),
        }
        t = self.transform_var.get()
        if t == 'scale':
            params['scale_x'] = self._entry_sx.get_float(1.0)
            params['scale_y'] = self._entry_sy.get_float(1.0)
        elif t == 'translate':
            params['tx'] = self._entry_tx.get_int(0)
            params['ty'] = self._entry_ty.get_int(0)
        elif t == 'rotate':
            params['angle'] = self._entry_angle.get_float(0)
        elif t in ('affine', 'perspective'):
            hw = 400
            if t == 'affine':
                src = [[0, 0], [hw, 0], [0, hw]] if len(self._collected_points) < 3 else self._collected_points[:3]
                dst = [[0, 0], [hw, 0], [0, hw]]
            else:
                src = [[0, 0], [hw, 0], [hw, hw], [0, hw]]
                if len(self._collected_points) >= 4:
                    dst = self._collected_points[:4]
                else:
                    dst = [[0, 0], [hw, 0], [hw, hw], [0, hw]]
            params['src_points'] = src
            params['dst_points'] = dst
            params['out_size'] = (hw, hw)
        return params


class FilterPanel(ModulePanel):
    module_name = '模块3: 图像增强与滤波'
    module_desc = '空间域滤波：噪声添加、平滑、锐化'

    def _build_ui(self):
        tk.Label(self, text=self.module_desc, fg='gray', wraplength=280).pack(fill=tk.X, pady=(5, 10))

        self.noise_combo = LabeledCombobox(self, '噪声类型:', ['none', 'gaussian', 'salt_pepper'], 'none')
        self.noise_combo.pack(fill=tk.X, pady=2)
        self.noise_slider = LabeledSlider(self, '噪声强度:', 0, 0.5, 0.05, 0.01)
        self.noise_slider.pack(fill=tk.X, pady=2)

        self.filter_combo = LabeledCombobox(self, '滤波类型:',
                                            ['gaussian', 'mean', 'median', 'sharpen', 'sobel', 'laplacian'], 'gaussian')
        self.filter_combo.pack(fill=tk.X, pady=2)
        self.kernel_slider = LabeledSlider(self, '核尺寸:', 3, 15, 3, 2)
        self.kernel_slider.pack(fill=tk.X, pady=2)
        self.sigma_slider = LabeledSlider(self, 'Sigma:', 0.1, 5.0, 1.0, 0.1)
        self.sigma_slider.pack(fill=tk.X, pady=2)

        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def get_params(self):
        return {
            'noise_type': self.noise_combo.get(),
            'noise_amount': self.noise_slider.get(),
            'filter_type': self.filter_combo.get(),
            'kernel_size': max(3, int(self.kernel_slider.get())),
            'sigma': self.sigma_slider.get(),
        }


class SegmentationPanel(ModulePanel):
    module_name = '模块4: 图像分割'
    module_desc = '阈值分割、边缘检测、区域分割'

    def _build_ui(self):
        tk.Label(self, text=self.module_desc, fg='gray', wraplength=280).pack(fill=tk.X, pady=(5, 10))

        self.method_combo = LabeledCombobox(self, '分割方法:',
                                            ['otsu', 'adaptive', 'global', 'canny', 'sobel_edge', 'region_grow'],
                                            'otsu', command=self._on_method_change)
        self.method_combo.pack(fill=tk.X, pady=2)

        self.detail_frame = tk.Frame(self)
        self.detail_frame.pack(fill=tk.X, pady=5)

        self._on_method_change('otsu')
        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def _on_method_change(self, method):
        for w in self.detail_frame.winfo_children():
            w.destroy()
        if method == 'global':
            self._t = LabeledSlider(self.detail_frame, '阈值:', 0, 255, 127, 1)
            self._t.pack(fill=tk.X)
        elif method == 'adaptive':
            self._bs = LabeledSlider(self.detail_frame, '块大小:', 3, 31, 11, 2)
            self._bs.pack(fill=tk.X)
            self._c = LabeledSlider(self.detail_frame, '常数 C:', 0, 20, 2, 1)
            self._c.pack(fill=tk.X)
        elif method == 'canny':
            self._cl = LabeledSlider(self.detail_frame, '低阈值:', 0, 200, 50, 1)
            self._cl.pack(fill=tk.X)
            self._ch = LabeledSlider(self.detail_frame, '高阈值:', 50, 255, 150, 1)
            self._ch.pack(fill=tk.X)
        elif method == 'region_grow':
            self._rt = LabeledSlider(self.detail_frame, '相似性阈值:', 1, 60, 20, 1)
            self._rt.pack(fill=tk.X)
            self._seed_label = tk.Label(self.detail_frame, text='种子点: 点击图像设置', fg='blue')
            self._seed_label.pack()
        self._collected_points = []
        self._point_count = 0

    def on_image_click(self, x: int, y: int):
        if self.method_combo.get() == 'region_grow':
            self._collected_points = [[y, x]]
            self._seed_label.config(text=f'种子点: ({x}, {y})')
            self.on_apply(self.get_params())

    def get_params(self):
        m = self.method_combo.get()
        p = {'method': m}
        if m == 'global':
            p['threshold'] = int(self._t.get())
        elif m == 'adaptive':
            p['block_size'] = max(3, int(self._bs.get()))
            p['c'] = int(self._c.get())
        elif m == 'canny':
            p['canny_low'] = int(self._cl.get())
            p['canny_high'] = int(self._ch.get())
        elif m == 'region_grow':
            p['region_threshold'] = int(self._rt.get())
            p['seed'] = self._collected_points[0] if self._collected_points else [200, 200]
        return p


class MorphologyPanel(ModulePanel):
    module_name = '模块5: 形态学操作'
    module_desc = '腐蚀、膨胀、开运算、闭运算、形态学梯度'

    def _build_ui(self):
        tk.Label(self, text=self.module_desc, fg='gray', wraplength=280).pack(fill=tk.X, pady=(5, 10))

        self.op_combo = LabeledCombobox(self, '操作:',
                                        ['erode', 'dilate', 'open', 'close', 'gradient'], 'erode')
        self.op_combo.pack(fill=tk.X, pady=2)

        self.size_slider = LabeledSlider(self, '核尺寸:', 3, 15, 3, 2)
        self.size_slider.pack(fill=tk.X, pady=2)

        self.shape_combo = LabeledCombobox(self, '核形状:', ['rect', 'cross', 'ellipse'], 'rect')
        self.shape_combo.pack(fill=tk.X, pady=2)

        self.iter_slider = LabeledSlider(self, '迭代次数:', 1, 5, 1, 1)
        self.iter_slider.pack(fill=tk.X, pady=2)

        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def get_params(self):
        return {
            'operation': self.op_combo.get(),
            'kernel_size': max(3, int(self.size_slider.get())),
            'kernel_shape': self.shape_combo.get(),
            'iterations': int(self.iter_slider.get()),
        }


class FeaturePanel(ModulePanel):
    module_name = '模块6: 特征提取与描述'
    module_desc = '角点检测 (Harris/FAST)、SIFT/SURF、ORB 特征'

    def _build_ui(self):
        tk.Label(self, text=self.module_desc, fg='gray', wraplength=280).pack(fill=tk.X, pady=(5, 10))

        self.detector_combo = LabeledCombobox(self, '检测器:',
                                              ['harris', 'fast', 'orb', 'sift'], 'harris',
                                              command=self._on_detector_change)
        self.detector_combo.pack(fill=tk.X, pady=2)

        self.detail_frame = tk.Frame(self)
        self.detail_frame.pack(fill=tk.X, pady=5)

        self._on_detector_change('harris')
        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def _on_detector_change(self, d):
        for w in self.detail_frame.winfo_children():
            w.destroy()
        if d == 'harris':
            self._hk = LabeledSlider(self.detail_frame, 'k 常数:', 0.01, 0.15, 0.04, 0.01)
            self._hk.pack(fill=tk.X)
            self._ht = LabeledSlider(self.detail_frame, '阈值比例:', 0.001, 0.1, 0.01, 0.001)
            self._ht.pack(fill=tk.X)
        elif d == 'fast':
            self._fn = LabeledSlider(self.detail_frame, '连续像素 N:', 9, 12, 12, 1)
            self._fn.pack(fill=tk.X)
            self._ft = LabeledSlider(self.detail_frame, '亮度阈值:', 10, 80, 30, 1)
            self._ft.pack(fill=tk.X)
        elif d == 'orb':
            self._fn2 = LabeledSlider(self.detail_frame, '连续像素 N:', 9, 12, 12, 1)
            self._fn2.pack(fill=tk.X)
            self._ft2 = LabeledSlider(self.detail_frame, '亮度阈值:', 10, 80, 30, 1)
            self._ft2.pack(fill=tk.X)
            self._mk = LabeledSlider(self.detail_frame, '最大关键点:', 50, 500, 200, 10)
            self._mk.pack(fill=tk.X)

    def get_params(self):
        d = self.detector_combo.get()
        p = {'detector': d}
        if d == 'harris':
            p['harris_k'] = self._hk.get()
            p['harris_threshold'] = self._ht.get()
        elif d == 'fast':
            p['fast_n'] = int(self._fn.get())
            p['fast_threshold'] = int(self._ft.get())
        elif d == 'orb':
            p['fast_n'] = int(self._fn2.get())
            p['fast_threshold'] = int(self._ft2.get())
            p['max_keypoints'] = int(self._mk.get())
        return p


class PyramidPanel(ModulePanel):
    module_name = '模块7: 图像金字塔与融合'
    module_desc = '高斯金字塔、拉普拉斯金字塔、图像融合'

    def _build_ui(self):
        tk.Label(self, text=self.module_desc, fg='gray', wraplength=280).pack(fill=tk.X, pady=(5, 10))

        self.op_combo = LabeledCombobox(self, '操作:',
                                        ['gaussian_pyr', 'laplacian_pyr', 'blend'], 'gaussian_pyr',
                                        command=self._on_op_change)
        self.op_combo.pack(fill=tk.X, pady=2)

        self.levels_slider = LabeledSlider(self, '金字塔层数:', 2, 6, 4, 1)
        self.levels_slider.pack(fill=tk.X, pady=2)

        self.blend_frame = tk.Frame(self)
        self.blend_frame.pack(fill=tk.X, pady=5)

        self._on_op_change('gaussian_pyr')
        tk.Button(self, text='应用', command=lambda: self.on_apply(self.get_params()),
                  bg='#4CAF50', fg='white', width=12).pack(pady=10)

    def _on_op_change(self, op):
        for w in self.blend_frame.winfo_children():
            w.destroy()
        if op == 'blend':
            self._blend_mode = LabeledCombobox(self.blend_frame, '融合模式:',
                                               ['simple', 'pyramid'], 'pyramid')
            self._blend_mode.pack(fill=tk.X, pady=2)
            self._alpha = LabeledSlider(self.blend_frame, '混合权重:', 0.0, 1.0, 0.5, 0.01)
            self._alpha.pack(fill=tk.X, pady=2)
            self._blend_path_var = tk.StringVar()
            tk.Label(self.blend_frame, text='第二张图像:', font=('', 8)).pack()
            tk.Button(self.blend_frame, text='选择融合图像', command=self._pick_blend_image, width=14).pack(pady=2)

    def _pick_blend_image(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title='选择融合图像',
            filetypes=[('图像文件', '*.jpg *.jpeg *.png *.bmp')]
        )
        if path:
            self._blend_path_var.set(path)

    def get_params(self):
        p = {
            'operation': self.op_combo.get(),
            'levels': int(self.levels_slider.get()),
        }
        if self.op_combo.get() == 'blend':
            p['blend_mode'] = self._blend_mode.get()
            p['alpha'] = self._alpha.get()
            p['blend_image_path'] = self._blend_path_var.get()
        return p


class ComprehensivePanel(ModulePanel):
    module_name = '模块8: 综合应用'
    module_desc = '自由组合流水线 — 勾选步骤并配置参数，按顺序执行'

    STEP_LABELS = {
        'grayscale': '灰度转换',
        'gaussian_blur': '高斯平滑',
        'canny_edge': 'Canny 边缘',
        'sobel_edge': 'Sobel 边缘',
        'otsu_binary': 'Otsu 二值化',
        'adaptive_binary': '自适应二值化',
        'global_binary': '固定阈值二值化',
        'erode': '腐蚀',
        'dilate': '膨胀',
        'morph_open': '开运算',
        'perspective': '透视校正',
        'harris_corner': 'Harris 角点',
        'fast_corner': 'FAST 角点',
        'hist_equalize': '直方图均衡',
        'negative': '负片',
        'laplacian_edge': '拉普拉斯边缘',
    }

    STEP_PARAMS = {
        'gaussian_blur': {'sigma': (0.1, 5.0, 1.0, 0.1)},
        'canny_edge': {'low': (0, 200, 50, 1), 'high': (50, 255, 150, 1)},
        'adaptive_binary': {'block_size': (3, 31, 11, 2), 'c': (0, 20, 2, 1)},
        'global_binary': {'threshold': (0, 255, 127, 1)},
        'erode': {'size': (3, 15, 3, 2), 'shape': ['rect', 'cross', 'ellipse']},
        'dilate': {'size': (3, 15, 3, 2), 'shape': ['rect', 'cross', 'ellipse']},
        'morph_open': {'size': (3, 15, 3, 2)},
        'harris_corner': {'k': (0.01, 0.15, 0.04, 0.01)},
        'fast_corner': {'n': (9, 12, 12, 1), 'threshold': (10, 80, 30, 1)},
    }

    def _build_ui(self):
        from functools import partial

        tk.Label(self, text='勾选处理步骤，按顺序执行:', fg='#333',
                 font=('', 9, 'bold')).pack(fill=tk.X, pady=(5, 3))

        # 可滚动画布
        canvas = tk.Canvas(self, height=220, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas)

        self.scroll_frame.bind('<Configure>',
            lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 绑定鼠标滚轮
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')
        canvas.bind('<Enter>', lambda e: canvas.bind_all('<MouseWheel>', _on_mousewheel))
        canvas.bind('<Leave>', lambda e: canvas.unbind_all('<MouseWheel>'))

        self.step_vars = {}
        self.step_widgets = {}

        for step in PIPELINE_STEPS:
            row = tk.Frame(self.scroll_frame, bd=1, relief=tk.SOLID)
            row.pack(fill=tk.X, pady=1, padx=2)

            var = tk.BooleanVar(value=False)
            self.step_vars[step] = var
            cb = tk.Checkbutton(row, text=self.STEP_LABELS.get(step, step),
                                variable=var, width=14, anchor='w',
                                command=partial(self._on_step_toggle, step))
            cb.pack(side=tk.LEFT, padx=(5, 10))

            # 参数子框架
            param_frame = tk.Frame(row)
            param_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=2)
            self.step_widgets[step] = {'frame': param_frame, 'widgets': {}}
            self._build_step_params(step, param_frame)

        # 按钮栏
        btn_row = tk.Frame(self)
        btn_row.pack(fill=tk.X, pady=(5, 0))
        self.show_steps_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(btn_row, text='显示中间步骤', variable=self.show_steps_var).pack(side=tk.LEFT)
        tk.Button(btn_row, text='应用全部', command=lambda: self.on_apply(self.get_params()),
                  bg='#FF5722', fg='white', width=12).pack(side=tk.RIGHT, padx=2)
        tk.Button(btn_row, text='重置', command=self._reset_all, width=8).pack(side=tk.RIGHT)

    def _build_step_params(self, step, parent):
        if step not in self.STEP_PARAMS:
            return
        specs = self.STEP_PARAMS[step]
        widgets = {}
        for name, spec in specs.items():
            if isinstance(spec, tuple) and len(spec) == 4:
                s = LabeledSlider(parent, name + ':', spec[0], spec[1], spec[2], spec[3])
            elif isinstance(spec, list):
                s = LabeledCombobox(parent, name + ':', spec, spec[0])
            else:
                continue
            s.pack(fill=tk.X)
            widgets[name] = s
        self.step_widgets[step]['widgets'] = widgets

    def _on_step_toggle(self, step):
        pass  # 参数区始终可见

    def _reset_all(self):
        for var in self.step_vars.values():
            var.set(False)

    def get_params(self):
        active_steps = [step for step, var in self.step_vars.items() if var.get()]
        step_params = {}
        for step in active_steps:
            sp = {}
            wg = self.step_widgets.get(step, {}).get('widgets', {})
            for name, widget in wg.items():
                val = widget.get()
                if isinstance(val, float) and val == int(val):
                    val = int(val)
                sp[name] = val

            # 透视校正特殊处理
            if step == 'perspective':
                sp['dst_points'] = [[0, 0], [300, 0], [300, 400], [0, 400]]
                sp['out_w'] = 300
                sp['out_h'] = 400

            step_params[step] = sp

        return {
            'steps': active_steps,
            'step_params': step_params,
            'show_steps': self.show_steps_var.get(),
        }
