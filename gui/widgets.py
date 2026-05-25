"""GUI 可复用控件 —— 标签滑块、标签输入框、标签下拉框等。"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional


class LabeledSlider(tk.Frame):
    """带标签和数值显示的滑块控件。"""

    def __init__(self, parent, label: str, from_: float, to: float,
                 default: float, resolution: float = 1.0,
                 command: Optional[Callable] = None, **kwargs):
        super().__init__(parent, **kwargs)
        self.var = tk.DoubleVar(value=default)

        tk.Label(self, text=label, width=12, anchor='w').pack(side=tk.LEFT, padx=(0, 5))
        self.scale = tk.Scale(self, from_=from_, to=to, resolution=resolution,
                              orient=tk.HORIZONTAL, variable=self.var,
                              command=lambda v: self._on_change(command),
                              length=180)
        self.scale.pack(side=tk.LEFT)
        self.value_label = tk.Label(self, text=str(default), width=6, anchor='w')
        self.value_label.pack(side=tk.LEFT, padx=(5, 0))

    def _on_change(self, cmd):
        val = self.var.get()
        if resolution := self.scale.cget('resolution') == 1.0:
            self.value_label.config(text=str(int(val)))
        else:
            self.value_label.config(text=f'{val:.1f}')
        if cmd:
            cmd(val)

    def get(self) -> float:
        return self.var.get()

    def set(self, value: float):
        self.var.set(value)
        self.value_label.config(text=str(value))


class LabeledEntry(tk.Frame):
    """带标签的输入框。"""

    def __init__(self, parent, label: str, default: str = '',
                 width: int = 10, **kwargs):
        super().__init__(parent, **kwargs)
        tk.Label(self, text=label, width=12, anchor='w').pack(side=tk.LEFT, padx=(0, 5))
        self.var = tk.StringVar(value=default)
        self.entry = tk.Entry(self, textvariable=self.var, width=width)
        self.entry.pack(side=tk.LEFT)

    def get(self) -> str:
        return self.var.get()

    def get_int(self, default: int = 0) -> int:
        try:
            return int(self.var.get())
        except ValueError:
            return default

    def get_float(self, default: float = 0.0) -> float:
        try:
            return float(self.var.get())
        except ValueError:
            return default


class LabeledCombobox(tk.Frame):
    """带标签的下拉选择框。"""

    def __init__(self, parent, label: str, values: list, default: str = '',
                 command: Optional[Callable] = None, **kwargs):
        super().__init__(parent, **kwargs)
        tk.Label(self, text=label, width=12, anchor='w').pack(side=tk.LEFT, padx=(0, 5))
        self.var = tk.StringVar(value=default)
        self.combo = ttk.Combobox(self, textvariable=self.var, values=values,
                                  state='readonly', width=18)
        self.combo.pack(side=tk.LEFT)
        if command:
            self.combo.bind('<<ComboboxSelected>>', lambda e: command(self.var.get()))

    def get(self) -> str:
        return self.var.get()

    def set(self, value: str):
        self.var.set(value)


class FilePicker(tk.Frame):
    """图像文件选择器。"""

    def __init__(self, parent, command: Optional[Callable] = None, **kwargs):
        super().__init__(parent, **kwargs)
        self.command = command
        self.var = tk.StringVar(value='(未选择图像)')
        tk.Label(self, text='当前文件:', width=8, anchor='w').pack(side=tk.LEFT)
        self.label = tk.Label(self, textvariable=self.var, anchor='w', fg='gray')
        self.label.pack(side=tk.LEFT, padx=(5, 5), fill=tk.X, expand=True)
        tk.Button(self, text='选择图像', command=self._pick).pack(side=tk.RIGHT)

    def _pick(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title='选择图像',
            filetypes=[('图像文件', '*.jpg *.jpeg *.png *.bmp *.tiff *.tif'), ('所有文件', '*.*')]
        )
        if path:
            self.var.set(path)
            if self.command:
                self.command(path)

    def get(self) -> str:
        return self.var.get()

    def set(self, path: str):
        self.var.set(path)
