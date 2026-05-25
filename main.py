"""图像处理与计算机视觉综合系统 —— 主入口。"""

import sys
import os

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui.app import MainWindow


def main():
    app = MainWindow()
    app.run()


if __name__ == '__main__':
    main()
