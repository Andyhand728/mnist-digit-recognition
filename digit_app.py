"""手写数字画板，用 tkinter 做成窗口程序。

    python digit_app.py
    python digit_app.py --selftest test.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from preprocess import load_image, prepare_image, white_on_black

BASE_DIR = Path(__file__).resolve().parent
CANVAS_SIZE = 280
DEFAULT_BRUSH = 18


def resource_path(name: str) -> Path:
    """兼容 PyInstaller 单文件模式的资源路径。"""
    root = Path(getattr(sys, "_MEIPASS", BASE_DIR))
    return root / name


def selftest(image_path: str):
    from predict import load_predictor
    predictor = load_predictor(resource_path("mnist_cnn.onnx"))
    tensor = prepare_image(load_image(image_path))
    if tensor is None:
        raise SystemExit("图片中没有检测到数字")
    probs = predictor(tensor)
    top = np.argsort(probs)[::-1][:3]
    print(json.dumps({"image": image_path,
                      "results": [[int(i), float(probs[i])] for i in top]},
                     ensure_ascii=False))


class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别")
        self.root.geometry("820x560")
        self.root.resizable(False, False)
        self.root.configure(bg="#f4f6fa")

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.last = None
        self.brush = DEFAULT_BRUSH
        self.predictor = None
        self.model_path = resource_path("mnist_cnn.onnx")
        if not self.model_path.exists():
            self.model_path = BASE_DIR / "mnist_cnn_model.pth"

        self._build_ui()
        self._set_status()

    def _build_ui(self):
        import tkinter as tk
        from tkinter import ttk, messagebox
        self.tk, self.ttk, self.messagebox = tk, ttk, messagebox

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Microsoft YaHei", 11), padding=6)
        style.configure("TLabel", font=("Microsoft YaHei", 11), background="#f4f6fa")
        style.configure("Title.TLabel", font=("Microsoft YaHei", 18, "bold"),
                        foreground="#1f2937")
        style.configure("Hint.TLabel", font=("Microsoft YaHei", 10),
                        foreground="#6b7280")

        main = ttk.Frame(self.root, padding=16)
        main.pack(fill="both", expand=True)

        title = ttk.Label(main, text="手写数字识别", style="Title.TLabel")
        title.pack(anchor="w", pady=(0, 14))

        body = ttk.Frame(main)
        body.pack(fill="both", expand=True)

        # 左侧画板
        left = ttk.Frame(body)
        left.pack(side="left", padx=(0, 20))
        self.canvas = tk.Canvas(left, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="black", highlightthickness=2,
                                highlightbackground="#cbd5e1", cursor="cross")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill="x", pady=12)
        ttk.Button(btn_row, text="识别", command=self.recognize).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="清空", command=self.clear).pack(side="left", padx=6)
        ttk.Button(btn_row, text="打开图片", command=self.open_image).pack(side="left", padx=6)
        ttk.Button(btn_row, text="退出", command=self.root.destroy).pack(side="left", padx=6)

        brush_row = ttk.Frame(left)
        brush_row.pack(fill="x")
        ttk.Label(brush_row, text="笔粗细").pack(side="left")
        self.brush_var = tk.IntVar(value=DEFAULT_BRUSH)
        ttk.Scale(brush_row, from_=8, to=32, orient="horizontal",
                  variable=self.brush_var, command=self.on_brush).pack(side="left",
                                                                      fill="x", expand=True, padx=8)

        # 右侧结果
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        result_box = ttk.LabelFrame(right, text="识别结果", padding=16)
        result_box.pack(fill="x")
        mid = ttk.Frame(result_box)
        mid.pack(fill="x")
        self.digit_label = tk.Label(mid, text="?", font=("Consolas", 92, "bold"),
                                    fg="#2563eb", bg="#f4f6fa", width=2)
        self.digit_label.pack(side="left", padx=(10, 24))
        self.conf_label = tk.Label(mid, text="等待输入", font=("Microsoft YaHei", 14),
                                   fg="#374151", bg="#f4f6fa", justify="left")
        self.conf_label.pack(side="left", anchor="w")

        top_box = ttk.LabelFrame(right, text="候选数字", padding=14)
        top_box.pack(fill="x", pady=14)
        self.bars = []
        for _ in range(3):
            row = ttk.Frame(top_box)
            row.pack(fill="x", pady=5)
            label = ttk.Label(row, text="—", width=7)
            label.pack(side="left")
            bar = ttk.Progressbar(row, maximum=100, length=250, mode="determinate")
            bar.pack(side="left", padx=8)
            pct = ttk.Label(row, text="0.0%", width=8)
            pct.pack(side="left")
            self.bars.append((label, bar, pct))

        hint = ("在左侧用鼠标写一个 0~9 的数字，点「识别」。\n"
                "也可以点「打开图片」识别本地图片。")
        ttk.Label(right, text=hint, style="Hint.TLabel", justify="left").pack(anchor="w")
        self.status = ttk.Label(main, style="Hint.TLabel")
        self.status.pack(anchor="w", pady=(12, 0))

    def _set_status(self, text=None, error=False):
        if text is None:
            text = (f"模型已加载：{self.model_path.name}"
                    if self.model_path.exists() else "未找到模型文件，请先运行 train.py 训练")
        self.status.configure(text=text, foreground="#dc2626" if error else "#6b7280")

    def on_brush(self, value):
        self.brush = int(float(value))

    def on_press(self, event):
        self.last = (event.x, event.y)
        self._dot(event.x, event.y)

    def on_drag(self, event):
        x, y = event.x, event.y
        if self.last:
            self.canvas.create_line(*self.last, x, y, fill="white", width=self.brush,
                                    capstyle="round", smooth=True, tags="stroke")
            self.draw.line([self.last, (x, y)], fill=255, width=self.brush)
        self._dot(x, y)
        self.last = (x, y)

    def on_release(self, _event):
        self.last = None

    def _dot(self, x, y):
        r = self.brush / 2
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white",
                                outline="white", tags="stroke")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear(self):
        self.canvas.delete("stroke")
        self.canvas.delete("base")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.digit_label.configure(text="?")
        self.conf_label.configure(text="等待输入")
        for label, bar, pct in self.bars:
            label.configure(text="—")
            bar.configure(value=0)
            pct.configure(text="0.0%")
        self._set_status()

    def open_image(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="选择数字图片", filetypes=[("图片文件", "*.png *.jpg *.jpeg *.bmp"),
                                          ("所有文件", "*.*")])
        if not path:
            return
        try:
            img = white_on_black(load_image(path)).resize((CANVAS_SIZE, CANVAS_SIZE))
            self.clear()
            self.image = img
            self.draw = ImageDraw.Draw(self.image)
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.create_image(0, 0, anchor="nw", image=self.photo, tags="base")
            self._set_status(f"已载入：{Path(path).name}，点击「识别」")
        except Exception as exc:
            self.messagebox.showerror("打开失败", str(exc))

    def recognize(self):
        if self.predictor is None:
            try:
                from predict import load_predictor
                self.predictor = load_predictor(self.model_path)
            except Exception as exc:
                self.messagebox.showerror("模型加载失败", f"{exc}\n请先运行 train.py 训练模型。")
                self._set_status("模型加载失败", error=True)
                return
        tensor = prepare_image(self.image)
        if tensor is None:
            self.digit_label.configure(text="?")
            self.conf_label.configure(text="没有检测到数字")
            return
        try:
            probs = self.predictor(tensor)
        except Exception as exc:
            self.messagebox.showerror("识别失败", str(exc))
            return

        top = np.argsort(probs)[::-1][:3]
        self.digit_label.configure(text=str(int(top[0])))
        self.conf_label.configure(text=f"置信度 {probs[top[0]] * 100:.1f}%")
        for (label, bar, pct), idx in zip(self.bars, top):
            label.configure(text=f"数字 {int(idx)}")
            bar.configure(value=float(probs[idx] * 100))
            pct.configure(text=f"{probs[idx] * 100:.1f}%")
        self._set_status("识别完成")


def main():
    parser = argparse.ArgumentParser(description="手写数字识别画板")
    parser.add_argument("--selftest", metavar="IMAGE", help="不打开窗口，识别指定图片并输出 JSON")
    args = parser.parse_args()
    if args.selftest:
        selftest(args.selftest)
        return

    import tkinter as tk
    root = tk.Tk()
    DigitApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
