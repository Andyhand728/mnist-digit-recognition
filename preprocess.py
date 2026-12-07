"""把图片处理成模型需要的 28x28 输入，只用 Pillow 和 NumPy。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

IMG_SIZE = 28
DIGIT_SIZE = 20
MEAN = 0.1307
STD = 0.3081


def _auto_invert(arr: np.ndarray) -> np.ndarray:
    """把数字统一变成亮色（白字黑底）。"""
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    # 边框大部分是背景：背景偏亮说明是「白底黑字」，需要反色
    if float(np.median(border)) > 127:
        return 255.0 - arr
    return arr


def prepare_image(img: Image.Image, invert: str = "auto") -> np.ndarray | None:
    """把任意图片转成模型输入 (1, 1, 28, 28) float32。

    invert: "auto" 自动判断 / True 强制反色 / False 不反色。
    画面中找不到数字时返回 None。
    """
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    if arr.size == 0:
        return None
    if invert == "auto":
        arr = _auto_invert(arr)
    elif invert is True:
        arr = 255.0 - arr

    bg = float(np.median(np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])))
    threshold = max(30.0, bg + 40.0)
    mask = arr > threshold
    if not mask.any():
        return None

    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    digit = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).crop((x0, y0, x1, y1))

    scale = DIGIT_SIZE / max(digit.width, digit.height)
    new_w = max(1, round(digit.width * scale))
    new_h = max(1, round(digit.height * scale))
    digit = digit.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    canvas.paste(digit, ((IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2))

    # 二值化再加粗一点，接近 MNIST 的笔画粗细
    binary = (np.asarray(canvas, dtype=np.float32) > 60).astype(np.uint8) * 255
    binary = np.asarray(Image.fromarray(binary).filter(ImageFilter.MaxFilter(3)))

    tensor = binary.astype(np.float32) / 255.0
    tensor = (tensor - MEAN) / STD
    return tensor[None, None, :, :].astype(np.float32)  # NCHW


def white_on_black(img: Image.Image) -> Image.Image:
    """转成黑底白字，供画板显示（识别本身会自动判断极性）。"""
    arr = np.asarray(img.convert("L"))
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    gray = img.convert("L")
    return Image.fromarray(255 - np.asarray(gray)) if float(np.median(border)) > 127 else gray


def load_image(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        return img.convert("RGB")
