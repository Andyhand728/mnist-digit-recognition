"""把画板程序打包成单个 exe，需要先有 mnist_cnn.onnx。

    python build_exe.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL = BASE / "mnist_cnn.onnx"

if not MODEL.exists():
    raise SystemExit("找不到 mnist_cnn.onnx，请先运行 python train.py 生成模型。")

# 打包缓存放到项目外，避免污染源码目录
cache_root = Path(tempfile.gettempdir()) / "mnist_pyinstaller"
build_root = cache_root / "build"
spec_root = cache_root / "spec"
build_root.mkdir(parents=True, exist_ok=True)
spec_root.mkdir(parents=True, exist_ok=True)

cmd = [
    sys.executable, "-m", "PyInstaller",
    "--noconfirm", "--clean", "--onefile",
    "--workpath", str(build_root),
    "--specpath", str(spec_root),
    "--name", "手写数字识别",
    "--add-data", f"{MODEL}{os.pathsep}.",
    "--hidden-import", "onnxruntime.capi.onnxruntime_pybind11_state",
    "--exclude-module", "torch",
    "--exclude-module", "torchvision",
    "--exclude-module", "matplotlib",
    str(BASE / "digit_app.py"),
]
print(" ".join(cmd))
subprocess.run(cmd, cwd=str(BASE), check=True)
print(f"\n.exe 已生成：{BASE / 'dist' / '手写数字识别.exe'}")
