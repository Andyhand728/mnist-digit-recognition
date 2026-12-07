# MNIST 手写数字识别

用 PyTorch 训练一个 CNN 识别 0~9。训练完把模型导出成 ONNX，另写了一个可以用鼠标写数字的桌面程序，并打包成了 exe。

测试集准确率大概 99.2%。自己手写、拍照的图片也能识别，预处理里会做裁剪、居中和二值化。

## 文件

- `model.py`：CNN 网络结构
- `train.py`：训练、评估、导出模型
- `preprocess.py`：把图片处理成 28×28 的输入
- `predict.py`：命令行识别一张图片
- `digit_app.py`：手写画板窗口
- `build_exe.py`：打包 Windows 程序
- `mnist_cnn_model.pth` / `mnist_cnn.onnx`：训练好的权重和导出后的模型
- `data/`：MNIST 数据集
- `dist/手写数字识别.exe`：打包好的程序

## 运行

先装依赖：

```bash
pip install -r requirements.txt
```

训练（数据集已经在 `data/`，第一次运行没有才会去下载）：

```bash
python train.py --epochs 12 --batch-size 128 --lr 0.01 --dropout 0.25
```

参数可以用 `python train.py --help` 查看。训练会输出当前轮的 loss 和准确率，把最好的权重存成 `mnist_cnn_model.pth`，同时导出 `mnist_cnn.onnx` 和训练曲线。

识别一张图片：

```bash
python predict.py test.png
```

打开手写画板：

```bash
python digit_app.py
```

在左边黑板上用鼠标写数字，点识别；也可以点打开图片识别本地文件。

打包 exe：

```bash
python build_exe.py
```

打包结果在 `dist/手写数字识别.exe`，可以直接双击运行，不用装 Python。打包缓存放在项目外的临时目录里，不会污染这个文件夹。

## 网络结构

两层卷积加两层全连接：

- Conv 1→32，3×3，ReLU，2×2 MaxPool
- Conv 32→64，3×3，ReLU，2×2 MaxPool
- Linear 64×7×7→128，ReLU，Dropout
- Linear 128→10

## 几点说明

- 有 CUDA 就用 GPU，没有就用 CPU。
- 预处理会根据边框亮度判断黑白，所以白底黑字和黑底白字都能识别。
- dropout 层没有参数，旧版本的权重文件可以直接拿来用。
