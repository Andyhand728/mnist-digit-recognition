# MNIST Handwritten Digit Recognition (CNN)
PyTorch实现手写数字0-9识别，深度学习入门项目

## ✨ 功能
1. 自动加载MNIST手写数字数据集
2. 搭建CNN卷积神经网络训练
3. 输出测试集识别准确率
4. 支持输入28×28灰度图片进行预测

## 🧠 网络结构
- 卷积层1：1通道 → 32通道，3x3卷积核
- 池化层：2x2最大池化
- 卷积层2：32通道 → 64通道，3x3卷积核
- 池化层：2x2最大池化
- 全连接层1：64×7×7 → 128
- 输出层：128 → 10（对应数字0~9）

## 📦 运行
1. 安装依赖
```bash
pip install -r requirements.txt
```

2. 训练模型
```bash
python train.py
```
训练完成后会生成 `mnist_cnn_model.pth` 模型文件

3. 预测图片
```bash
python predict.py
```

## 📌 说明
- 第一次运行会自动下载MNIST数据集，存到data文件夹
- 自动优先使用CUDA，无GPU则使用CPU运行
- 预测图片要求：白底黑字，程序会自动反色处理
- CNN相比全连接网络，对数字位置偏移更鲁棒

## 📈 可拓展方向
- 增加Dropout正则化，防止过拟合
- 增加绘图，画出训练loss和准确率变化曲线
- 增加FGSM对抗样本攻击（人工智能安全方向）
- 做简单网页上传图片识别
