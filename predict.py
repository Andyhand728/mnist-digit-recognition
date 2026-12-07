"""识别图片里的数字，默认用 ONNX，也可以指定 .pth 权重。

    python predict.py test.png
    python predict.py test.png --model mnist_cnn_model.pth
"""
import argparse
from pathlib import Path

import numpy as np

from preprocess import load_image, prepare_image

BASE_DIR = Path(__file__).resolve().parent


def softmax(logits):
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def load_predictor(model_path=None):
    """加载模型一次，返回可直接复用的推理函数 tensor -> 概率数组。"""
    if model_path is None:
        model_path = BASE_DIR / "mnist_cnn.onnx"
        if not model_path.exists():
            model_path = BASE_DIR / "mnist_cnn_model.pth"
    model_path = Path(model_path)

    if model_path.suffix.lower() == ".onnx":
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name

        def predict_fn(tensor):
            logits = session.run(None, {name: tensor})[0]
            return softmax(np.asarray(logits).reshape(-1))
    else:
        import torch
        from model import ConvNet
        net = ConvNet()
        net.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        net.eval()

        def predict_fn(tensor):
            with torch.no_grad():
                logits = net(torch.from_numpy(tensor)).numpy()
            return softmax(logits.reshape(-1))

    return predict_fn


def predict(image, model_path=None, top_k=3):
    """返回 [(数字, 置信度), ...]，按置信度降序。"""
    tensor = prepare_image(image)
    if tensor is None:
        raise ValueError("图片中没有检测到数字，请检查输入。")
    probs = load_predictor(model_path)(tensor)
    order = np.argsort(probs)[::-1][:top_k]
    return [(int(i), float(probs[i])) for i in order]


def main():
    parser = argparse.ArgumentParser(description="MNIST 手写数字识别")
    parser.add_argument("image", nargs="?", default=str(BASE_DIR / "test.png"), help="图片路径")
    parser.add_argument("--model", help="模型路径（.onnx 或 .pth）")
    parser.add_argument("--topk", type=int, default=3, help="输出前 N 个候选")
    args = parser.parse_args()

    results = predict(load_image(args.image), args.model, args.topk)
    print(f"图片：{args.image}")
    for digit, prob in results:
        print(f"  数字 {digit}: {prob * 100:.2f}%")
    print(f"识别结果：{results[0][0]}")


if __name__ == "__main__":
    main()
