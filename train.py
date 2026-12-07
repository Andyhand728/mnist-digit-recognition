"""训练 MNIST CNN。

    python train.py --epochs 12 --batch-size 128 --lr 0.01 --dropout 0.25
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import ConvNet

BASE_DIR = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="MNIST CNN 训练脚本")
    p.add_argument("--epochs", type=int, default=10, help="训练轮数（默认 10）")
    p.add_argument("--batch-size", type=int, default=64, help="批大小（默认 64）")
    p.add_argument("--lr", type=float, default=0.01, help="学习率（默认 0.01）")
    p.add_argument("--momentum", type=float, default=0.9, help="SGD 动量（默认 0.9）")
    p.add_argument("--dropout", type=float, default=0.25, help="Dropout 概率，0 表示关闭")
    p.add_argument("--data-root", type=Path, default=BASE_DIR / "data", help="数据集目录")
    p.add_argument("--output", type=Path, default=BASE_DIR / "mnist_cnn_model.pth", help="权重输出路径")
    p.add_argument("--onnx", type=Path, default=BASE_DIR / "mnist_cnn.onnx", help="ONNX 输出路径")
    p.add_argument("--no-cuda", action="store_true", help="强制使用 CPU")
    p.add_argument("--no-plot", action="store_true", help="不生成训练曲线图")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"使用设备：{device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root=str(args.data_root), train=True,
                                   download=True, transform=transform)
    test_dataset = datasets.MNIST(root=str(args.data_root), train=False,
                                  download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=0)

    model = ConvNet(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        test_loss, correct = 0.0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                test_loss += criterion(outputs, labels).item() * labels.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
        test_loss /= len(test_dataset)
        test_acc = correct / len(test_dataset)

        for key, value in (("train_loss", train_loss), ("test_loss", test_loss),
                           ("train_acc", train_acc), ("test_acc", test_acc)):
            history[key].append(value)
        print(f"第 {epoch:02d}/{args.epochs} 轮 | lr {scheduler.get_last_lr()[0]:.4f} | "
              f"训练 loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"测试 loss {test_loss:.4f} acc {test_acc:.4f}", flush=True)
        scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), args.output)
            print(f"  已保存最佳模型：{args.output.name}")

    print(f"最佳测试准确率：{best_acc:.4f}")

    (BASE_DIR / "training_history.json").write_text(
        json.dumps(history), encoding="utf-8")

    if not args.no_plot:
        try:
            draw_curves(history, BASE_DIR / "training_curves.png")
        except ImportError:
            print("未安装 matplotlib，跳过训练曲线。可执行 pip install matplotlib 后重新运行。")

    # 导出 ONNX
    model.load_state_dict(torch.load(args.output, map_location=device, weights_only=True))
    export_onnx(model, args.onnx)
    print(f"完成。权重：{args.output} | ONNX：{args.onnx}")


def draw_curves(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Windows 中文字体，避免曲线标签出现方块
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history["train_loss"], "o-", label="训练 loss")
    axes[0].plot(epochs, history["test_loss"], "s-", label="测试 loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss 曲线")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], "o-", label="训练 acc")
    axes[1].plot(epochs, history["test_acc"], "s-", label="测试 acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("准确率曲线")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"训练曲线已保存：{path}")


def export_onnx(model, path):
    """导出 ONNX，兼容不同版本的 PyTorch。"""
    model.eval()
    dummy = torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device)
    kwargs = dict(input_names=["input"], output_names=["logits"], opset_version=13,
                  do_constant_folding=True)
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except (TypeError, ValueError, RuntimeError):
        torch.onnx.export(model, dummy, str(path), **kwargs)
    print(f"ONNX 模型已导出：{path}")


if __name__ == "__main__":
    main()
