import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 选设备：有cuda就用，没有自动CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)

# 图片预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 加载数据集
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ========== CNN卷积神经网络 ==========
class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 第一个卷积层：输入1通道（灰度图），输出32通道，卷积核3x3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 第二个卷积层：输入32通道，输出64通道
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 池化层：2x2，把图片尺寸缩小一半
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层：经过两次池化，28x28变成7x7，64个通道
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 第一层卷积 + 激活 + 池化：28x28 → 14x14
        x = self.pool(self.relu(self.conv1(x)))
        # 第二层卷积 + 激活 + 池化：14x14 → 7x7
        x = self.pool(self.relu(self.conv2(x)))
        # 摊平成一维向量
        x = x.view(-1, 64 * 7 * 7)
        # 全连接层
        x = self.relu(self.fc1(x))
        out = self.fc2(x)
        return out

model = ConvNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train_one_epoch():
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def test():
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            pred = outputs.argmax(dim=1)
            correct += (pred == labels).sum().item()
    acc = correct / len(test_dataset)
    print(f"测试集准确率：{acc:.4f}")

if __name__ == "__main__":
    epoch_num = 5
    for epoch in range(epoch_num):
        train_one_epoch()
        print(f"第 {epoch+1} 轮训练完成", end=" → ")
        test()
    torch.save(model.state_dict(), "mnist_cnn_model.pth")
    print("模型已经保存到 mnist_cnn_model.pth")
