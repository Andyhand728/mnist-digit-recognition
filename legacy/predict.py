import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 和训练时一模一样的CNN结构 ==========
class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        out = self.fc2(x)
        return out

model = ConvNet().to(device)
model.load_state_dict(torch.load("mnist_cnn_model.pth", map_location=device))
model.eval()

# 预处理：转灰度、缩放到28x28、反色、标准化
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28,28)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: 1.0 - x),  # 反色：白底黑字 → 黑底白字
    transforms.Normalize((0.1307,), (0.3081,))
])

def predict_image(img_path):
    img = Image.open(img_path).convert("L")
    tensor_img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor_img)
        pred = out.argmax(dim=1).item()
    return pred

if __name__ == "__main__":
    path = "test.png"
    res = predict_image(path)
    print("识别结果：", res)
