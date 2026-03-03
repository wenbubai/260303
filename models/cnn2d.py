# magneto_torch/models/cnn2d.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MagnetoCNN2D(nn.Module):
    """
    3层Conv + Dropout + 3层Dense，不显式pooling。
    支持任意 HxW（10x10, 15x15...），fc1 输入维度自动推断。
    """
    def __init__(self, in_ch=1, num_classes=2, dropout=0.5, img_h=10, img_w=10):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w

        self.conv1 = nn.Conv2d(in_ch, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.drop = nn.Dropout(dropout)

        # 用一个 dummy forward 推断 flatten 维度
        with torch.no_grad():
            x = torch.zeros(1, in_ch, img_h, img_w)
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.conv3(x))
            flat_dim = x.view(1, -1).shape[1]

        self.fc1 = nn.Linear(flat_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.drop(x)
        x = F.relu(self.conv2(x))
        x = self.drop(x)
        x = F.relu(self.conv3(x))
        x = self.drop(x)

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.drop(x)
        x = F.relu(self.fc2(x))
        x = self.drop(x)
        return self.fc3(x)
