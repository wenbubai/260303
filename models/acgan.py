# magneto_torch/models/acgan.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ACGAN_G(nn.Module):
    def __init__(self, z_dim=100, num_classes=2, img_h=10, img_w=10, emb_dim=16):
        super().__init__()
        self.z_dim = z_dim
        self.img_h = img_h
        self.img_w = img_w

        self.emb = nn.Embedding(num_classes, emb_dim)
        in_dim = z_dim + emb_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 512),
            nn.ReLU(True),
            nn.BatchNorm1d(512),
            nn.Linear(512, img_h * img_w),
            nn.Sigmoid(),  # 输出与输入一致：像素值 [0,1]
        )

    def forward(self, z, y):
        yemb = self.emb(y)
        x = torch.cat([z, yemb], dim=1)
        out = self.net(x)
        return out.view(-1, 1, self.img_h, self.img_w)

class ACGAN_D(nn.Module):
    def __init__(self, num_classes=2, img_h=10, img_w=10):
        super().__init__()
        in_dim = img_h * img_w
        self.feat = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
        )
        self.adv_head = nn.Linear(256, 1)          # 真伪
        self.cls_head = nn.Linear(256, num_classes) # 类别

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = self.feat(x)
        adv_logit = self.adv_head(h)
        cls_logit = self.cls_head(h)
        return adv_logit, cls_logit
