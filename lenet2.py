import os
import numpy as np
from typing import Tuple
from PIL import Image
import glob

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import MNIST
from torchvision.utils import save_image


affine_aug = T.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.9, 1.1))
# --- transforms ---
train_tf = T.Compose([
    T.Pad(2),
    affine_aug,
    T.ToTensor(),              # [0,1]
    T.Lambda(lambda x: x * 255)   # → [0,255]  ← new line
])

test_tf  = T.Compose([
    T.Pad(2),
    T.ToTensor(),
    T.Lambda(lambda x: x * 255)   # same scale for eval
])


def get_loaders(root: str = "./data", bs: int = 1, nw: int = 4) -> Tuple[DataLoader, DataLoader]:
    train_set = MNIST(root, train=True, download=True, transform=train_tf)
    test_set  = MNIST(root, train=False, download=True, transform=test_tf)
    return (
        DataLoader(train_set, batch_size=bs, shuffle=True,  num_workers=nw, pin_memory=True),
        DataLoader(test_set,  batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True),
    )


class STN(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.loc = nn.Sequential(
            nn.Conv2d(1, 8, 7), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(8, 10, 5), nn.ReLU(inplace=True)
        )
                
        flat_dim = 10 * 9 * 9  # 810
        self.fc_loc = nn.Sequential(
            nn.Linear(810, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 6)
        )
        
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        xs = self.loc(x).view(x.size(0), -1)
        theta = self.fc_loc(xs).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False)

class LeNetModern(nn.Module):
    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(6, 16, 5),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 120, 5),
            nn.BatchNorm2d(120),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(84, 10)            # softmax handled by loss
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class STNLeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stn = STN()
        self.backbone = LeNetModern()

    def forward(self, x):
        x = self.stn(x)
        return self.backbone(x)



class MAPLossEq9(nn.Module):
    def __init__(self, j: float = 0.1):
        super().__init__()
        self.j = j

    def forward(self, logits, labels):
        B = logits.size(0)
        
        true_scores = logits[torch.arange(B, device=logits.device), labels]

        # ----- term2: log(e^{-j} + Σ e^{-y_i})  in log-space -----
        shift = logits.max(dim=1, keepdim=True).values        # (B,1)
        log_terms = torch.cat([
            logits.new_full((B,1), -self.j) + shift,          # e^{-j} * e^{+shift}
            -logits + shift                                   # e^{-y_i} * e^{+shift}
        ], dim=1)
        term2 = shift.squeeze(1) + torch.logsumexp(log_terms, dim=1)

        return (-true_scores + term2).mean()


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    train = optimizer is not None
    model.train() if train else model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            logits = model(imgs)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct  += (logits.argmax(1) == labels).sum().item()
        total    += imgs.size(0)
    return loss_sum / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_loaders(bs=32, nw=4)
    model = STNLeNet().to(device)
    criterion = MAPLossEq9(j=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

    for epoch in range(1, 21):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        te_loss, te_acc = run_epoch(model, test_loader, criterion, None, device)
        scheduler.step()
        print(f"Epoch {epoch:2d} | train {tr_loss:.3f}/{tr_acc:.4f} | test {te_loss:.3f}/{te_acc:.4f}")

    torch.save(model.state_dict(), "LeNet2.pth")
    print("Model saved → LeNet2.pth")

if __name__ == "__main__":
    main()
