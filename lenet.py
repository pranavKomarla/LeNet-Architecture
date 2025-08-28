import os
import glob
import numpy as np
from typing import Tuple
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.utils import save_image
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader

# ---------- Custom Transforms ----------
class Scale255:
    """
    Scale a tensor in [0,1] range to [0,255].
    """
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * 255.0

# ---------- Prototypes builder ----------
def build_prototypes(
    root: str = './digits',
    bit_h: int = 12,
    bit_w: int = 7,
    n: int = 200,
    out_dir: str = 'prototypes'
) -> np.ndarray:
    """
    Generate 7×12 bitmap prototypes for digits 0–9 and save centers.npy.
    """
    os.makedirs(out_dir, exist_ok=True)
    to_small = T.Compose([
        T.Grayscale(),
        T.Resize((bit_h, bit_w), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor()
    ])
    centers = np.zeros((10, bit_h * bit_w), dtype=np.float32)
    for cls in range(10):
        paths = sorted(glob.glob(os.path.join(root, str(cls), '*.png')))[:n]
        acc = torch.zeros((bit_h, bit_w))
        for p in paths:
            acc += to_small(Image.open(p))[0]
        if len(paths) > 0:
            acc /= len(paths)
        ink = 1.0 - acc
        proto = (ink > ink.mean()).float()
        centers[cls] = proto.flatten().numpy()
        # Save enlarged prototype for inspection
        vis = proto.unsqueeze(0)
        vis = T.Resize((bit_h * 10, bit_w * 10), interpolation=T.InterpolationMode.NEAREST)(vis)
        save_image(vis, os.path.join(out_dir, f'proto_{cls}.png'))
    # Save centers array
    np.save(os.path.join(out_dir, 'centers.npy'), centers)
    return centers

# ---------- Data loader ----------
def get_data_loaders(
    root: str = './data',
    batch_size: int = 1,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader]:
    """
    MNIST loaders with images padded to 32×32, scaled to [0,255], parallelized I/O.
    """
    transform = T.Compose([
        T.Pad(2, fill=0),            # pad 28×28 → 32×32
        T.ToTensor(),                 # → [0.0,1.0]
        Scale255()                    # → [0,255]
    ])
    train_ds = MNIST(root=root, train=True, download=True, transform=transform)
    test_ds  = MNIST(root=root, train=False, download=True, transform=transform)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader  = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    return train_loader, test_loader

# ---------- Model ----------
class LeNetRBF(nn.Module):
    def __init__(self, centers: np.ndarray, beta: float = 1.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool  = nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.fc1   = nn.Linear(120, 84)
        self.register_buffer('centers', torch.from_numpy(centers))
        self.beta  = nn.Parameter(torch.tensor(beta))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.conv1(x))
        x = torch.tanh(self.pool(x))
        x = torch.tanh(self.conv2(x))
        x = torch.tanh(self.pool(x))
        x = torch.tanh(self.conv3(x))
        x = x.view(x.size(0), -1)
        feat = torch.tanh(self.fc1(x))
        d2 = (feat.unsqueeze(1) - self.centers.unsqueeze(0)).pow(2).sum(-1)
        return -self.beta * d2

# ---------- Loss ----------
class MAPLossEq9(nn.Module):
    def __init__(self, j: float = 0.1):
        super().__init__()
        self.j = j

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B = logits.size(0)
        true_scores = logits[torch.arange(B, device=logits.device), labels]
        term1 = -true_scores
        log_inputs = torch.cat([
            logits.new_full((B, 1), -self.j),
            -logits
        ], dim=1)
        term2 = torch.logsumexp(log_inputs, dim=1)
        return (term1 + term2).mean()

# ---------- Training ----------
def main():
    # Fixed configuration
    digits_root = './digits'
    data_root   = './data'
    proto_dir   = './prototypes'
    batch_size  = 1
    num_workers = 4
    epochs      = 20
    step        = 1e-3
    device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Step 1: Prototypes
    centers_path = os.path.join(proto_dir, 'centers.npy')
    if not os.path.exists(centers_path):
        print("[1/4] Generating prototypes...")
        centers = build_prototypes(root=digits_root, out_dir=proto_dir)
    else:
        print("[1/4] Loading existing prototypes...")
        centers = np.load(centers_path)

    # Step 2: Data loaders
    print("[2/4] Loading data...")
    train_loader, test_loader = get_data_loaders(
        root=data_root,
        batch_size=batch_size,
        num_workers=num_workers
    )

    # Step 3: Model & training setup
    print("[3/4] Building model and training...")
    model = LeNetRBF(centers, beta=1.0).to(device)
    criterion = MAPLossEq9(j=0.1)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    for epoch in range(1, epochs+1):
        # Train
        model.train()
        t_loss, t_correct, t_count = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p -= step * p.grad
                    p.grad.zero_()
            t_loss += loss.item()
            t_correct += (logits.argmax(dim=1) == labels).sum().item()
            t_count += labels.size(0)
        train_loss = t_loss / t_count
        train_acc  = t_correct / t_count

        # Test
        model.eval()
        v_loss, v_correct, v_count = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                loss = criterion(logits, labels)
                v_loss += loss.item()
                v_correct += (logits.argmax(dim=1) == labels).sum().item()
                v_count += labels.size(0)
        test_loss = v_loss / v_count
        test_acc  = v_correct / v_count

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")

    # Step 4: Save results
    torch.save(model.state_dict(), 'LeNet1.pth')
    np.save('history.npy', history)
    print("[4/4] Saved LeNet1.pth and history.npy")

if __name__ == '__main__':
    main()
