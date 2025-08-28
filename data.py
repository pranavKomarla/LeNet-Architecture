import torch
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Pad, ToTensor, Lambda
from torch.utils.data import DataLoader


def get_data_loaders(root: str = './data', batch_size: int = 1):
    """
    Returns train and test DataLoaders for MNIST, resized to 32×32 and scaled to [0,255].

    Parameters
    ----------
    root : str
        Directory to download/store MNIST data.
    batch_size : int
        Number of samples per batch (should be 1 for LeNet-5 as per spec).

    Returns
    -------
    train_loader, test_loader : DataLoader
        DataLoaders for the training and test splits.
    """
    # Transform: Pad 28×28 → 32×32, convert to tensor, scale to [0,255]
    transform = Compose([
        Pad(2, fill=0),               # 28×28 → 32×32
        ToTensor(),                    # PIL → [0.0,1.0]
        Lambda(lambda x: x * 255.0)    # scale to [0,255]
    ])

    # Download/load MNIST
    train_ds = MNIST(root=root, train=True, download=True, transform=transform)
    test_ds  = MNIST(root=root, train=False, download=True, transform=transform)

    # DataLoaders with batch_size=1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader