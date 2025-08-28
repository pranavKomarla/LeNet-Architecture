import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from lenet2 import STNLeNet

def get_test_loader(bs: int = 1):
    transform = T.Compose([
        T.Pad(2),      # 28×28 -> 32×32
        T.ToTensor()
    ])
    test_set = MNIST(root="./data", train=False, download=True, transform=transform)
    return DataLoader(test_set, batch_size=bs, shuffle=False)


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds  = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)
    acc = correct / total
    print("test accuracy:", round(acc, 4))



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    model = STNLeNet().to(device)
    model.load_state_dict(torch.load("LeNet2.pth", map_location=device))

    test_loader = get_test_loader(bs=1)
    evaluate(model, test_loader, device)

if __name__ == "__main__":
    main()
