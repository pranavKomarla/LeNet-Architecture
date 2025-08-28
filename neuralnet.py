import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
import torchvision.transforms as T

# --------------------------
# 1. Data pipeline
# --------------------------

affine = T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.95, 1.05))
blur   = T.RandomApply([T.GaussianBlur(3)], p=0.3)
train_tf = T.Compose([T.Pad(2), affine, blur, T.ToTensor()])
val_tf   = T.Compose([T.Pad(2), T.ToTensor()])


def loaders(bs=32, nw=4):
    tr = MNIST("./data", train=True,  download=True, transform=train_tf)
    te = MNIST("./data", train=False, download=True, transform=val_tf)
    return (DataLoader(tr, batch_size=bs, shuffle=True,  num_workers=nw, pin_memory=True),
            DataLoader(te, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True))

# --------------------------
# 2. Spatial‑Transformer block
# --------------------------

class STN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 7), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 10, 5), nn.ReLU()
        )
        # input feature volume is 10×9×9 when the input is 32×32
        flat_dim = 10 * 9 * 9  # 810

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 6)
        )

        self.fc[2].weight.data.zero_()
        self.fc[2].bias.data.copy_(torch.tensor([1,0,0,0,1,0], dtype=torch.float))

    def forward(self, x):
        xs = self.conv(x).view(x.size(0), -1)
        theta = self.fc(xs).view(-1,2,3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, align_corners=False)

# --------------------------
# 3. Backbone (small ResNet‑like for variety)
# --------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c)
        )
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c!=out_c else nn.Identity()
        self.act = nn.ReLU(inplace=True)
    def forward(self,x):
        return self.act(self.seq(x)+self.skip(x))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stn = STN()
        self.feat = nn.Sequential(
            ConvBlock(1,16), nn.MaxPool2d(2),
            ConvBlock(16,32), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3), nn.ReLU(inplace=True)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),   # 64×36 = 2304
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self,x):
        x = self.stn(x)
        x = self.feat(x)
        return self.classifier(x)

# --------------------------
# 4. Training utilities
# --------------------------

class MAPLossEq9(nn.Module):
    def __init__(self,j=0.1):
        super().__init__(); self.j=j
    def forward(self,logits,labels):
        B=logits.size(0)
        true = logits[torch.arange(B,device=logits.device),labels]
        shift=logits.max(dim=1,keepdim=True).values
        logt = torch.cat([logits.new_full((B,1),-self.j)+shift, -logits+shift],dim=1)
        term2=shift.squeeze(1)+torch.logsumexp(logt,dim=1)
        return (-true+term2).mean()


def run_epoch(model,ld,crit,opt=None,dev="cpu"):
    train=opt is not None
    model.train() if train else model.eval()
    acc=loss=tot=0
    for x,y in ld:
        x,y=x.to(dev),y.to(dev)
        if train:
            opt.zero_grad()
        out=model(x); l=crit(out,y)
        if train:
            l.backward(); opt.step()
        loss+=l.item()*x.size(0)
        acc+=(out.argmax(1)==y).sum().item(); tot+=x.size(0)
    return loss/tot, acc/tot

# --------------------------
# 5. Main routine
# --------------------------

def main():
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr,te=loaders()
    model=Net().to(dev)
    crit=MAPLossEq9()
    opt=torch.optim.SGD(model.parameters(),lr=0.01,momentum=0.9)
    sched=torch.optim.lr_scheduler.StepLR(opt,10,0.1)
    for ep in range(1,21):
        tl,ta=run_epoch(model,tr,crit,opt,dev)
        vl,va=run_epoch(model,te,crit,None,dev)
        sched.step()
        print(f"Ep{ep:02d} train {ta:.4f}/{tl:.3f} | val {va:.4f}/{vl:.3f}")
    torch.save(model.state_dict(),"LeNet2.pth")

if __name__=='__main__':
    main()
