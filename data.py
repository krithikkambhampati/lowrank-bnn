"""CIFAR-10 / CIFAR-100, kept entirely on the GPU.

The whole dataset (50k images, ~150 MB) is moved to the GPU once, and the augmentation
(random crop with 4px zero padding + horizontal flip, the standard CIFAR one) is done there too.
No DataLoader worker processes, so several runs can share one GPU without fighting over the CPU.
"""
import torch
import torchvision

MEAN_STD = {
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}
NUM_CLASSES = {"cifar100": 100, "cifar10": 10}


def download(dataset, data_dir):
    """Download both splits once (sweep.py calls this before starting parallel runs)."""
    cls = torchvision.datasets.CIFAR100 if dataset == "cifar100" else torchvision.datasets.CIFAR10
    for train in (True, False):
        cls(data_dir, train=train, download=True)


def random_crop_flip(x, pad=4):
    """Per-image random 32x32 crop of the zero-padded image, then a random horizontal flip. x: (B, C, H, W)."""
    B, _, H, W = x.shape
    x = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    rows = (dy[:, None] + torch.arange(H, device=x.device))[:, :, None]   # (B, H, 1)
    cols = (dx[:, None] + torch.arange(W, device=x.device))[:, None, :]   # (B, 1, W)
    x = x[torch.arange(B, device=x.device)[:, None, None], :, rows, cols]  # (B, H, W, C)
    x = x.permute(0, 3, 1, 2)
    flip = torch.rand(B, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], x.flip(3), x)


class GPULoader:
    """Iterates over (images, labels) batches; images are normalized float tensors already on the GPU."""

    def __init__(self, dataset, data_dir, train, batch_size, device):
        cls = torchvision.datasets.CIFAR100 if dataset == "cifar100" else torchvision.datasets.CIFAR10
        ds = cls(data_dir, train=train, download=False)  # call download() first
        self.x = torch.tensor(ds.data, device=device).permute(0, 3, 1, 2).contiguous()  # uint8 (N, 3, 32, 32)
        self.y = torch.tensor(ds.targets, device=device)
        mean, std = MEAN_STD[dataset]
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.train, self.batch_size = train, batch_size

    def __len__(self):
        return len(self.y)  # number of images

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, device=self.y.device) if self.train else torch.arange(n, device=self.y.device)
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size]
            x = self.x[idx].float() / 255
            if self.train:
                x = random_crop_flip(x)
            yield (x - self.mean) / self.std, self.y[idx]
