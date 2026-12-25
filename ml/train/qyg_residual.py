"""Native pixel RGB + support -> signed RGB delta in units of 1.0 = 255 DN."""
import torch
from torch import nn
import torch.nn.functional as F


def conv(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride, 1)


def up(cin, cout):
    return nn.ConvTranspose2d(cin, cout, 4, 2, 1)


class Residual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        self.body = nn.Sequential(nn.ReLU(), conv(cin, cout), nn.ReLU(), conv(cout, cout))

    def forward(self, x):
        return self.skip(x) + self.body(x)


class QygResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(4, 12, 2), nn.ReLU(), conv(12, 48, 2))
        self.encoder = nn.ModuleList([Residual(48, 48), Residual(48, 128),
                                      *[Residual(128, 128) for _ in range(4)]])
        self.decoder = nn.ModuleList(nn.Sequential(nn.ReLU(), conv(c, 128), nn.ReLU(), up(128, 64))
                                     for c in (128, 192, 192, 192, 192))
        self.tail = nn.Sequential(nn.ReLU(), conv(112, 64), nn.ReLU(), conv(64, 64),
                                  nn.ReLU(), up(64, 16), nn.ReLU(), up(16, 8))
        self.out = nn.Sequential(conv(12, 8), nn.ReLU(), nn.Conv2d(8, 3, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, rgb_skin):
        x = self.stem(rgb_skin)
        skips = []
        for i, block in enumerate(self.encoder):
            if i:
                skips.append(x)
                x = F.avg_pool2d(x, 2)
            x = block(x)
        for block, skip in zip(self.decoder, reversed(skips)):
            x = torch.cat((skip, block(x)), 1)
        return self.out(torch.cat((rgb_skin, self.tail(x)), 1))


def residual_loss(delta, target, support):
    """Charbonnier in RGB units. Equal terms for skin, strong response and identity."""
    error = ((delta - target).square() + (1 / 255) ** 2).sqrt().mean(1, keepdim=True)
    y = (target * target.new_tensor([.2126, .7152, .0722])[None, :, None, None]).sum(1, keepdim=True)
    regions = (support > 0, (support >= .8) & (y <= -8 / 255), support == 0)
    base = sum((error * m).sum() / m.sum().clamp_min(1) for m in regions)
    # Contrast between strong and ordinary skin cancels a common RGB bias.
    strong = regions[1]
    ordinary = (support >= .8) & (y > -1.5 / 255)
    residual_error = delta - target

    def mean_error(region):
        return (residual_error * region).sum((0, 2, 3)) / region.sum().clamp_min(1)

    contrast = (mean_error(strong) - mean_error(ordinary)).abs().mean()
    return base + contrast * (strong.any() & ordinary.any())
