"""Grayscale FFDNet inference with the original KAIR checkpoint."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FFDNet(nn.Module):
    def __init__(self, weights='data/ffdnet_gray.pth'):
        super().__init__()
        stages = [5] + [64]*14 + [4]
        layers = []
        for i, (a, b) in enumerate(zip(stages, stages[1:])):
            if i:
                layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(a, b, 3, padding=1))
        self.model = nn.Sequential(*layers)
        self.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.eval().to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def forward(self, images, levels):
        # Use [0,255] units at the interface, with no quantization or clipping.
        x = F.pixel_unshuffle(torch.from_numpy(images[:,None])/255., 2)
        b, c, h, w = x.shape
        scales = torch.tensor(levels, dtype=x.dtype)/255.
        x = x[:, None].expand(-1,len(levels),-1,-1,-1)
        scale = scales[None,:,None,None,None].expand(b,-1,1,h,w)
        z = torch.cat([x,scale],dim=2).reshape(-1,c+1,h,w)
        out = self.model(z.contiguous(memory_format=torch.channels_last))
        return (255.*F.pixel_shuffle(out, 2)).reshape(b,-1,h*2,w*2).numpy()
