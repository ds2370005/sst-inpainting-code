"""JCOPEの局所フローを圧縮し、同じ月・格子での特徴の偏りを測る。"""
import torch
from torch import nn
import torch.nn.functional as F


class FlowAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2), nn.LeakyReLU(.1),
            nn.Conv2d(16, 8, 4, 2))
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(8, 16, 3), nn.LeakyReLU(.1),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(16, 3, 3))

    def forward(self, x):
        return self.decoder(self.encoder(x))


def encoded_size(size):
    # 幅10、間隔4の受容野が入力内に収まる格子だけを使う。
    return (size-10)//4+1


def valid_cells(mask):
    # 2層の受容野に欠測を含む格子は参照分布に入れない。
    for _ in range(2):
        mask = 1 - F.max_pool2d(1-mask, 4, 2)
    return mask


def reference(stats, origin, size, device, minimum=8):
    # 潜在格子の中心は元画像の4.5+4k画素。原点が4の倍数でない場合も位置を合わせる。
    y,x = origin
    h,w = stats['count'].shape
    i = torch.arange(encoded_size(size), device=device)
    yy,xx = torch.meshgrid(i+y/4, i+x/4, indexing='ij')
    grid = torch.stack((2*xx/(w-1)-1, 2*yy/(h-1)-1), -1)[None]
    def sample(a):
        return F.grid_sample(torch.as_tensor(a,device=device,dtype=torch.float32)[None],
                             grid,align_corners=True)
    valid = sample((stats['count']>=minimum)[None]) > .999
    return sample(stats['mean']), sample(stats['std']).clamp_min(.001), valid


def anomaly(encoder, inputs, ref):
    mean,std,valid = ref
    z = (encoder(inputs)-mean)/std
    score = z.abs().mean(1,keepdim=True)
    return torch.where(valid,score,0.)
