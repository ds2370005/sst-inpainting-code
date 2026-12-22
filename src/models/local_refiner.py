# 役割: 第1段階の中央画像に有界の温度補正を加える、第2段階専用CNN。
import torch
from torch import nn
from torch.nn import functional as F


class FlowGANRefiner(nn.Module):
    def __init__(self, max_correction=2.0, *, valid_only=False):
        super().__init__()
        self.max_correction = max_correction
        self.valid_only = valid_only
        options = {} if valid_only else dict(padding=1, padding_mode="reflect")
        # 復元3枚・前向きフロー特徴2組の計9ch。
        self.net = nn.Sequential(nn.Conv2d(9, 32, 3, **options), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, **options), nn.ReLU(),
                                 nn.Conv2d(32, 1, 3, **options))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, restored, features, discriminator):
        # 対象→後のフローは対象時刻の座標系。前→対象は前時刻の座標なので直接平均しない。
        with torch.no_grad():
            if discriminator is None:
                gate = torch.ones_like(restored[:, 1:2])
            else:
                logits = discriminator(features[:, 3:6])
                gate = F.interpolate(torch.sigmoid(-logits), size=restored.shape[-2:],
                                     mode="bilinear", align_corners=False)
        # 一様な昇温・降温を抑え、局所平均からのずれだけを補正に使う。
        proposal = self.net(torch.cat((restored / 35, features), 1))
        if self.valid_only:
            # 3層の畳み込みで各辺3画素、局所平均でさらに4画素を除外する。
            detail = proposal[:,:,4:-4,4:-4] - F.avg_pool2d(proposal,9,stride=1)
            delta = torch.zeros_like(gate)
            delta[:,:,7:-7,7:-7] = gate[:,:,7:-7,7:-7]*self.max_correction*detail.tanh()
            return restored[:,1:2]+delta, delta, gate
        local_mean = F.avg_pool2d(proposal, 9, stride=1, padding=4, count_include_pad=False)
        delta = gate * self.max_correction * (proposal - local_mean).tanh()
        return restored[:, 1:2] + delta, delta, gate
