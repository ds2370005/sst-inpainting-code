# 役割: 第1段階の中央画像に有界の温度補正を加える、第2段階専用CNN。
import torch
from torch import nn


class FlowGANRefiner(nn.Module):
    def __init__(self, max_correction=2.0):
        super().__init__()
        self.max_correction = max_correction
        # 復元3枚・前向きフロー特徴2組・対象観測マスクの計10ch。
        self.net = nn.Sequential(nn.Conv2d(10, 32, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(32, 1, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, restored, features, observed, mask):
        delta = self.max_correction * self.net(torch.cat((restored / 35, features, mask), 1)).tanh()
        raw = restored[:, 1:2] + delta
        # 再構成損失はrawで計算。返却用画像は観測値を保存する。
        refined = torch.where(mask.bool(), observed, raw)
        return raw, refined, delta
