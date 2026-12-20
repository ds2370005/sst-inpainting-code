# 役割: 固定RAFTを入力に対して微分可能に使い、共通の3チャンネル特徴を作る。
import torch
from torch import nn
from src.models.raft_features import create_raft, flow_settings


def flow_features(flow, scale=32.0):
    """dx・dy・移動量。単位は画素/6時間をscaleで割った値。"""
    if scale <= 0:
        raise ValueError('scaleは正数が必要です')
    magnitude = (flow.square().sum(1, keepdim=True) + 1e-8).sqrt()
    return torch.cat((flow, magnitude), 1) / scale


class DifferentiableFrozenRAFT(nn.Module):
    """重みは固定するが、補正SSTへの逆伝播は保持する。"""
    def __init__(self, checkpoint, iterations=4):
        super().__init__()
        self.raft = create_raft(flow_settings({'checkpoint': str(checkpoint)}))
        self.iterations = iterations
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, first, second):
        def rgb(x):
            return (x / 35).clamp(0, 1).repeat(1, 3, 1, 1) * 255
        # no_gradやdetachをここに置かない。Realの事前計算側だけでno_gradを指定する。
        return self.raft(rgb(first), rgb(second), iters=self.iterations, test_mode=True)[1]
