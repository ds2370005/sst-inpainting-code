# 役割: フロー分布の識別スコアを空間マップとして返す。物理的異常の確定判定ではない。
from torch import nn


class FlowDiscriminator(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(3, 32, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(64, 64, 3, 1, 1), nn.LeakyReLU(.2),
                         nn.Conv2d(64, 1, 3, 1, 1))
