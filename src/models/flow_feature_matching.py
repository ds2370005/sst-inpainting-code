# 役割: 異なる場所のフローについて、識別器の中間特徴の統計を比較する。
import torch


def feature_statistics(features):
    """サンプル・空間方向を平均し、層ごとのチャンネル統計を返す。"""
    return [value.mean(dim=(0, 2, 3)) for value in features]


def feature_matching_loss(fake_features, real_features):
    """対応位置を要求しない、層・チャンネル平均の二乗誤差。Real側は固定する。"""
    fake, real = feature_statistics(fake_features), feature_statistics(real_features)
    if not fake or len(fake) != len(real):
        raise ValueError('同じ層構成の中間特徴が必要です')
    return torch.stack([(f-r.detach()).square().mean() for f,r in zip(fake,real)]).mean()
