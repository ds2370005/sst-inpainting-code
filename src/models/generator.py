# 役割: SST時系列とマスクから基準SSTに対する偏差を生成するネットワークと共通層を定義する。
"""アノマリー生成器と共通層を定義する。旧平均推定器は互換窓口から読み込む。"""

from __future__ import annotations

# ── 使用するライブラリ・共通処理 ──────────────────
import torch
from torch import nn

from src.models.blocks import ConvELU, DilatedConvELU, ReflectionConv2d


# ── 処理に使用する関数・クラス ──────────────────
def _assert_4d_image_tensor(x: torch.Tensor, name: str) -> tuple[int, int, int, int]:  # ネットワーク定義: [B,C,H,W] の画像テンソルかを確認する
    assert x.ndim == 4, f"{name} must be [B, C, H, W], got {tuple(x.shape)}"
    batch, channels, height, width = x.shape
    assert batch > 0, f"{name} batch dimension must be positive"
    assert channels > 0, f"{name} channel dimension must be positive"

    assert height % 8 == 0, f"{name} height must be divisible by 8, got {height}"
    assert width % 8 == 0, f"{name} width must be divisible by 8, got {width}"
    assert min(height, width) // 8 > 16, (
        f"{name} is too small for dilation=16 with reflection padding; got {height}x{width}"
    )
    return batch, channels, height, width


def _assert_volume_tensor(
    x: torch.Tensor,
    name: str,
    expected_time_steps: int,
) -> tuple[int, int, int, int, int]:  # ネットワーク定義: [B,1,T,H,W] の時系列ボリュームかを確認する
    assert x.ndim == 5, f"{name} must be [B, C, T, H, W], got {tuple(x.shape)}"
    batch, channels, time_steps, height, width = x.shape
    assert batch > 0, f"{name} batch dimension must be positive"
    assert channels == 1, f"{name} must have one channel, got {channels}"
    assert time_steps == expected_time_steps, (
        f"{name} must have T={expected_time_steps}, got T={time_steps}"
    )

    assert height % 8 == 0, f"{name} height must be divisible by 8, got {height}"
    assert width % 8 == 0, f"{name} width must be divisible by 8, got {width}"
    assert min(height, width) // 8 > 16, (
        f"{name} is too small for dilation=16 with reflection padding; got {height}x{width}"
    )
    return batch, channels, time_steps, height, width


def _assert_single_time_volume(
    x: torch.Tensor,
    name: str,
    batch: int,
    height: int,
    width: int,
) -> None:  # ネットワーク定義: [B,1,1,H,W] の1時刻画像かを確認する
    expected_shape = (batch, 1, 1, height, width)
    assert x.shape == expected_shape, (
        f"{name} must have shape {expected_shape}, got {tuple(x.shape)}"
    )


class EncoderDecoder2D(nn.Module):  # ネットワーク定義: 時系列特徴を2D画像に戻す共通エンコーダデコーダ
    """時系列特徴をチャネルに並べた後に適用する共通2次元エンコーダ・デコーダ。"""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        assert in_channels > 0, f"in_channels must be positive, got {in_channels}"
        self.in_channels = in_channels

        # エンコーダ：畳み込みと縮小で空間特徴を抽出し、拡張畳み込みで広い範囲を見る。
        self.e1 = ConvELU(in_channels, 32, kernel_size=5, stride=1)
        self.e2 = ConvELU(32, 64, kernel_size=3, stride=2)
        self.e3 = ConvELU(64, 64, kernel_size=3, stride=1)
        self.e4 = ConvELU(64, 128, kernel_size=3, stride=2)
        self.e5 = ConvELU(128, 128, kernel_size=3, stride=1)
        self.e6 = ConvELU(128, 256, kernel_size=3, stride=2)
        self.e7 = DilatedConvELU(256, 256, dilation=2)
        self.e8 = DilatedConvELU(256, 256, dilation=4)
        self.e9 = DilatedConvELU(256, 256, dilation=8)
        self.e10 = ReflectionConv2d(256, 256, kernel_size=3, dilation=16)

        # デコーダ：特徴を段階的に拡大して、入力と同じ大きさの1枚の画像へ戻す。
        self.d1 = ConvELU(256, 128, kernel_size=3, stride=1)
        self.d1_second = ConvELU(128, 128, kernel_size=3)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d3 = ConvELU(128, 64, kernel_size=3, stride=1)
        self.d3_second = ConvELU(64, 64, kernel_size=3)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d5 = ConvELU(64, 32, kernel_size=3, stride=1)
        self.d5_second = ConvELU(32, 32, kernel_size=3)
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d7 = ConvELU(32, 16, kernel_size=3, stride=1)
        self.d7_second = ConvELU(16, 16, kernel_size=3)
        self.d8 = ReflectionConv2d(16, 1, kernel_size=3, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = _assert_4d_image_tensor(x, "x")
        assert channels == self.in_channels, (
            f"x must have {self.in_channels} channels, got {channels}"
        )

        x = self.e1(x)
        assert x.shape == (batch, 32, height, width), tuple(x.shape)
        x = self.e2(x)
        assert x.shape == (batch, 64, height // 2, width // 2), tuple(x.shape)
        x = self.e3(x)
        assert x.shape == (batch, 64, height // 2, width // 2), tuple(x.shape)
        x = self.e4(x)
        assert x.shape == (batch, 128, height // 4, width // 4), tuple(x.shape)
        x = self.e5(x)
        assert x.shape == (batch, 128, height // 4, width // 4), tuple(x.shape)
        x = self.e6(x)
        assert x.shape == (batch, 256, height // 8, width // 8), tuple(x.shape)
        x = self.e7(x)
        assert x.shape == (batch, 256, height // 8, width // 8), tuple(x.shape)
        x = self.e8(x)
        assert x.shape == (batch, 256, height // 8, width // 8), tuple(x.shape)
        x = self.e9(x)
        assert x.shape == (batch, 256, height // 8, width // 8), tuple(x.shape)
        x = self.e10(x)
        assert x.shape == (batch, 256, height // 8, width // 8), tuple(x.shape)

        x = self.d1_second(self.d1(x))
        assert x.shape == (batch, 128, height // 8, width // 8), tuple(x.shape)
        x = self.up1(x)
        assert x.shape == (batch, 128, height // 4, width // 4), tuple(x.shape)
        x = self.d3_second(self.d3(x))
        assert x.shape == (batch, 64, height // 4, width // 4), tuple(x.shape)
        x = self.up2(x)
        assert x.shape == (batch, 64, height // 2, width // 2), tuple(x.shape)
        x = self.d5_second(self.d5(x))
        assert x.shape == (batch, 32, height // 2, width // 2), tuple(x.shape)
        x = self.up3(x)
        assert x.shape == (batch, 32, height, width), tuple(x.shape)
        x = self.d7_second(self.d7(x))
        assert x.shape == (batch, 16, height, width), tuple(x.shape)
        x = self.d8(x)
        assert x.shape == (batch, 1, height, width), tuple(x.shape)

        # 出力を正規化範囲[-1,1]に制限する（tanhではなくクリッピング）。
        out = x.clamp(-1.0, 1.0)
        assert out.shape == (batch, 1, height, width), tuple(out.shape)
        return out


class AnomalyInpaintingGenerator(nn.Module):  # ネットワーク定義: 週平均からの偏差としてSST異常を補完する
    """基準SSTに対する水温偏差を推定する。"""

    def __init__(self, time_steps: int = 9, *, anomaly_scale: float = 2.0 * 5.0 / 35.0,
                 optical_flow=None, flow_interval_hours=6.0, load_flow_weights=True) -> None:
        super().__init__()
        assert time_steps > 0, f"time_steps must be positive, got {time_steps}"
        self.time_steps = time_steps
        if not 0 < anomaly_scale < float("inf"):
            raise ValueError("anomaly_scale must be finite and positive")
        self.register_buffer("anomaly_scale", torch.tensor(float(anomaly_scale)))
        from src.models.raft_features import flow_settings, RaftFlowFeatures, flow_signature
        self.flow_config = flow_settings(optical_flow)
        self.flow_features = None
        if self.flow_config['enabled']:
            feature_class = RaftFlowFeatures
            if self.flow_config['completion'] == 'dfc':
                from src.models.dfc_features import DfcRaftFlowFeatures
                feature_class = DfcRaftFlowFeatures
            self.flow_features = feature_class(self.flow_config, load_pretrained=load_flow_weights)
            # 形式・反復数・移動量尺度・時間間隔を保存し、異なる設定での復元を拒否する。
            self.register_buffer('flow_signature', flow_signature(self.flow_config, flow_interval_hours))
        # RAFT有効時は偏差・観測マスク・横移動・縦移動・フローマスクを直接結合する。
        self.projection = nn.Conv3d(5 if self.flow_features is not None else 2, 1, kernel_size=1)
        self.encoder_decoder = EncoderDecoder2D(in_channels=time_steps)

    def forward(
        self,
        sst_volume: torch.Tensor,
        mask_volume: torch.Tensor,
        weekly_average: torch.Tensor,
        *, return_flow: bool = False,
    ):
        batch, _, time_steps, height, width = _assert_volume_tensor(
            sst_volume,
            "sst_volume",
            self.time_steps,
        )
        assert mask_volume.shape == sst_volume.shape, (
            f"mask_volume must match sst_volume, got {tuple(mask_volume.shape)} "
            f"and {tuple(sst_volume.shape)}"
        )
        _assert_volume_tensor(mask_volume, "mask_volume", self.time_steps)
        _assert_single_time_volume(weekly_average, "weekly_average", batch, height, width)

        # 1枚の基準SSTを時系列方向に複製し、各観測時刻との差分を取れる形にする。
        weekly_feature = weekly_average.repeat(1, 1, time_steps, 1, 1)
        assert weekly_feature.shape == (batch, 1, time_steps, height, width)
        # 温度差はSSTの全温度幅ではなくanomaly_rangeで正規化する。
        # 観測SST－基準SSTを偏差専用の尺度で正規化する。
        anomaly_volume = ((sst_volume - weekly_feature) / self.anomaly_scale).clamp(-1, 1)
        # 欠損画素の偏差入力を0にし、有効・欠損の区別はマスクとして別に渡す。
        anomaly_volume = torch.where(mask_volume > 0, anomaly_volume, 0.0)
        assert anomaly_volume.shape == (batch, 1, time_steps, height, width)

        # 偏差とマスクを結合し、1×1×1畳み込みで入力特徴へ変換する。
        flow = self.flow_features(anomaly_volume, mask_volume) if self.flow_features is not None else None
        fields = [anomaly_volume, mask_volume] + ([flow] if flow is not None else [])
        x = torch.cat(fields, dim=1)
        assert x.shape == (batch, self.projection.in_channels, time_steps, height, width)
        x = self.projection(x)
        assert x.shape == (batch, 1, time_steps, height, width)
        x = x.squeeze(1)
        assert x.shape == (batch, time_steps, height, width)

        pred_anomaly = self.encoder_decoder(x)
        assert pred_anomaly.shape == (batch, 1, height, width), tuple(pred_anomaly.shape)
        return (pred_anomaly, flow) if return_flow else pred_anomaly



def __getattr__(name):
    # 旧チェックポイント・旧呼び出し側との互換用。
    if name == "AverageEstimationGenerator":
        from old_network.old_src.models.average_generator import AverageEstimationGenerator
        return AverageEstimationGenerator
    raise AttributeError(name)


def build_anomaly_generator(config, *, load_flow_weights=True):
    """学習・復元で同じ設定から生成器を構築する。復元時のRAFT重みは保存ファイルから読む。"""
    from src.models.raft_features import validate_flow_config
    from src.utils.normalization import anomaly_to_sst_scale
    settings = validate_flow_config(config)
    return AnomalyInpaintingGenerator(
        time_steps=int(config['data']['time_steps']),
        anomaly_scale=anomaly_to_sst_scale(config['data']),
        optical_flow=settings,
        flow_interval_hours=float(config['data'].get('time_interval_hours', 6)),
        load_flow_weights=load_flow_weights,
    )
