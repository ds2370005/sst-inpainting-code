# 役割: FlyingChairsで学習済みのRAFTから偏差画像の移動を推定し、追加特徴を作る。
"""隣接時刻の前向きフローと観測可能性マスク。RAFTの重みは固定する。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import hashlib
import math

import torch
from torch import nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHAIRS_SHA256 = 'c6c75465cf995d137f89ca2e2d08594ed390befbb8859f7f65c48bcc8feb0fd7'
DEFAULTS = dict(enabled=False, checkpoint='weights/raft/raft-chairs.pth',
                iterations=12, pair_batch_size=1, flow_scale_pixels=32.0, completion='none', dfc_checkpoints=[], dfc_hole_dilation=2)


def flow_settings(options=None):
    """誤記や未対応の設定を拒否する。無指定ならRAFTを使用しない。"""
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - set(DEFAULTS):
        raise ValueError('optical_flowの設定項目が不正です')
    settings = {**DEFAULTS, **options}
    if type(settings['enabled']) is not bool:
        raise ValueError('optical_flow.enabledは真偽値で指定してください')
    for name in ('iterations', 'pair_batch_size'):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f'{name}は正の整数で指定してください')
    scale = float(settings['flow_scale_pixels'])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('flow_scale_pixelsは有限の正数で指定してください')
    if not isinstance(settings['checkpoint'], str) or not settings['checkpoint']:
        raise ValueError('checkpointにRAFT重みのパスを指定してください')
    if settings['completion'] not in ('none', 'dfc'):
        raise ValueError('completionはnoneまたはdfcです')
    paths = settings['dfc_checkpoints']
    if not isinstance(paths, list) or any(not isinstance(p,str) or not p for p in paths):
        raise ValueError('dfc_checkpointsは重みパスのリストです')
    if settings['completion']=='dfc' and (not settings['enabled'] or not 1<=len(paths)<=3):
        raise ValueError('DFCにはenabled: trueと1～3段階の重みが必要です')
    if type(settings['dfc_hole_dilation']) is not int or settings['dfc_hole_dilation']<0:
        raise ValueError('dfc_hole_dilationは0以上の整数です')
    return settings


def validate_flow_config(config):
    """初回導入は現行の9時刻・256パッチ・自然マスク方式に限定する。"""
    settings = flow_settings(config.get('optical_flow'))
    if settings['enabled']:
        data = config['data']
        if data.get('baseline_method') != 'temporal_mean_nearest' or data.get('baseline_scope', 'patch') != 'patch':
            raise ValueError('RAFTはtemporal_mean_nearest / baseline_scope: patchで使用してください')
        if data['time_steps'] != 9 or data['patch_size'] != 256:
            raise ValueError('RAFT学習は9時刻・256×256パッチに対応しています')
        interval = float(data.get('time_interval_hours', 6))
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError('time_interval_hoursは有限の正数で指定してください')
    return settings


def checkpoint_path(settings):
    """相対パスは実行場所ではなく、プロジェクト直下を基準に解決する。"""
    path = Path(settings['checkpoint']).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_chairs_file(path):
    """公式配布のFlyingChairs専用重みをハッシュで識別する。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'RAFT重みがありません: {path}\npython3 -m data_tools.download_raft_weights を実行してください')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CHAIRS_SHA256:
        raise ValueError('RAFT重みが公式raft-chairs.pthと一致しません。他データで追加学習した重みは使用しません')
    return path


class RaftArguments(SimpleNamespace):
    """公式RAFTの属性アクセスと所属検査に対応する設定容器。"""
    def __contains__(self, name):
        return hasattr(self, name)


def create_raft(settings, load_pretrained=True):
    """通常版RAFTを構築する。復元時は実験チェックポイント内の重みを使う。"""
    from third_party.RAFT.core.raft import RAFT
    model = RAFT(RaftArguments(small=False, mixed_precision=False, alternate_corr=False, dropout=0))
    if load_pretrained:
        path = validate_chairs_file(checkpoint_path(settings))
        state = torch.load(path, map_location='cpu', weights_only=True)
        state = {key.removeprefix('module.'): value for key,value in state.items()}
        model.load_state_dict(state, strict=True)
    return model


def flow_observation_mask(flow, source_valid, destination_valid):
    """移動元と推定移動先の両方で観測できる画素を選ぶ。推定精度の保証ではない。

    引数：
        flow: [B,2,H,W]、第1画像から第2画像への移動量（画素単位）。
        source_valid, destination_valid: [B,1,H,W]の実観測マスク。
    戻り値：
        [B,1,H,W]の真偽値。範囲外・非有限フロー・欠損参照を無効にする。
    """
    b, _, h, w = flow.shape
    yy, xx = torch.meshgrid(torch.arange(h,device=flow.device), torch.arange(w,device=flow.device), indexing='ij')
    finite = torch.isfinite(flow).all(dim=1,keepdim=True)
    safe = torch.where(torch.isfinite(flow),flow,0.)
    x, y = xx+safe[:,0], yy+safe[:,1]
    inside = ((x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)).unsqueeze(1)
    grid = torch.stack((2*x/(w-1)-1,2*y/(h-1)-1),dim=-1)
    # 小数位置では周辺の必要な画素すべてが観測済みの場合だけ採用する。
    sampled = F.grid_sample(destination_valid.float(),grid.float(),mode='bilinear',
                            padding_mode='zeros',align_corners=True)
    return finite & inside & source_valid.bool() & (sampled>=1-1e-6)


class RaftFlowFeatures(nn.Module):
    """偏差を3チャネルに複製し、固定RAFTで横・縦移動と有効マスクを作る。"""
    def __init__(self, settings, *, load_pretrained=True):
        super().__init__()
        self.settings = flow_settings(settings)
        self.raft = create_raft(self.settings, load_pretrained=load_pretrained)
        self.raft.requires_grad_(False)
        self.raft.eval()

    def train(self, mode=True):
        # 生成器を学習モードにしても、RAFTの正規化統計と重みは変更しない。
        super().train(mode)
        self.raft.eval()
        return self

    @torch.no_grad()
    def forward(self, anomaly, mask):
        """[B,1,T,H,W]の偏差から[B,3,T,H,W]の追加特徴を返す。

        偏差は共通の温度幅で[-1,1]へ正規化済みとする。
        隣接8組の前向き移動を各組の前の時刻に配置し、最後の時刻は3特徴とも0。
        横・縦移動はflow_scale_pixelsで割る。有効なゼロ移動と無効は別マスクで区別する。
        """
        if anomaly.ndim!=5 or anomaly.shape[1]!=1 or mask.shape!=anomaly.shape:
            raise ValueError('RAFT入力は同じ形の[B,1,T,H,W]にしてください')
        b, _, t, h, w = anomaly.shape
        if t<2 or min(h,w)<128 or max(h,w)>256 or h%8 or w%8:
            raise ValueError('RAFTは128～256画素・縦横8の倍数・2時刻以上のパッチで使用してください')
        valid = (mask>0)&torch.isfinite(anomaly)
        # 欠損偏差を0に埋めるが、実際に観測された画素とは扱わない。
        a = torch.where(valid,anomaly,0.).float().clamp(-1,1)
        # 原著実装が内部で[-1,1]へ変換するため、その入口の[0,255]へ変換する。
        images = (a+1)*127.5
        first = images[:,0,:-1].reshape(-1,1,h,w)
        second = images[:,0,1:].reshape(-1,1,h,w)
        m1 = valid[:,0,:-1].reshape(-1,1,h,w)
        m2 = valid[:,0,1:].reshape(-1,1,h,w)
        result = torch.zeros((b*(t-1),3,h,w),device=anomaly.device,dtype=torch.float32)
        size = self.settings['pair_batch_size']
        self.raft.eval()
        # GPUメモリを抑えるため画像ペアを少数ずつ処理し、RAFTへの逆伝播は行わない。
        with torch.autocast(device_type=anomaly.device.type, enabled=False):
            for start in range(0,len(first),size):
                stop = min(start+size,len(first))
                usable = m1[start:stop].flatten(1).any(1)&m2[start:stop].flatten(1).any(1)
                if not usable.any():
                    continue
                ids = torch.arange(start,stop,device=anomaly.device)[usable]
                _, flow = self.raft(first[ids].repeat(1,3,1,1),second[ids].repeat(1,3,1,1),
                                    iters=self.settings['iterations'],test_mode=True)
                flow = flow.float()
                observed = flow_observation_mask(flow,m1[ids],m2[ids])
                result[ids,:2] = torch.where(observed,flow/self.settings['flow_scale_pixels'],0.)
                result[ids,2:] = observed.float()
        features = torch.zeros((b,3,t,h,w),device=anomaly.device,dtype=anomaly.dtype)
        features[:,:,:-1] = result.reshape(b,t-1,3,h,w).permute(0,2,1,3,4).to(anomaly.dtype)
        return features


def flow_signature(settings, interval):
    """従来RAFTの署名を保持し、DFC設定が違う重みの誤使用を防ぐ。"""
    values=[1., settings['iterations'], settings['flow_scale_pixels'], float(interval)]
    if settings['completion']=='dfc':
        values += [2., len(settings['dfc_checkpoints']), settings['dfc_hole_dilation']]
    return torch.tensor(values,dtype=torch.float64)
