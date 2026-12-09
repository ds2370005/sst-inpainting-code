# 役割: 固定RAFTの往復フローを固定DFCで補完し、GANの追加特徴として渡す。
import numpy as np
import torch
import torch.nn.functional as F
from src.models.raft_features import RaftFlowFeatures, flow_observation_mask
from src.models.xu_flow_completion import XuFlowCompletion


class DfcRaftFlowFeatures(RaftFlowFeatures):
    """補完後の横・縦移動と利用可能マスク。マスクは精度の保証ではない。"""
    def __init__(self, settings, *, load_pretrained=True):
        super().__init__(settings, load_pretrained=load_pretrained)
        self.completion = XuFlowCompletion(self.settings['dfc_checkpoints'],
                                          load_pretrained=load_pretrained, verbose=False)
        self.completion.eval()

    def train(self, mode=True):
        # 親GANのモード切替でも固定補完器は評価モードに保つ。
        super().train(mode)
        self.completion.eval()
        return self

    @torch.no_grad()
    def forward(self, anomaly, mask):
        if anomaly.ndim != 5 or anomaly.shape[1] != 1 or mask.shape != anomaly.shape:
            raise ValueError('DFC入力は同形の[B,1,T,H,W]が必要です')
        b, _, t, h, w = anomaly.shape
        if t < 2 or min(h,w) < 128 or max(h,w) > 256 or h%8 or w%8:
            raise ValueError('DFC特徴は128～256画素・8の倍数・2時刻以上に対応します')
        valid = (mask > 0) & torch.isfinite(anomaly)
        images = (torch.where(valid, anomaly, 0.).float().clamp(-1,1)+1)*127.5
        result = torch.zeros(b,3,t,h,w,device=anomaly.device,dtype=anomaly.dtype)
        radius = self.settings['dfc_hole_dilation']
        self.raft.eval()
        # 各サンプルの時系列だけで補完し、バッチをまたいで情報を混ぜない。
        with torch.autocast(device_type=anomaly.device.type, enabled=False):
            for sample in range(b):
                if not valid[sample].any():
                    continue
                raw, holes = [], []
                for reverse in (False, True):
                    first, second = images[sample,0,:-1,None], images[sample,0,1:,None]
                    m1, m2 = valid[sample,0,:-1,None], valid[sample,0,1:,None]
                    if reverse:
                        first, second, m1, m2 = second, first, m2, m1
                    flows = torch.zeros(t-1,2,h,w,device=anomaly.device)
                    for start in range(0,t-1,self.settings['pair_batch_size']):
                        stop = min(start+self.settings['pair_batch_size'],t-1)
                        usable = m1[start:stop].flatten(1).any(1) & m2[start:stop].flatten(1).any(1)
                        ids = torch.arange(start,stop,device=anomaly.device)[usable]
                        if len(ids):
                            _, f = self.raft(first[ids].repeat(1,3,1,1),second[ids].repeat(1,3,1,1),
                                             iters=self.settings['iterations'],test_mode=True)
                            flows[ids] = f.float()
                    known = flow_observation_mask(flows,m1,m2)
                    missing = (~known).float()
                    if radius:
                        missing = F.max_pool2d(missing,2*radius+1,stride=1,padding=radius)
                    # 不正値を補完器へ渡さず、欠損として扱う。
                    raw.append(torch.nan_to_num(flows).cpu().numpy())
                    holes.append(missing[:,0].bool().cpu().numpy())
                completed, _, _ = self.completion.complete(raw[0],raw[1],holes[0],holes[1])
                flow = torch.from_numpy(np.asarray(completed,dtype=np.float32)).to(anomaly.device)
                # 元の雲マスクを再適用すると補完フローが消えるため、範囲内かだけを判定。
                ones = torch.ones(t-1,1,h,w,device=anomaly.device,dtype=torch.bool)
                available = flow_observation_mask(flow,ones,ones)
                fields = torch.cat([torch.where(available,flow/self.settings['flow_scale_pixels'],0.),
                                    available.float()],dim=1)
                result[sample,:,:-1] = fields.permute(1,0,2,3).to(anomaly.dtype)
        return result
