# 役割: 固定した第1段階の復元後に、信頼できる別時刻の観測を移送して局所補正する。
import math
import torch
from torch import nn
import torch.nn.functional as F
from src.models.raft_features import create_raft, flow_settings
from src.models.generator import build_anomaly_generator
from src.models.temporal_baseline import temporal_mean_nearest
from src.utils.checkpoint import load_generator_state


def warp(source, flow):
    """対象→参照フローで参照画像を逆ワープする。dxは右、dyは下、単位は画素。"""
    _, _, h, w = source.shape
    y,x=torch.meshgrid(torch.arange(h,device=source.device),torch.arange(w,device=source.device),indexing='ij')
    finite=torch.isfinite(flow).all(1,keepdim=True)
    safe=torch.nan_to_num(flow)
    xx=x+safe[:,0]; yy=y+safe[:,1]
    inside=((xx>=0)&(xx<=w-1)&(yy>=0)&(yy<=h-1)).unsqueeze(1)&finite
    grid=torch.stack((2*xx/(w-1)-1,2*yy/(h-1)-1),-1)
    return F.grid_sample(source,grid,align_corners=True,padding_mode='zeros'),inside


class FrozenReconstruction(nn.Module):
    """既存の平均＋NN補間GANを固定し、11時刻から前・対象・後の3枚を復元する。"""
    def __init__(self, checkpoint):
        super().__init__()
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.config=state['config']; data=self.config['data']
        if data.get('baseline_method')!='temporal_mean_nearest' or data.get('baseline_scope','patch')!='patch':
            raise ValueError('第1段階はパッチ内の9時刻平均＋NN補間方式を指定してください')
        if data['time_steps']!=9 or self.config.get('optical_flow',{}).get('enabled',False):
            raise ValueError('第1段階はフロー追加なし・9時刻の重みを指定してください')
        self.model=build_anomaly_generator(self.config,load_flow_weights=False)
        load_generator_state(self.model,state)
        self.requires_grad_(False);self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self,sst_c,mask,ocean):
        # sst_c/mask=[B,11,H,W]。対象時刻は添字9、未来1時刻も使うオフライン方式。
        if sst_c.ndim!=4 or sst_c.shape[1]!=11 or mask.shape!=sst_c.shape:
            raise ValueError('同形の[B,11,H,W]が必要です')
        d=self.config['data'];lo,hi=d['min_temp'],d['max_temp']
        normalized=torch.where(mask.bool(),2*(sst_c-lo)/(hi-lo)-1,0.)
        restored=[]
        for start in range(3):
            x=normalized[:,None,start:start+9];m=mask[:,None,start:start+9]
            # 第1段階は学習時の既存処理をそのまま使用。海陸判定は後段で必ず適用する。
            base=temporal_mean_nearest(x,m)['baseline']
            pred=base+self.model(x,m,base.unsqueeze(2))*self.model.anomaly_scale
            restored.append((pred+1)*(hi-lo)/2+lo)
        return torch.cat(restored,1)


class FrozenFlowTransport(nn.Module):
    """復元画像でフローを推定するが、移送する温度は元の観測値だけを使う。"""
    def __init__(self, settings):
        super().__init__();self.settings=dict(settings)
        for key in ('fb_max_pixels','photometric_max_c','trigger_c'):
            if not math.isfinite(float(settings[key])) or float(settings[key])<0:
                raise ValueError(f'{key}は有限の非負数が必要です')
        if not settings['max_temp']>settings['min_temp']:raise ValueError('温度幅が不正です')
        kind=settings.get('raft_weights_kind','chairs')
        if kind not in ('chairs','sst'):raise ValueError('RAFT重み種別はchairsまたはsstです')
        options=flow_settings(dict(enabled=True,checkpoint=settings['raft_checkpoint'],iterations=settings['iterations']))
        self.raft=create_raft(options,load_pretrained=(kind=='chairs'))
        if kind=='sst':
            # 将来のSST事前学習重み用。単位・前処理が違う重みの誤接続を拒否する。
            from src.models.raft_features import checkpoint_path
            checkpoint=torch.load(checkpoint_path(options),map_location='cpu',weights_only=True)
            expected=dict(representation='sst_celsius_rgb',min_temp=settings['min_temp'],max_temp=settings['max_temp'])
            if checkpoint.get('input_spec')!=expected:raise ValueError('SST事前学習RAFTの入力条件が不一致です')
            self.raft.load_state_dict(checkpoint['raft_state_dict'],strict=True)
        self.requires_grad_(False);self.eval()

    def train(self,mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self,restored,observed,mask,ocean):
        # 3枚は前・対象・後。正解水温はこの関数へ渡さない。
        if restored.shape!=observed.shape or mask.shape!=observed.shape or restored.shape[1]!=3:
            raise ValueError('前・対象・後の同形[B,3,H,W]が必要です')
        target=restored[:,1:2]; total=torch.zeros_like(target); count=torch.zeros_like(target)
        fb_sum=torch.zeros_like(target)
        s=self.settings
        def rgb(x):
            return ((x-s['min_temp'])/(s['max_temp']-s['min_temp'])).clamp(0,1).repeat(1,3,1,1)*255
        for i in (0,2):
            source=restored[:,i:i+1]
            _, f=self.raft(rgb(target),rgb(source),iters=s['iterations'],test_mode=True)
            _, back=self.raft(rgb(source),rgb(target),iters=s['iterations'],test_mode=True)
            reverse,inside=warp(back,f)
            error=torch.linalg.vector_norm(f+reverse,dim=1,keepdim=True)
            valid_source=mask[:,i:i+1].bool() & ocean.bool() & torch.isfinite(observed[:,i:i+1])
            values=torch.where(valid_source,observed[:,i:i+1],0.)
            moved,_=warp(values,f); supported,_=warp(valid_source.float(),f)
            warped_base,_=warp(source,f)
            eligible=inside & (supported>=1-1e-6) & ocean.bool()
            eligible &= torch.isfinite(error) & (error<=s['fb_max_pixels'])
            eligible &= (warped_base-target).abs()<=s['photometric_max_c']
            total+=torch.where(eligible,moved,0.);count+=eligible.float()
            fb_sum+=torch.where(eligible,error,0.)
        candidate=torch.where(count>0,total/count.clamp_min(1),target)
        difference=candidate-target
        gate=(count>0)&(~mask[:,1:2].bool())&ocean.bool()&(difference.abs()>=s['trigger_c'])
        return dict(base=target,candidate=candidate,support=count/2,
                    fb_error=fb_sum/count.clamp_min(1),gate=gate.float(),
                    observed=torch.where(mask[:,1:2].bool(),observed[:,1:2],0.),
                    observed_mask=mask[:,1:2].float(),ocean=ocean.float())


class LocalFlowRefiner(nn.Module):
    """ゼロ補正で開始する局所残差CNN。観測済み・根拠なし・陸域は変更しない。"""
    def __init__(self,max_correction_c=2.0):
        super().__init__();self.max_correction_c=float(max_correction_c)
        if not 0<self.max_correction_c<100:raise ValueError('補正幅は0～100℃の範囲で指定してください')
        self.net=nn.Sequential(nn.Conv2d(7,32,3,padding=1),nn.ReLU(),
                               nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,1,3,padding=1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,fields):
        b=fields['base'];delta=fields['candidate']-b
        x=torch.cat([b/35,fields['candidate']/35,delta/5,fields['support'],
                     fields['fb_error']/5,fields['observed_mask'],fields['ocean']],1)
        correction=torch.tanh(self.net(x))*self.max_correction_c
        gate=fields['gate']*(1-fields['observed_mask'])*fields['ocean']
        refined=b+gate*correction
        output=torch.where(fields['observed_mask'].bool(),fields['observed'],refined)
        return dict(refined=output,correction=gate*correction,gate=gate)


def supervised_refinement_loss(pred,truth,valid):
    """隠した正解がある海上欠損だけでMSEと隣接勾配誤差を計算する。"""
    valid=valid.bool()&torch.isfinite(truth)
    if not valid.any():raise ValueError('欠損内の正解水温がありません。後段学習には別途教師データが必要です')
    error=pred-torch.where(valid,truth,0.)
    mse=error[valid].square().mean();gradient=pred.sum()*0
    for dim in (-1,-2):
        pair=valid.narrow(dim,1,valid.shape[dim]-1)&valid.narrow(dim,0,valid.shape[dim]-1)
        diff=torch.diff(error,dim=dim)
        if pair.any():gradient=gradient+diff[pair].abs().mean()
    return mse+0.1*gradient
