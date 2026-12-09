# テスト: DFC補完特徴の保持、固定重み、設定の識別を確認する。
import numpy as np
import torch
from torch import nn
from src.models import raft_features as rf
from src.models import dfc_features as df
from src.models.generator import AnomalyInpaintingGenerator


class FakeRaft(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(()))
    def forward(self,x,y,**kwargs):
        flow=torch.zeros(len(x),2,*x.shape[-2:],device=x.device)
        return flow,flow


class FakeCompletion(nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(()),requires_grad=False)
    def complete(self,f,b,hf,hb):
        assert not torch.is_grad_enabled()
        self.holes=hf
        out=f.copy();out[:,0]=2
        return out,b,[]


def test_completed_holes_reach_generator_and_weights_frozen(monkeypatch):
    monkeypatch.setattr(rf,'create_raft',lambda *a,**kw:FakeRaft())
    monkeypatch.setattr(df,'XuFlowCompletion',FakeCompletion)
    options=dict(enabled=True,completion='dfc',dfc_checkpoints=['unused'])
    model=AnomalyInpaintingGenerator(time_steps=9,optical_flow=options)
    model.train()
    x=torch.rand(1,1,9,256,256);mask=torch.ones_like(x);mask[:,:,:,40:50,40:50]=0
    prediction,flow=model(x,mask,torch.zeros(1,1,1,256,256),return_flow=True)
    assert flow[0,0,0,45,45]==2/32  # 欠損内の補完フローを消さない。
    assert flow[0,2,0,45,45]==1
    assert not flow[:,:,-1].any()
    assert not flow.requires_grad
    prediction.mean().backward()
    assert model.projection.weight.grad is not None
    assert all(p.grad is None and not p.requires_grad for p in model.flow_features.parameters())
    assert not model.flow_features.completion.training
    assert any(k.startswith('flow_features.completion.') for k in model.state_dict())
    assert not torch.equal(model.flow_signature,rf.flow_signature(rf.flow_settings(dict(enabled=True)),6))
    # 同じ構成の復元時は外部重みなしで保存状態を戻せる。
    other=AnomalyInpaintingGenerator(time_steps=9,optical_flow=options,load_flow_weights=False)
    other.load_state_dict(model.state_dict(),strict=True)


def test_completion_stays_eval(monkeypatch):
    from src.models import xu_flow_completion as xu
    class Tiny(nn.Module):
        def __init__(self,**kwargs):
            super().__init__();self.layer=nn.BatchNorm2d(2)
    monkeypatch.setattr(xu,'Flow_Branch_Multi',Tiny)
    module=xu.XuFlowCompletion(['missing'],load_pretrained=False,verbose=False)
    module.train(True)
    assert not module.training and not module.models[0].training
    assert all(not p.requires_grad for p in module.parameters())
