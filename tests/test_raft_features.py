# テスト: RAFTの方向・欠損マスク・重み固定・学習と復元の接続を検査する。
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.models import raft_features as rf
from src.models.generator import AnomalyInpaintingGenerator, build_anomaly_generator
from src.utils.checkpoint import MODEL_FORMAT, load_generator_state
from src.utils.config import load_config


class KnownFlow(nn.Module):
    """右へ1画素移動する模擬RAFT。入力と実行時の勾配状態も記録する。"""
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(()))
        self.calls=[]

    def forward(self, first, second, **kwargs):
        self.calls.append((first.detach().clone(),second.detach().clone(),torch.is_grad_enabled()))
        f=torch.zeros(first.shape[0],2,*first.shape[-2:],device=first.device)
        f[:,0]=self.weight
        return f,f


@pytest.fixture
def fake_raft(monkeypatch):
    monkeypatch.setattr(rf,'create_raft',lambda *a,**k:KnownFlow())


def test_destination_validity_and_direction():
    f=torch.zeros(1,2,4,5);f[:,0]=1
    source=torch.ones(1,1,4,5);target=source.clone();target[:,:,1,3]=0
    good=rf.flow_observation_mask(f,source,target)
    assert not good[:,:,:,-1].any()
    assert not good[0,0,1,2]  # 右隣の移動先が欠損。
    assert good[0,0,1,3]
    f[0,0,0,0]=float('nan')
    assert not rf.flow_observation_mask(f,source,target)[0,0,0,0]
    f=torch.zeros_like(f);f[:,0]=.5
    assert not rf.flow_observation_mask(f,source,target)[0,0,1,2]
    assert not rf.flow_observation_mask(f,source,target)[0,0,1,3]


def test_features_use_anomalies_masks_and_last_slot(fake_raft):
    module=rf.RaftFlowFeatures({'enabled':True,'pair_batch_size':2})
    module.train()
    a=torch.zeros(1,1,3,128,128);a[:,:,0]=-.5;a[:,:,1]=.5
    mask=torch.ones_like(a);mask[:,:,1,4,5]=0
    a[:,:,1,4,5]=float('nan')
    out=module(a,mask)
    assert out.shape==(1,3,3,128,128)
    assert torch.isfinite(out).all() and not out.requires_grad
    assert not out[:,:,-1].any()
    assert out[0,0,0,10,10]==1/32
    assert not out[0,2,0,4,4]  # 前向きフローの移動先が欠損。
    first,second,grad=module.raft.calls[0]
    assert first.shape[1]==3 and first[0,0,0,0]==63.75
    assert second[0,0,0,0]==191.25 and second[0,0,4,5]==127.5
    assert not grad and not module.raft.training
    assert all(not p.requires_grad for p in module.raft.parameters())


def test_all_missing_pair_is_skipped(fake_raft):
    module=rf.RaftFlowFeatures({'enabled':True})
    x=torch.zeros(1,1,9,128,128)
    assert not module(x,x).any()
    assert not module.raft.calls


def test_generator_direct_concat_and_frozen_raft(fake_raft):
    model=AnomalyInpaintingGenerator(optical_flow={'enabled':True})
    assert model.projection.in_channels==5
    seen=[]
    hook=model.projection.register_forward_pre_hook(lambda m,a:seen.append(a[0].detach()))
    sst=torch.zeros(1,1,9,160,160);sst[:,:,1:]=.1
    mask=torch.ones_like(sst);baseline=torch.zeros(1,1,1,160,160)
    pred,features=model(sst,mask,baseline,return_flow=True)
    pred.square().mean().backward()
    assert seen[0].shape==(1,5,9,160,160)
    assert torch.equal(seen[0][:,2:],features)
    assert model.projection.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.flow_features.parameters())
    hook.remove()


def test_checkpoint_rejects_old_and_changed_settings(fake_raft):
    model=AnomalyInpaintingGenerator(optical_flow={'enabled':True})
    saved={'model_format':MODEL_FORMAT,'generator_state_dict':model.state_dict()}
    old=AnomalyInpaintingGenerator()
    with pytest.raises(ValueError,match='RAFT有無'):
        load_generator_state(old,saved)
    changed=AnomalyInpaintingGenerator(optical_flow={'enabled':True,'flow_scale_pixels':16})
    with pytest.raises(ValueError,match='移動量尺度'):
        load_generator_state(changed,saved)
    clone=AnomalyInpaintingGenerator(optical_flow={'enabled':True},load_flow_weights=False)
    load_generator_state(clone,saved)
    assert torch.equal(clone.flow_features.raft.weight,model.flow_features.raft.weight)


def test_config_disallows_full_domain_and_unknown_fields():
    config=load_config('config_temporal_mean_raft.yaml')
    assert rf.validate_flow_config(config)['enabled']
    config['data']['baseline_scope']='full_domain'
    with pytest.raises(ValueError,match='patch'):
        rf.validate_flow_config(config)
    with pytest.raises(ValueError):
        rf.flow_settings({'model':'raft_small'})


def test_gan_update_keeps_raft_fixed(fake_raft):
    from src.train.train_anomaly import build_anomaly_training_components,train_one_epoch
    cfg=load_config('config_temporal_mean_raft.yaml')
    cfg['training'].update(device='cpu',batch_size=1,baseline_log_interval=0)
    g,d,og,od=build_anomaly_training_components(cfg,torch.device('cpu'))
    frozen={k:v.clone() for k,v in g.flow_features.state_dict().items()}
    old=g.projection.weight.detach().clone()
    sst=torch.rand(1,1,9,256,256)*.2
    mask=torch.ones_like(sst)
    batch=dict(sst_volume=sst,mask_volume=mask,target_sst=sst[:,:,-1],
               target_mask=mask[:,:,-1],assimilation_sst=sst[:,:,0])
    metrics=train_one_epoch(generator=g,discriminator=d,loader=[batch],optimizer_g=og,
                            optimizer_d=od,config=cfg,device=torch.device('cpu'),max_batches=1)
    assert all(np.isfinite(v) for v in metrics.values())
    assert not torch.equal(g.projection.weight,old)
    assert all(torch.equal(v,frozen[k]) for k,v in g.flow_features.state_dict().items())
    ids={id(p) for group in og.param_groups for p in group['params']}
    assert not any(id(p) in ids for p in g.flow_features.parameters())


def test_reconstruction_exports_flow_without_external_weights(fake_raft,tmp_path):
    from src.infer.reconstruct import run_reconstruction
    cfg=load_config('config_temporal_mean_raft.yaml')
    cfg['optical_flow']['checkpoint']='missing-not-required-for-reconstruction.pth'
    model=build_anomaly_generator(cfg,load_flow_weights=False).eval()
    path=tmp_path/'model.pth'
    torch.save(dict(model_format=MODEL_FORMAT,config=cfg,generator_state_dict=model.state_dict()),path)
    inp=tmp_path/'input.npz';out=tmp_path/'out.npz'
    sst=np.zeros((1,1,9,256,256),np.float32)
    np.savez(inp,sst_volume=sst,mask_volume=np.ones_like(sst),
             monthly_average=sst[:,:,:1],monthly_mask=np.ones_like(sst[:,:,:1]))
    result=run_reconstruction(config=cfg,average_checkpoint=None,anomaly_checkpoint=path,
                              input_path=inp,output_path=out,device=torch.device('cpu'))
    assert result['flow_pixels'].shape==(1,2,9,256,256)
    assert result['flow_pixels'][0,0,0,10,10]==1
    assert not result['flow_valid_mask'][:,:,-1].any()
    assert np.isfinite(result['pred_sst']).all()


def test_real_chairs_weight_and_cpu_forward():
    """重みが配置済みの場合だけ、通信なしで実RAFTの読み込みと推論を確認する。"""
    path=rf.checkpoint_path(rf.flow_settings())
    if not path.exists():
        pytest.skip('実RAFT用の公式重みが未配置')
    module=rf.RaftFlowFeatures({'enabled':True,'iterations':2})
    a=torch.rand(1,1,2,128,128)*2-1
    output=module(a,torch.ones_like(a))
    assert output.shape==(1,3,2,128,128) and torch.isfinite(output).all()
    assert not output[:,:,-1].any()


def test_plot_vectors_and_mask(tmp_path):
    from visualize.visualize_raft import plot_flow
    a=np.zeros((2,16,16),np.float32)
    f=np.zeros((2,2,16,16),np.float32);f[0,0]=1
    valid=np.zeros_like(a,dtype=bool);valid[0,:,:-1]=True
    path=tmp_path/'flow.png'
    plot_flow(a,np.ones_like(valid),f,valid,path,6)
    assert path.stat().st_size>1000


def test_wrong_chairs_file_is_rejected(tmp_path):
    path=tmp_path/'raft-chairs.pth';path.write_bytes(b'wrong weight')
    with pytest.raises(ValueError,match='一致しません'):
        rf.validate_chairs_file(path)
