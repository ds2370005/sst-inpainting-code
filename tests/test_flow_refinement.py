# テスト: 後段接続の方向、情報漏洩防止、観測保持、教師データの必要性を確認する。
import numpy as np
import pytest
import torch
from torch import nn
from src.models import flow_refinement as fr


class StaticRaft(nn.Module):
    def __init__(self):super().__init__();self.p=nn.Parameter(torch.ones(()))
    def forward(self,a,b,**kw):
        f=torch.zeros(len(a),2,*a.shape[-2:]);return f,f


def test_warp_translation():
    x=torch.arange(5.).view(1,1,1,5).expand(1,1,4,5)
    flow=torch.zeros(1,2,4,5);flow[:,0]=1
    sampled,inside=fr.warp(x,flow)
    torch.testing.assert_close(sampled[:,:,:,:-1],x[:,:,:,1:])
    assert not inside[:,:,:,-1].any()


def test_observation_transport_and_no_support(monkeypatch):
    monkeypatch.setattr(fr,'create_raft',lambda *a,**kw:StaticRaft())
    module=fr.FrozenFlowTransport(dict(raft_checkpoint='unused',iterations=1,min_temp=0,max_temp=35,
                                      fb_max_pixels=1,photometric_max_c=2,trigger_c=.25))
    restored=torch.full((1,3,16,16),20.)
    observed=restored.clone();observed[:,0]=21;observed[:,2]=21
    mask=torch.ones_like(observed);mask[:,1,:,8:]=0
    observed[:,1,:,8:]=float('nan')
    ocean=torch.ones(1,1,16,16);ocean[:,:,:,15]=0
    fields=module(restored,observed,mask,ocean)
    assert fields['gate'][0,0,5,10]==1 and fields['gate'][0,0,5,5]==0
    assert fields['candidate'][0,0,5,10]==21
    assert fields['gate'][0,0,5,15]==0
    mask[:,0]=0;mask[:,2]=0
    fields=module(restored,observed,mask,ocean)
    assert not fields['gate'].any() and not fields['support'].any()
    assert not fields['candidate'].requires_grad
    module.train();assert not module.training and not module.raft.training


def test_zero_start_preservation_and_training():
    shape=(1,1,16,16)
    fields={k:torch.ones(shape) for k in ('support','gate','ocean')}
    fields.update(base=torch.full(shape,20.),candidate=torch.full(shape,21.),fb_error=torch.zeros(shape),
                  observed=torch.full(shape,19.),observed_mask=torch.zeros(shape))
    fields['observed_mask'][:,:,:,:3]=1;fields['gate'][:,:,:,10:]=0
    model=fr.LocalFlowRefiner();out=model(fields)
    assert (out['refined'][:,:,:,:3]==19).all()
    assert (out['refined'][:,:,:,3:]==20).all()
    truth=torch.full(shape,21.);valid=fields['gate'].bool()&~fields['observed_mask'].bool()
    loss=fr.supervised_refinement_loss(out['refined'],truth,valid);loss.backward()
    assert model.net[-1].weight.grad.abs().sum()>0
    with torch.no_grad():model.net[-1].bias.fill_(1.)
    out=model(fields)
    assert (out['refined'][:,:,:,10:]==20).all()
    assert (out['refined'][:,:,:,:3]==19).all()
    assert out['correction'].abs().max()<=2
    with pytest.raises(ValueError):fr.supervised_refinement_loss(out['refined'],truth,torch.zeros_like(valid))


def test_first_stage_uses_correct_windows():
    class FakeGenerator(nn.Module):
        anomaly_scale=.2
        def forward(self,x,m,b):return torch.zeros_like(b[:,:,0])
    module=fr.FrozenReconstruction.__new__(fr.FrozenReconstruction);nn.Module.__init__(module)
    module.config={'data':{'min_temp':0,'max_temp':35}};module.model=FakeGenerator()
    seq=torch.arange(11.).view(1,11,1,1).expand(1,11,8,8)
    result=module(seq,torch.ones_like(seq),torch.ones(1,1,8,8))
    torch.testing.assert_close(result[0,:,0,0],torch.tensor([4.,5.,6.]))


def test_cache_training_inference_roundtrip(tmp_path):
    import json,yaml
    from types import SimpleNamespace
    from src.train.flow_refinement import train,infer,CacheDataset
    shape=(1,256,256)
    config={'flow':{'test':True},'refiner':{'max_correction_c':2.},
            'training':{'epochs':1,'batch_size':1,'learning_rate':.001}}
    cfg=tmp_path/'config.yaml';cfg.write_text(yaml.safe_dump(config))
    meta=dict(format='local_flow_refinement_v1',target_time='2025-05-10T00:00:00',time_interval_hours=6,
              base_sha256='base',raft_sha256='raft',flow_settings=config['flow'])
    arrays={k:np.ones(shape,dtype='float32') for k in ('gate','support','ocean','truth_mask')}
    arrays.update(base=np.full(shape,20,dtype='float32'),candidate=np.full(shape,21,dtype='float32'),
                  observed=np.zeros(shape,dtype='float32'),observed_mask=np.zeros(shape,dtype='float32'),
                  fb_error=np.zeros(shape,dtype='float32'),truth_c=np.full(shape,21,dtype='float32'),metadata=np.array(json.dumps(meta)))
    cache=tmp_path/'cache.npz';np.savez(cache,**arrays)
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(dict(split='train',start='2025-01-01',end='2025-12-31',files=['cache.npz'])))
    train(SimpleNamespace(config=str(cfg),manifest=str(manifest),output=str(tmp_path/'run'),device='cpu'))
    infer(SimpleNamespace(checkpoint=str(tmp_path/'run/latest.pth'),input=str(cache),output=str(tmp_path/'result.npz'),device='cpu'))
    with np.load(tmp_path/'result.npz') as z:
        assert np.isfinite(z['refined']).all() and (z['refined']>20).any()
    manifest.write_text(json.dumps(dict(split='evaluation',start='2025-01-01',end='2025-12-31',files=['cache.npz'])))
    with pytest.raises(ValueError):CacheDataset(manifest)


def test_existing_checkpoint_can_be_frozen_and_connected(tmp_path):
    from src.models.generator import build_anomaly_generator
    from src.utils.config import load_config
    from src.utils.checkpoint import MODEL_FORMAT
    config=load_config('config_temporal_mean_patch.yaml')
    generator=build_anomaly_generator(config)
    path=tmp_path/'base.pth'
    torch.save(dict(config=config,model_format=MODEL_FORMAT,generator_state_dict=generator.state_dict()),path)
    frozen=fr.FrozenReconstruction(path);frozen.train()
    x=torch.full((1,11,256,256),20.);mask=torch.ones_like(x);mask[:,:,30:40,30:40]=0
    out=frozen(x,mask,torch.ones(1,1,256,256))
    assert out.shape==(1,3,256,256) and torch.isfinite(out).all()
    assert not out.requires_grad and not frozen.model.training
    assert all(not p.requires_grad for p in frozen.parameters())


def test_bad_reverse_flow_is_rejected(monkeypatch):
    class BadReverse(StaticRaft):
        def forward(self,a,b,**kw):
            f=torch.ones(len(a),2,*a.shape[-2:])*3
            return f,f
    monkeypatch.setattr(fr,'create_raft',lambda *a,**kw:BadReverse())
    flow=fr.FrozenFlowTransport(dict(raft_checkpoint='unused',iterations=1,min_temp=0,max_temp=35,
                                    fb_max_pixels=1,photometric_max_c=2,trigger_c=.25))
    x=torch.full((1,3,16,16),20.);m=torch.ones_like(x);m[:,1]=0
    out=flow(x,x,m,torch.ones(1,1,16,16))
    assert not out['support'].any() and not out['gate'].any()
