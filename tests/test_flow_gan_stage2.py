# 役割: 実RAFTを通るフロー損失の勾配と、観測保存・特徴量の数値を検査する。
import pytest
import torch
from pathlib import Path
from src.models.flow_features import flow_features, DifferentiableFrozenRAFT
from src.models.local_refiner import FlowGANRefiner
from src.models.flow_discriminator import FlowDiscriminator


def test_features_zero_and_translation():
    f=torch.zeros(1,2,16,16,requires_grad=True)
    features=flow_features(f)
    assert features.shape==(1,3,16,16)
    features.sum().backward()
    assert torch.isfinite(f.grad).all()
    f=torch.ones(1,2,16,16)*2
    assert torch.allclose(flow_features(f)[:,2],torch.full((1,16,16),8**.5/32))


def test_refiner_constant_field_has_no_border_correction():
    model = FlowGANRefiner()
    with torch.no_grad():
        for layer in model.net[::2]:
            layer.weight.fill_(0.01)
            layer.bias.zero_()
    images = torch.full((1, 3, 32, 32), 15.)
    _, correction, _ = model(images, torch.zeros(1, 6, 32, 32), None)
    assert correction.abs().max() < 1e-5


def test_full_field_gate_and_local_detail():
    model=FlowGANRefiner()
    restored=torch.full((1,3,32,32),15.)
    features=torch.zeros(1,6,32,32)
    features[:,3,:,16:]=8
    disc=torch.nn.Conv2d(3,1,1,bias=False)
    with torch.no_grad():
        disc.weight.fill_(1)
        for layer in model.net[::2]:
            layer.weight.zero_()
            layer.bias.zero_()
            layer.weight[0,0,1,1]=1
    assert torch.allclose(model(restored,features,disc)[1],torch.zeros_like(restored[:,:1]),atol=1e-6)
    restored[:,0,16,[8,24]]=25
    refined,delta,gate=model(restored,features,disc)
    assert delta[0,0,16,8]>100*delta[0,0,16,24]>0
    assert not gate.requires_grad
    assert torch.equal(refined,restored[:,1:2]+delta)


def test_real_raft_gradient_and_frozen_weights():
    path=Path('weights/raft/raft-chairs.pth')
    if not path.exists():pytest.skip('公式RAFT重みがローカルにありません')
    torch.set_num_threads(2);torch.manual_seed(17)
    raft=DifferentiableFrozenRAFT(str(path),iterations=1)
    refiner=FlowGANRefiner();disc=FlowDiscriminator()
    # 128は公式RAFT相関ピラミッドの最小検査サイズ。実データCLIは256。
    y,x=torch.meshgrid(torch.arange(128),torch.arange(128),indexing='ij')
    im=17+3*torch.sin(x/9)+2*torch.cos(y/13)
    restored=torch.stack([im.roll(i,1) for i in (0,2,4)])[None]
    mask=torch.ones(1,1,128,128);mask[:,:,32:96,32:96]=0
    refined,_,_=refiner(restored,torch.zeros(1,6,128,128),disc)
    before=[p.detach().clone() for p in raft.parameters()]
    flow=raft(restored[:,:1],refined)
    loss=torch.nn.functional.softplus(-disc(flow_features(flow))).mean()
    loss.backward()
    norm=sum(p.grad.square().sum() for p in refiner.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(norm) and norm>0
    assert all(p.grad is None and torch.equal(p,q) for p,q in zip(raft.parameters(),before))
    optimizer=torch.optim.Adam(refiner.parameters(),lr=1e-4)
    previous=refiner.net[-1].weight.detach().clone();optimizer.step()
    assert not torch.equal(previous,refiner.net[-1].weight)


def test_smoke_cli_core(tmp_path):
    """合成キャッシュで実RAFTを含む1更新・時間記録・画像保存まで確認する。"""
    import json
    import numpy as np
    from types import SimpleNamespace
    from src.train.train_stage2 import spec, save, train
    if not Path('weights/raft/raft-chairs.pth').exists():pytest.skip('RAFT重みなし')
    torch.set_num_threads(2)
    a=SimpleNamespace(command='train',raft_checkpoint='weights/raft/raft-chairs.pth',iterations=1,
        stage1_cache=str(tmp_path/'stage'),real_cache=str(tmp_path/'real'),output=str(tmp_path/'out'),
        device='cpu',epochs=1,steps=1,smoke=True,seed=42,lr=1e-4,lambda_rec=1.,lambda_residual=.01,
        lambda_flow=.1,start='2025-01-01',end='2025-12-31')
    sig=spec(a)
    y,x=np.mgrid[:256,:256]
    im=(17+3*np.sin(x/9)+2*np.cos(y/13)).astype('float32')
    restored=np.stack([np.roll(im,i,1) for i in (0,2,4)])
    mask=np.ones((1,256,256),dtype='float32');mask[:,64:192,64:192]=0
    common=dict(times=['2025-05-01T00:00:00','2025-05-03T12:00:00'],grid_sha256=['test','test'],timings_seconds={})
    save(tmp_path/'stage/a.npz',dict(sig,**common,kind='stage1',base_sha256='synthetic_fixture'),
         restored=restored,features=np.zeros((6,256,256),dtype='float32'),observed=restored[1:2],mask=mask)
    save(tmp_path/'real/a.npz',dict(sig,**common,kind='real'),features=np.zeros((3,256,256),dtype='float32'))
    train(a)
    report=json.loads((tmp_path/'out/report.json').read_text())
    assert report['status']=='smoke_passed'
    assert report['last_update']['flow_only_refiner_grad_norm']>0
    assert report['last_update']['raft_unchanged']
    assert (tmp_path/'out/epoch_001.png').is_file()
    with np.load(tmp_path/'out/preview.npz') as z:
        assert np.allclose(z['refined'],z['base']+z['correction'])
        for region in (mask==0,mask==1):
            assert np.any(z['correction'][region]!=0)
    # 不一致のRAFT反復数は重い学習を開始する前に拒否する。
    a.iterations=2;a.output=str(tmp_path/'rejected')
    with pytest.raises(ValueError,match='不一致'):train(a)
