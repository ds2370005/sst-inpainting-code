"""月別参照の位置・欠測と、固定RAFTを含む一括処理を検査する。"""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
import pytest
from src.models.seasonal_encoder import reference
from src.train.seasonal_gan import run, digest, write_json
from src.preprocessing.seasonal_flow import STEP
from src.train.jcope_encoder import monthly_schedule
from src.train.seasonal_gan import target_month, monthly_loss
from src.train.train_stage2 import save


def test_offset():
    x=np.arange(36,dtype='f').reshape(1,6,6)
    n=np.full((6,6),10)
    n[2,2]=0
    mu,sd,ok=reference(dict(mean=x,std=x,count=n),[2,1],8,'cpu')
    assert mu[0,0,0,0].item()==pytest.approx(3.25)
    assert ok[0,0,0,0] and not ok[0,0,1,1]


def test_smoke(tmp_path):
    weights=Path('weights/raft/raft-chairs.pth')
    if not weights.exists():
        pytest.skip('RAFT重みなし')
    torch.set_num_threads(3)
    root=tmp_path
    frames=[]
    for key in ['lat','lon']:
        np.save(root/f'{key}.npy',np.arange(320,dtype='f'))
    y,x=np.mgrid[:320,:320]
    im=(17+np.sin(x/7)+np.cos(y/11)).astype('f')
    for times in monthly_schedule(True).values():
        for i,t in enumerate([times[0],times[0]+STEP]):
            name=str(len(frames))
            (root/name).mkdir()
            np.save(root/name/'sst.npy',np.roll(im,i,1))
            frames.append(dict(time=t.isoformat(),path=name))
    write_json(root/'simulation.json',dict(units='degC',frames=frames))
    restored=np.stack([np.roll(im,i,1)[:256,:256] for i in range(3)])
    save(root/'sample.npz',{},restored=restored,features=np.zeros((6,256,256),'f'),
         mask=np.ones_like(restored[:1]),observed=restored[1:2])
    sig=dict(grid_sha256=[digest(root/f'{k}.npy') for k in ('lat','lon')],
             flow=dict(iterations=4,raft_sha256=digest(weights)))
    row=dict(path='sample.npz',sha256=digest(root/'sample.npz'),origin=[0,0],target_time='2026-04-01T00:00:00Z')
    write_json(root/'manifest.json',dict(signature=sig,status='complete',stage1=[row]))
    a=SimpleNamespace(weights=weights,input=root,stage1=root,raw=root,output=root/'out',
                      device='cpu',cache=root/'cache',smoke=True,epochs=1,ae_epochs=1,
                      strength=.1,phase='all',resume=False)
    run(a)
    assert json.loads((a.output/'month_gradient.json').read_text())['weighted']>0
    assert (a.output/'gan.pth').exists()
    assert len(list(a.output.glob('features*.png')))==17
    with np.load(a.output/'epoch_01_sample_0.npz') as z:
        assert np.isfinite(z['refined']).all() and np.any(z['correction'])
        assert 'gate' not in z and z['month']=='202504'


def test_month():
    groups=monthly_schedule()
    assert len(groups)==12 and sum(map(len,groups.values()))==1459
    assert all(key==t.strftime('%Y%m') for key,ts in groups.items() for t in ts)
    assert target_month(dict(target_time='2026-01-01T00:00:00Z'))=='202501'
    x=torch.ones(2,3,1,2,requires_grad=True)
    loss=monthly_loss(torch.nn.Identity(),x,(0,32,torch.tensor([[[[True,False]]]])))
    loss.backward()
    assert loss.item()==.5 and (x.grad[...,0]>0).all() and not x.grad[...,1].any()
