import numpy as np
import torch
from visualize.evaluate_monthly_gan import sea_mask, covariance, spectrum, EDGES, Results,reconstruct


def test_mask_pairs():
    a=np.arange(100,dtype=float).reshape(10,10)
    land=a%5==0
    ocean=sea_mask(land,a%2==0,a%2==1)
    a[land]=np.nan
    c,n=covariance([a],ocean,3)
    z=a-np.nanmean(a)
    assert n[4,5]==(ocean[1:,2:]&ocean[:-1,:-2]).sum()
    np.testing.assert_allclose(c[0,4,5],np.nanmean(z[1:,2:]*z[:-1,:-2]))
    a[land]=1e9
    np.testing.assert_allclose(c,covariance([a],ocean,3)[0])


def test_domain_peak():
    a=np.broadcast_to(np.sin(np.arange(1650)*2*np.pi/10),(1650,1650))
    mask=np.ones(a.shape,bool)
    mask[100:650,300:900]=False
    p,q=spectrum([a,2*a],mask,2,2)
    np.testing.assert_allclose(q,4*p)
    assert abs(EDGES[p.argmax()]-.05)<.006
    assert abs(p.sum()*.005-.5)<.01


def test_weighted_rmse(tmp_path):
    r=Results()
    for m,e in [('01',1),('01',2),('02',3)]:
        r.point('2026-'+m,'cloud',np.array([e,0]))
    assert r.count['all','all']==3 and r.sse['all','cloud'][0]==14
    r.frame('2026-01',np.ones((2,len(EDGES)-1)))
    r.save(tmp_path)
    assert (tmp_path/'psd.png').exists()


def test_coast():
    class Model:
        anomaly_scale=1
        def __call__(self,x,m,b):
            return b[:,:,0]*0
    class Stage:
        model=Model()
    ocean=np.ones((310,300),bool)
    ocean[100:150]=False
    v=np.full((11,*ocean.shape),20,dtype='f')
    v[:,~ocean]=np.nan
    v[:,180,180]=np.nan
    def raft(x,y):
        return torch.cat([x-y,y-x],1)
    def ref(x,f,d):
        return None,torch.ones_like(x[:,:1]),None
    pair=reconstruct(Stage(),raft,ref,v,ocean,'cpu',2)
    assert np.isnan(pair[:,~ocean]).all()
    np.testing.assert_allclose(pair[:,180,180],[20,21])
    assert pair[0,0,0]==pair[1,0,0]


def test_himawari_frequency_limit(tmp_path):
    from visualize.evaluate_monthly_gan import frequency_edges
    dy=111.195*.02
    dx=dy*np.cos(np.deg2rad(33.5))
    edges=frequency_edges(dy,dx)
    assert len(edges)==45 and edges[-1]==.220 and edges[-1]<.5/dy<.225
    a=np.broadcast_to(np.sin(np.arange(1650)*2*np.pi/10)[:,None],(1650,1650))
    p=spectrum([a,a],np.ones(a.shape,bool),dy,dx)
    assert p.shape==(2,44)
    assert abs(edges[p[0].argmax()] - 1/(10*dy))<.005
    result=Results(edges)
    result.frame('2026-01',p)
    result.save(tmp_path)
    assert len((tmp_path/'psd.csv').read_text().splitlines())==89


def test_nn_direct_windows(monkeypatch):
    # 6時間ごとに1℃上がる系列で、3窓の順序・補間・中央時刻を確認する。
    def forbidden(*args):
        raise AssertionError('NN直結で偏差生成器が呼ばれました')
    monkeypatch.setattr('visualize.evaluate_monthly_gan.predict_full', forbidden)
    v = np.broadcast_to(np.arange(11, dtype='f')[:, None, None]+10, (11,256,256)).copy()
    v[:,100,100] = np.nan
    v[9,120,120] = np.nan
    ocean = np.ones((256,256), bool)
    ocean[0,0] = False

    def raft(x,y):
        return torch.cat([y-x,x-y],1)

    def ref(x,f,d):
        torch.testing.assert_close(x[0,:,100,100],torch.tensor([14.,15.,16.]))
        torch.testing.assert_close(x[0,:,120,120],torch.tensor([14.,14.5,15.625]))
        return None, torch.ones_like(x[:,:1])*.25, None

    pair = reconstruct(None,raft,ref,v,ocean,'cpu',1)
    np.testing.assert_allclose(pair[:,100,100],[15,15.25],atol=1e-5)
    assert np.isnan(pair[:,0,0]).all()


def test_nn_training_images():
    from src.train.flow_gan_check_data import nn_images
    x = torch.arange(10.,21.).view(1,11,1,1).expand(1,11,4,4).clone()
    mask = torch.ones_like(x)
    mask[:,:,0,0] = 0
    mask[:,9,3,3] = 0
    x[mask==0] = -999.
    images = nn_images(x,mask,torch.ones(1,1,4,4))
    torch.testing.assert_close(images[0,:,0,0],torch.tensor([14.,15.,16.]))
    torch.testing.assert_close(images[0,:,3,3],torch.tensor([14.,14.5,15.625]))
