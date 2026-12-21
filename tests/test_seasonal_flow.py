"""季節境界、格子の向き、欠損時の統計、タイル接続を検査する。"""
import numpy as np
import torch
from src.preprocessing.seasonal_flow import schedule, fields, update, summarize, estimate


def test_calendar():
    plan=schedule()
    assert [len(t) for t in plan.values()]==[359,368,368,364]
    assert len(set(sum(plan.values(),[])))==1459


def test_rotation_and_statistics():
    for lat in [np.arange(8),np.arange(8)[::-1]]:
        lon=np.arange(10)
        x,y=np.meshgrid(lon,lat)
        f=np.stack([-y,x*np.sign(lat[1]-lat[0])]).astype(float)
        state=np.zeros((6,3,8,10))
        update(state,fields(f,lat,lon))
        f[:,2,2]=np.nan
        update(state,fields(-f,lat,lon))
        z=summarize(state)
        assert z['curl_mean'][4,4]==0 and z['curl_std'][4,4]==2
        assert z['abs_curl_mean'][4,4]==2 and z['divergence_mean'][4,4]==0
        assert z['u_count'][2,2]==1 and z['curl_count'][2,3]==1
        assert z['speed_mean'][4,4]>0 and z['u_mean'][4,4]==0


def test_tile_edges():
    a=np.ones((202,223),np.float32)
    a[8,8]=np.nan
    def fake(x,y):
        return torch.cat((x,torch.zeros_like(y)),1)
    u,v=estimate(fake,a,a,'cpu')
    assert np.isnan(u[8,8]) and np.isnan(u[8,7]) and np.isnan(u[:,-1]).all()
    assert np.all(u[:,190:194]==1) and v[-1,-2]==0
