# 役割: 月別最新版選択、欠損値、時空間対応、深度不明の保持を確認する。
from datetime import datetime
from types import SimpleNamespace
import csv
import json
import numpy as np
from netCDF4 import Dataset
from data_tools.download_iquam import select_files
from data_tools.match_iquam import match,nearest_axis,nearest_time


def test_versions_and_coordinates():
    base='202602-STAR-L2i_GHRSST-SST-iQuam-V2.10-v01.0-fv'
    html=''.join(f'<a href="{base}{v}.nc">x</a>' for v in ('02.0','10.0'))
    assert select_files(html,['202602'])['202602'].endswith('fv10.0.nc')
    assert nearest_axis(np.array([30.,29.,28.]),29.1)==1
    assert nearest_time([datetime(2026,1,1),datetime(2026,1,1,1)],datetime(2026,1,1,0,30))==0


def test_matchup(tmp_path):
    raw=tmp_path/'raw';raw.mkdir();root=tmp_path/'sat';root.mkdir()
    np.save(root/'lat.npy',[30.,29.]);np.save(root/'lon.npy',[130.,131.])
    frame=root/'f';frame.mkdir()
    np.save(frame/'sst.npy',np.array([[np.nan,20.],[20.,20.]]))
    np.save(frame/'cloud_mask.npy',np.array([[1,0],[0,0]],np.uint8))
    np.save(frame/'valid_mask.npy',np.array([[0,1],[1,1]],np.uint8))
    (root/'run.json').write_text('{"status":"complete"}')
    (root/'dataset.json').write_text(json.dumps(dict(settings=dict(patch_size=2,time_interval_hours=6,time_steps=9),himawari_frames=[dict(time='2026-01-30T00:00:00',path='f')])))
    with Dataset(raw/'202601_iquam_fv02.0.nc','w') as ds:
        ds.createDimension('obs',3)
        data=dict(lat=[30]*3,lon=[130]*3,sst=[293.15]*3,quality_level=[5,4,5],platform_type=[2,2,4],depth=[-1]*3,year=[2026]*3,month=[1]*3,day=[30]*3,hour=[0,0,2],minute=[10]*3,second=[0]*3)
        for k,v in data.items():
            var=ds.createVariable(k,'f8',('obs',),fill_value=-1);var[:]=v
            if k=='sst':var.units='kelvin'
        ds.createVariable('platform_id',str,('obs',))[:]=np.array(['A','B','C'],object)
    out=tmp_path/'out'
    match(SimpleNamespace(input=raw,satellite_root=root,output=out,start='20260101',end='20260131',platform_types=[2,4],max_minutes=30,max_km=3))
    rows=list(csv.DictReader((out/'matches.csv').open()))
    assert len(rows)==1
    assert rows[0]['depth_m']=='' and rows[0]['cloud_missing']=='1'
    assert rows[0]['nine_frames_available']=='0'
    assert abs(float(rows[0]['sst_celsius'])-20)<1e-6
    assert rows[0]['time_difference_seconds']=='-600.0'
    summary=json.loads((out/'summary.json').read_text())
    assert summary['counts']['no_time_match']==1
