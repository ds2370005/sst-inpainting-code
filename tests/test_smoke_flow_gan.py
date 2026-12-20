# 役割: 一括smokeの日時・位置選択、段階順序、失敗時停止を検査する。
import json
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timedelta
import numpy as np
import pytest
from src.train import smoke_flow_gan as pipeline


@pytest.fixture
def dataset(tmp_path,monkeypatch):
    root=tmp_path/'sat';sim=tmp_path/'sim';root.mkdir();sim.mkdir()
    times=[datetime(2025,5,1)+timedelta(hours=i*6) for i in range(11)]
    samples=[dict(time=times[end].isoformat(),frames=[str(i) for i in range(end-8,end+1)]) for end in (8,9,10)]
    (root/'dataset.json').write_text(json.dumps(dict(settings={'time_interval_hours':6},samples=samples)))
    (sim/'simulation.json').write_text(json.dumps(dict(units='degC',frames=[dict(time=t.isoformat(),path=str(i)) for i,t in enumerate(times)])))
    for base in (root,sim):
        np.save(base/'lat.npy',np.arange(256));np.save(base/'lon.npy',np.arange(258))
    def read(base,path,key='sst'):
        if key=='land_mask':
            land=np.zeros((256,258),bool);land[:,0]=True;return land
        im=np.ones((256,258),np.float32)*17
        if Path(base)==root and path=='9':im[:128,1:]=np.nan
        return im
    monkeypatch.setattr(pipeline,'read_array',read)
    return root,sim,times


def test_selection(dataset):
    root,sim,times=dataset
    chosen=pipeline.select_patch(root,sim,'2025-01-01','2025-12-31')
    assert chosen['target_time']==times[9].isoformat()
    assert chosen['satellite_origin']==[0,1]
    assert chosen['simulation_origin']==[0,0]
    assert chosen['observed_pixels']==32768
    with pytest.raises(ValueError,match='そろいません'):
        pipeline.select_patch(root,sim,'2025-01-01','2025-12-31',row=0,col=0)
    with pytest.raises(ValueError,match='そろいません'):
        pipeline.select_patch(root,sim,'2025-05-02','2025-12-31')


def args(tmp_path,dataset):
    root,sim,_=dataset
    checkpoint=tmp_path/'base.pth';checkpoint.write_bytes(b'fixture')
    return SimpleNamespace(data_root=str(root),simulation_root=str(sim),base_checkpoint=str(checkpoint),
        raft_checkpoint=str(checkpoint),run_dir=str(tmp_path/'run'),cache_dir=str(tmp_path/'cache'),
        start='2025-01-01',end='2025-12-31',target_time=None,row=None,col=None,iterations=4,device='cpu',seed=42)


def test_pipeline_order_and_no_overwrite(tmp_path,dataset,monkeypatch):
    a=args(tmp_path,dataset);calls=[]
    monkeypatch.setattr(pipeline,'validate_chairs_file',lambda p:None)
    def step(name,argv,out,summary):
        calls.append((name,argv))
        if name=='04_smoke':
            (out/'smoke').mkdir();(out/'smoke/report.json').write_text('{"status":"smoke_passed"}')
    monkeypatch.setattr(pipeline,'run_step',step)
    pipeline.run(a)
    assert [name for name,_ in calls]==['01_real','02_prepare','03_stage1','04_smoke']
    assert json.loads((Path(a.run_dir)/'pipeline.json').read_text())['status']=='smoke_passed'
    assert '--smoke' in calls[-1][1]
    with pytest.raises(FileExistsError):pipeline.run(a)


def test_pipeline_failure_stops_following_stages(tmp_path,dataset,monkeypatch):
    a=args(tmp_path,dataset);calls=[]
    monkeypatch.setattr(pipeline,'validate_chairs_file',lambda p:None)
    def fail(name,argv,out,summary):
        calls.append(name);raise RuntimeError('テスト用の前処理失敗')
    monkeypatch.setattr(pipeline,'run_step',fail)
    with pytest.raises(RuntimeError,match='前処理失敗'):pipeline.run(a)
    assert calls==['01_real']
    assert json.loads((Path(a.run_dir)/'pipeline.json').read_text())['status']=='failed'


def test_run_step_logs_process_failure(tmp_path):
    (tmp_path/'logs').mkdir();summary={'stages':{}}
    with pytest.raises(RuntimeError,match='終了コード'):
        pipeline.run_step('failure',['module_that_does_not_exist_for_smoke_test'],tmp_path,summary)
    assert summary['stages']['failure']['returncode']!=0
    assert 'No module named' in (tmp_path/'logs/failure.log').read_text()
