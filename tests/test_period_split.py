# 役割: 年別分割と、隠した対象水温が基準SSTへ漏れないことを検証する。
import copy
import pytest
import torch
from src.datasets.period_split import select_period, select_physical
from src.utils.config import load_config
from visualize.evaluate_period import hide_target
from src.models.temporal_baseline import temporal_mean_nearest


def row(time):
    return dict(time=time,frames=['x']*9,history=['x']*30)


def test_year_boundary_and_overlap():
    cfg=load_config('config_main_training.yaml')
    rows=[row(t) for t in ('2025-01-01T00:00:00','2025-01-30T00:00:00','2025-12-31T23:00:00','2026-01-01T00:00:00','2026-01-30T00:00:00','2026-09-30T23:00:00','2026-10-01T00:00:00')]
    assert select_period(rows,cfg,'train')==rows[1:3]
    assert select_period(rows,cfg,'evaluation')==rows[4:6]
    assert select_physical(rows,cfg)==rows[:3]
    bad=copy.deepcopy(cfg);bad['experiment']['periods']['evaluation']['start']='2025-12-01'
    with pytest.raises(ValueError):select_period(rows,bad,'train')
    assert select_period(rows,{},'train') is rows


def test_hidden_target_does_not_leak_into_mean():
    x=torch.ones(1,1,9,16,16);m=torch.ones_like(x)
    inputs,valid,held=hide_target(x,m,42,0,8)
    changed=x.clone();changed[:,:,-1][held]=999
    other,other_mask,_=hide_target(changed,m,42,0,8)
    torch.testing.assert_close(inputs,other)
    torch.testing.assert_close(valid,other_mask)
    torch.testing.assert_close(inputs[:,:,:-1],x[:,:,:-1])
    torch.testing.assert_close(temporal_mean_nearest(inputs,valid)['baseline'],temporal_mean_nearest(other,other_mask)['baseline'])


def test_evaluation_runs_without_physical_pool(tmp_path,monkeypatch):
    import json
    import sys
    import numpy as np
    import yaml
    from src.preprocessing.common import FORMAT_VERSION,save_frame
    from src.models.generator import build_anomaly_generator
    from src.utils.checkpoint import MODEL_FORMAT
    from visualize.evaluate_period import main
    cfg=load_config('config_main_training.yaml');cfg['training']['device']='cpu'
    cfg['data']['assimilation_root']='/not-present'
    root=tmp_path/'data';root.mkdir()
    frame=save_frame(root,'frame',{'sst':np.full((256,256),20,np.float32),'cloud_mask':np.zeros((256,256),np.uint8)}, {'time':'2026-02-01T00:00:00'})
    settings=dict(cfg['data'],weekly_min_observations=1,monthly_min_observations=1)
    manifest=dict(format_version=FORMAT_VERSION,settings=settings,selection_counts={},samples=[dict(time='2026-02-01T00:00:00',frames=[frame]*9,history=[frame]*30,origin=[0,0])])
    (root/'dataset.json').write_text(json.dumps(manifest));(root/'run.json').write_text('{"status":"complete"}')
    for k in ('lat','lon'):np.save(root/(k+'.npy'),np.arange(256))
    run=tmp_path/'run';(run/'checkpoints/anomaly').mkdir(parents=True)
    (run/'config.yaml').write_text(yaml.safe_dump(cfg))
    model=build_anomaly_generator(cfg)
    torch.save(dict(epoch=20,config=cfg,model_format=MODEL_FORMAT,generator_state_dict=model.state_dict()),run/'checkpoints/anomaly/latest.pth')
    out=tmp_path/'eval'
    monkeypatch.setattr(sys,'argv',['evaluate','--run-dir',str(run),'--data-root',str(root),'--output',str(out),'--device','cpu'])
    main()
    report=json.loads((out/'summary.json').read_text())
    assert report['status']=='complete'
    assert report['metrics']['baseline']['pixels']==64*64
    assert report['metrics']['baseline']['rmse'] < 1e-4
