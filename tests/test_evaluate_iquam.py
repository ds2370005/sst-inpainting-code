# 役割: ブイ評価の月別集計と、実モデルによる推論・画像出力を検証する。
import csv
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml
from visualize.evaluate_iquam import summarize, run


def test_monthly_weighting():
    rows = [dict(buoy_time='2026-01-31', subset='cloud', sst_celsius=0, baseline_c=1, model_c=1),
            dict(buoy_time='2026-02-01', subset='cloud', sst_celsius=0, baseline_c=3, model_c=3),
            dict(buoy_time='2026-02-02', subset='cloud', sst_celsius=0, baseline_c=3, model_c=3)]
    result = summarize(rows, ['2026-01','2026-02','2026-03'])
    get = lambda p: next(r for r in result if r['subset']=='cloud' and r['method']=='model' and r['period']==p)
    assert get('overall')['mse'] == pytest.approx(19/3)
    assert get('overall')['rmse'] == pytest.approx(np.sqrt(19/3))
    assert get('equal_month_mean')['mse'] == 5
    assert get('equal_month_mean')['rmse'] == 2
    assert get('2026-03')['mse'] is None


def test_inference_and_previews(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    from src.utils.config import load_config
    from src.models.generator import build_anomaly_generator
    from src.utils.checkpoint import MODEL_FORMAT
    cfg = load_config('config_main_training.yaml')
    root = tmp_path/'data'; frame = root/'frame'; frame.mkdir(parents=True)
    values = np.full((256,256),20,np.float32); values[128,128] = np.nan
    np.save(frame/'sst.npy',values)
    np.save(frame/'valid_mask.npy',np.isfinite(values))
    np.save(frame/'cloud_mask.npy',~np.isfinite(values))
    target = datetime(2026,2,1)
    stamps = {target-timedelta(days=k) for k in range(30)} | {target-timedelta(hours=6*k) for k in range(9)}
    (root/'dataset.json').write_text(json.dumps(dict(settings=cfg['data'],himawari_frames=[dict(time=t.isoformat(),path='frame') for t in sorted(stamps)])))
    (root/'run.json').write_text('{"status":"complete"}')
    model = build_anomaly_generator(cfg)
    folder = tmp_path/'run'; (folder/'checkpoints/anomaly').mkdir(parents=True)
    (folder/'config.yaml').write_text(yaml.safe_dump(cfg))
    torch.save(dict(epoch=20,config=cfg,model_format=MODEL_FORMAT,generator_state_dict=model.state_dict()),folder/'checkpoints/anomaly/latest.pth')
    matches = tmp_path/'matches';matches.mkdir()
    (matches/'summary.json').write_text(json.dumps(dict(status='complete',satellite_root=str(root))))
    row = dict(buoy_time=target.isoformat(),satellite_time=target.isoformat(),frame_path='frame',
               patch_row=0,patch_column=0,row=128,column=128,cloud_missing=1,sst_celsius=19)
    with (matches/'matches.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    output=tmp_path/'output'
    run(SimpleNamespace(run_dir=folder,data_root=root,matchups=matches,output=output,device='cpu',
                        batch_size=2,preview_count=1,seed=42,max_patches=None))
    report=json.loads((output/'summary.json').read_text())
    assert report['status']=='complete'
    metric=next(r for r in report['metrics'] if r['subset']=='cloud' and r['method']=='baseline' and r['period']=='overall')
    assert metric['mse']==pytest.approx(1,abs=1e-4)
    assert (output/'preview_000.png').exists()
    assert (output/'input_000.png').exists()
    with np.load(output/'preview_000.npz') as saved:
        assert np.isnan(saved['mean_before_fill'][128,128])
        assert saved['baseline'][128,128]==pytest.approx(20,abs=1e-4)
