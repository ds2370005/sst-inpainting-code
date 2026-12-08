# 役割: 未学習期間の観測画素を対象時刻だけ隠し、基準SSTと復元SSTの誤差を比較する。
"""自然雲の下の真値評価ではない。全時刻に共通の人工雲は適用しない。"""
import argparse
import csv
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from src.datasets.unified_dataset import UnifiedSSTDataset
from src.models.generator import build_anomaly_generator
from src.models.temporal_baseline import temporal_mean_nearest
from src.utils.checkpoint import load_generator_state
from src.utils.normalization import anomaly_to_sst_scale
from src.utils.config import load_config


def hide_target(sst, mask, seed, index, size):
    """対象時刻だけの固定乱数ブロックを隠し、平均にも隠した真値が入らないようにする。"""
    rng=np.random.default_rng(np.random.SeedSequence([seed,index]))
    h,w=sst.shape[-2:]
    if not 0 < size <= min(h,w):
        raise ValueError('隠すブロックの大きさが不正です')
    y=int(rng.integers(h-size+1)); x=int(rng.integers(w-size+1))
    held=torch.zeros_like(mask[:,:,-1],dtype=torch.bool)
    held[...,y:y+size,x:x+size]=True
    held &= mask[:,:,-1].bool()
    values=sst.clone(); valid=mask.clone()
    valid[:,:,-1][held]=0;values[:,:,-1][held]=0
    return values,valid,held


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--block-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--max-samples',type=int,default=None,help='動作確認専用。本評価では指定しない')
    a=p.parse_args(); started=time.perf_counter()
    config=load_config(a.run_dir/'config.yaml')
    if not config.get('experiment',{}).get('periods'):
        raise ValueError('学習・評価の期間定義がある本学習のrun-dirを指定してください')
    if config['data'].get('baseline_method')!='temporal_mean_nearest' or config['data'].get('baseline_scope')!='patch':
        raise ValueError('現在の評価は9時刻平均＋最近傍補間のパッチ方式が対象です')
    if a.max_samples is not None and a.max_samples <= 0:
        raise ValueError('max-samplesは正の値にしてください')
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError('空の出力先を指定してください')
    device=torch.device(a.device)
    checkpoint=a.run_dir/'checkpoints/anomaly/latest.pth'
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved.get('epoch') != int(config['training']['epochs']):
        raise ValueError('最終エポックの重みではありません')
    if saved.get('config',{}).get('experiment') != config['experiment']:
        raise ValueError('重みと期間設定が一致しません')
    dataset=UnifiedSSTDataset(a.data_root,config,stage='anomaly',split='evaluation',include_physical=False)
    model=build_anomaly_generator(config,load_flow_weights=False).to(device)
    load_generator_state(model,saved);model.eval()
    factor=(config['data']['max_temp']-config['data']['min_temp'])/2
    totals=defaultdict(lambda:np.zeros(4,np.float64))
    n=len(dataset) if a.max_samples is None else min(len(dataset),a.max_samples)
    a.output.mkdir(parents=True,exist_ok=True)
    state=dict(status='running',scope='held_out_target_observations_with_synthetic_block',
               periods=config['experiment']['periods'],seed=a.seed,block_size=a.block_size,
               checkpoint=str(checkpoint.resolve()),candidate_samples=len(dataset),requested_samples=n,
               partial=a.max_samples is not None,metrics_unit='degC',
               note='重複するパッチ画素は各サンプルで数える。自然雲下の真値・独立テスト精度ではない。')
    (a.output/'summary.json').write_text(json.dumps(state,ensure_ascii=False,indent=2))
    skipped=0
    with (a.output/'samples.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['index','time','row','column','pixels','baseline_rmse_C','model_rmse_C'])
        with torch.no_grad():
            for i in range(n):
                sample=dataset[i]; row=dataset.samples[i]
                sst=sample['sst_volume'][None].to(device); mask=sample['mask_volume'][None].to(device)
                inputs,valid,held=hide_target(sst,mask,a.seed,i,a.block_size)
                if not held.any():
                    skipped+=1;continue
                baseline=temporal_mean_nearest(inputs,valid)['baseline'].to(device)
                anomaly=model(inputs,valid,baseline.unsqueeze(2))
                pred=baseline+anomaly*anomaly_to_sst_scale(config['data'])
                metrics=[]
                for name,field in [('baseline',baseline),('model',pred)]:
                    err=((field-sst[:,:,-1])[held]*factor).cpu().numpy().astype(np.float64)
                    if not np.isfinite(err).all():
                        raise ValueError('評価値に非有限値があります')
                    v=np.array([err.size,np.abs(err).sum(),np.square(err).sum(),err.sum()])
                    totals[name]+=v;totals[row['time'][:7]+'/'+name]+=v
                    metrics.append(float(np.sqrt(np.mean(err**2))))
                writer.writerow([i,row['time'],*row['origin'],int(held.sum()),*metrics])
                if i==0 or (i+1)%100==0:
                    print(f'評価 {i+1}/{n}: baseline RMSE={metrics[0]:.4f}, model RMSE={metrics[1]:.4f} ℃',flush=True)
    state.update(status='complete',skipped_no_observations=skipped,elapsed_seconds=time.perf_counter()-started,
                 metrics={key:dict(pixels=int(v[0]),mae=float(v[1]/v[0]),rmse=float(np.sqrt(v[2]/v[0])),bias=float(v[3]/v[0])) for key,v in totals.items()})
    if not totals:
        raise ValueError('評価可能な画素がありません')
    (a.output/'summary.json').write_text(json.dumps(state,ensure_ascii=False,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(10,3),constrained_layout=True)
    for ax,key in zip(axes,('rmse','mae','bias')):
        ax.bar(['Baseline','Network'],[state['metrics'][name][key] for name in ('baseline','model')])
        ax.set_title(key.upper());ax.set_ylabel('deg C')
    fig.savefig(a.output/'metrics.png',dpi=150);plt.close(fig)
    print(f'評価完了: {a.output}',flush=True)


if __name__=='__main__':
    main()
