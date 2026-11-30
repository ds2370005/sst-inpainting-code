# 役割: 9時刻の観測からフローで水温を運び、対象時刻の人工雲内で平均法と比較する。
"""JCOPEによる水温輸送の診断。GANの学習や実海流の精度評価は行わない。"""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.temporal_baseline import temporal_mean_nearest
from src.models.raft_features import create_raft, flow_settings, checkpoint_path, CHAIRS_SHA256
from visualize.visualize_raft_jcope_check import parse_time, select_patch, sample_at


def baseline_and_inputs(sst, masks):
    """隠した値を参照せず基準SSTを作成し、RAFT専用入力の欠損を基準値で補う。"""
    observed = np.where(masks, sst, 0).astype(np.float32)
    result = temporal_mean_nearest(torch.from_numpy(observed)[None,None],
                                   torch.from_numpy(masks.astype(np.float32))[None,None])
    baseline = result['baseline'][0,0].numpy()
    filled = np.where(masks, observed, baseline[None]).astype(np.float32)
    return baseline, filled


def transport(source, observed, target_to_source, source_to_target, fb_threshold):
    """対象格子から観測元を参照する。対象時刻が欠損でも候補を許可する。"""
    # 補完値を水温候補に混ぜないよう、補間に必要な元画素すべての観測を要求する。
    support = sample_at(observed.astype(float), target_to_source) >= 1-1e-6
    values = sample_at(np.where(observed, source, 0), target_to_source)
    reverse = np.stack([sample_at(c, target_to_source) for c in source_to_target])
    fb_error = np.linalg.norm(target_to_source + reverse, axis=0)
    valid = support & np.isfinite(values) & np.isfinite(fb_error) & (fb_error <= fb_threshold)
    return np.where(valid, values, np.nan), valid, fb_error


def metrics(prediction, truth, region):
    """指定領域で℃単位の誤差を測る。正解はこの評価処理だけで使用する。"""
    valid = region & np.isfinite(prediction)
    if not valid.any():
        return dict(pixels=0, rmse_c=None, mae_c=None, bias_c=None)
    error = prediction[valid]-truth[valid]
    return dict(pixels=int(valid.sum()), rmse_c=float(np.sqrt(np.mean(error**2))),
                mae_c=float(np.abs(error).mean()), bias_c=float(error.mean()))


def load_sequence(root, start_index, hours, origin):
    """ファイルの並びではなく日時から9時刻を選び、同じ海上パッチを取り出す。"""
    manifest=json.loads((root/'simulation.json').read_text())
    if manifest.get('units')!='degC': raise ValueError('℃単位の整列済みJCOPEが必要です')
    rows=manifest['frames']
    if not 0<=start_index<len(rows): raise ValueError('開始番号が範囲外です')
    start=parse_time(rows[start_index]['time'])
    selected=[]
    for i in range(9):
        matches=[r for r in rows if parse_time(r['time'])==start+timedelta(hours=i*hours)]
        if len(matches)!=1: raise ValueError(f'{start+timedelta(hours=i*hours)}が一意に見つかりません')
        selected.append(matches[0])
    fields=[np.load(root/r['path']/'sst.npy',mmap_mode='r',allow_pickle=False) for r in selected]
    if any(f.shape!=fields[0].shape for f in fields): raise ValueError('格子形状が不一致です')
    valid=np.logical_and.reduce([np.isfinite(f) for f in fields])
    _,origin=select_patch(np.where(valid,fields[0],np.nan),origin=origin)
    return np.stack([select_patch(f,origin=origin)[0] for f in fields]),selected,origin


def load_masks(path, seed):
    """実観測マスクの9時刻の並びを保持する。複数サンプルがある場合だけ無作為選択。"""
    with np.load(path,allow_pickle=False) as data: masks=np.array(data['mask_volume'])
    if masks.ndim==5 and masks.shape[1]==1: masks=masks[:,0]
    elif masks.ndim==3: masks=masks[None]
    if masks.ndim!=4 or masks.shape[1:]!=(9,256,256) or not np.isin(masks,[0,1]).all():
        raise ValueError(f'9時刻の0/1観測マスクが必要です: {masks.shape}')
    index=int(np.random.default_rng(seed).integers(len(masks)))
    return masks[index].astype(bool),index


def plot(sst,masks,baseline,candidate,hybrid,count,path):
    """正解・観測・平均・輸送候補・補完結果を同じ水温スケールで表示する。"""
    fig,axs=plt.subplots(2,4,figsize=(17,8),constrained_layout=True)
    cmap=plt.get_cmap('turbo').copy();cmap.set_bad('lightgray')
    fields=[sst[-1],np.where(masks[-1],sst[-1],np.nan),baseline,candidate,hybrid,count,
            np.where(~masks[-1],np.abs(baseline-sst[-1]),np.nan),
            np.where(~masks[-1],np.abs(hybrid-sst[-1]),np.nan)]
    titles=['Target truth (evaluation only)','Target observed','Nine-frame mean + nearest',
            'Transport candidates (gray: unavailable)','Transport + baseline fallback','Number of accepted sources',
            'Baseline error inside clouds','Hybrid error inside clouds']
    maxerr=max(float(np.nanmax(fields[6])),float(np.nanmax(fields[7])),1e-6)
    for i,(ax,field,title) in enumerate(zip(axs.flat,fields,titles)):
        im=ax.imshow(field,cmap=cmap if i<5 else 'magma',vmin=0,
                     vmax=35 if i<5 else (8 if i==5 else maxerr))
        ax.set_title(title);fig.colorbar(im,ax=ax,label='sources' if i==5 else 'deg C')
    fig.suptitle('JCOPE transport diagnosis / final frame target / no GAN training')
    fig.savefig(path,dpi=140);plt.close(fig)


def run(a):
    if a.output.exists() and any(a.output.iterdir()): raise ValueError('空の出力先を指定してください')
    if not np.isfinite([a.hours,a.fb_threshold]).all() or a.hours<=0 or a.fb_threshold<0:
        raise ValueError('時間差・往復誤差の閾値が不正です')
    sst,rows,origin=load_sequence(a.input,a.start_index,a.hours,a.origin)
    masks,index=load_masks(a.cloud_input,a.seed)
    if masks[-1].all(): raise ValueError('対象時刻に人工欠損がないため評価できません')
    baseline,filled=baseline_and_inputs(sst,masks)
    settings=flow_settings(dict(checkpoint=a.checkpoint,iterations=a.iterations))
    model=create_raft(settings).to(a.device).eval().requires_grad_(False)
    def infer(first,second):
        def tensor(x):
            return torch.from_numpy(np.clip(x/35,0,1).astype(np.float32)*255)[None,None].repeat(1,3,1,1).to(a.device)
        with torch.no_grad(),torch.autocast(device_type=torch.device(a.device).type,enabled=False):
            _,f=model(tensor(first),tensor(second),iters=a.iterations,test_mode=True)
        result=f[0].cpu().numpy()
        if not np.isfinite(result).all(): raise ValueError('RAFT出力が非有限です')
        return result
    candidates=[];valids=[];flows=[];backflows=[];errors=[]
    for i in range(8):
        print(f'輸送 {i+1}/8: 対象時刻 ⇄ {rows[i]["time"]}',flush=True)
        # 初期検証は隣接フローを合成せず、対象と各過去時刻を直接比較する。
        backward=infer(filled[-1],filled[i]);forward=infer(filled[i],filled[-1])
        values,valid,fb=transport(sst[i],masks[i],backward,forward,a.fb_threshold)
        candidates.append(values);valids.append(valid);flows.append(backward);backflows.append(forward);errors.append(fb)
    candidates=np.stack(candidates);valids=np.stack(valids);count=valids.sum(axis=0)
    candidate=np.full(baseline.shape,np.nan)
    np.divide(np.nansum(candidates,axis=0),count,out=candidate,where=count>0)
    hybrid=np.where(count>0,candidate,baseline)
    hidden=~masks[-1];available=hidden & (count>0)
    report=dict(source_root=str(a.input.resolve()),normalization_range_c=[0,35],frames=rows,origin=list(origin),target_index=8,interval_hours=a.hours,
                cloud_input=str(a.cloud_input.resolve()),mask_sample=index,seed=a.seed,
                cloud_fractions=[float((~m).mean()) for m in masks],
                target_missing_pixels=int(hidden.sum()),candidate_coverage=float(available.sum()/hidden.sum()),
                baseline_all_hidden=metrics(baseline,sst[-1],hidden),
                hybrid_all_hidden=metrics(hybrid,sst[-1],hidden),
                baseline_candidate_region=metrics(baseline,sst[-1],available),
                transport_candidate_region=metrics(candidate,sst[-1],available),
                checkpoint=str(checkpoint_path(settings)),weights_sha256=CHAIRS_SHA256,
                iterations=a.iterations,fb_threshold_px=a.fb_threshold,
                method='対象と過去8時刻の直接往復フロー。RAFT入力のみ平均で欠損補完。候補値は実観測画素のみから取得。',
                caveat='往復整合性は正確さを保証しない。共通の平均で埋めた領域は見かけのゼロ移動を誘発し得る。')
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'transport.npz',truth_sequence=sst,observation_masks=masks,
                        baseline=baseline,raft_inputs=filled,candidates=candidates,candidate_mean=candidate,
                        candidate_count=count,hybrid=hybrid,target_to_source=np.stack(flows),
                        source_to_target=np.stack(backflows),fb_error=np.stack(errors),candidate_valid=valids)
    (a.output/'statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    plot(sst,masks,baseline,candidate,hybrid,count,a.output/'transport.png')
    print(json.dumps(report,ensure_ascii=False,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--cloud-input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start-index',type=int,default=0)
    p.add_argument('--hours',type=float,default=6)
    p.add_argument('--origin',type=int,nargs=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fb-threshold',type=float,default=1,help='診断用の往復誤差閾値、画素単位。精度保証ではない')
    p.add_argument('--iterations',type=int,default=12)
    p.add_argument('--checkpoint',default='weights/raft/raft-chairs.pth')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())


if __name__=='__main__':main()
