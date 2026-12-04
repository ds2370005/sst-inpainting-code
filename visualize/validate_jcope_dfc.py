# 役割: JCOPEの隣接フローにXuのDFC-Netを適用し、フロー補完と雲内の水温復元を検証する。
"""RAFT＋公式DFC重みの診断。欠損なしRAFTは評価専用の疑似参照であり、真の海流ではない。"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
import torch
import matplotlib.pyplot as plt

from src.models.raft_features import create_raft, flow_settings, CHAIRS_SHA256
from src.models.xu_flow_completion import XuFlowCompletion, initialize_flow
from visualize.visualize_raft_jcope_check import sample_at
from visualize.validate_jcope_transport import load_sequence, load_masks, baseline_and_inputs, metrics, plot


def flow_holes(flow, source_valid, dest_valid, dilation=2):
    """雲の移動ベクトルを既知と扱わない。観測元・推定先の欠損と境界を欠損フローにする。"""
    holes=~source_valid | ~(sample_at(dest_valid.astype(float),flow)>=1-1e-6)
    return binary_dilation(holes,iterations=dilation) if dilation else holes


def propagate_observations(sst, observed, forward, backward, threshold):
    """最後の格子から隣接後向きフローを辿り、各過去時刻の実観測だけを運ぶ。"""
    h,w=sst.shape[-2:];yy,xx=np.indices((h,w))
    displacement=np.zeros((2,h,w),np.float32)
    path_valid=np.ones((h,w),bool)
    candidates=[];supports=[]
    for i in range(len(forward)-1,-1,-1):
        # 現在の対応位置で、さらに1時刻前への移動を取得する。
        step=np.stack([sample_at(c,displacement) for c in backward[i]])
        next_displacement=displacement+step
        reverse=np.stack([sample_at(c,next_displacement) for c in forward[i]])
        fb=np.linalg.norm(step+reverse,axis=0)
        path_valid &= np.isfinite(next_displacement).all(axis=0) & np.isfinite(fb) & (fb<=threshold)
        displacement=next_displacement
        support=sample_at(observed[i].astype(float),displacement)>=1-1e-6
        # 隠した正解が補間に混入しないよう観測以外をゼロにし、全補間元の観測を要求する。
        values=sample_at(np.where(observed[i],sst[i],0),displacement)
        valid=path_valid & support & np.isfinite(values)
        candidates.append(np.where(valid,values,np.nan));supports.append(valid)
    candidates=np.stack(candidates[::-1]);supports=np.stack(supports[::-1])
    count=supports.sum(axis=0);mean=np.full((h,w),np.nan)
    np.divide(np.nansum(candidates,axis=0),count,out=mean,where=count>0)
    return mean,count,candidates


def flow_metrics(pred,reference,holes):
    """欠損フロー領域の疑似参照差。欠損なしRAFTとの差であり真のEPEではない。"""
    e=np.linalg.norm(pred-reference,axis=1)
    values=e[holes]
    return dict(pixels=int(values.size),pseudo_epe_mean_px=float(values.mean()) if values.size else None,
                pseudo_epe_p95_px=float(np.percentile(values,95)) if values.size else None)


def plot_flow_completion(raw, completed, reference, holes, path):
    """隣接前向きフローの全域を描き、欠損範囲は輪郭だけ重ねる。"""
    fig,axes=plt.subplots(len(raw),4,figsize=(15,3.5*len(raw)),constrained_layout=True)
    yy,xx=np.indices(raw.shape[-2:]);pick=(xx%24==0)&(yy%24==0)
    for i in range(len(raw)):
        magnitudes=[np.linalg.norm(f,axis=0) for f in (raw[i],completed[i])]
        errors=[np.linalg.norm(f-reference[i],axis=0) for f in (raw[i],completed[i])]
        for j,field in enumerate(magnitudes+errors):
            ax=axes[i,j]
            limit=max(float(max(v.max() for v in (magnitudes if j<2 else errors))),1e-6)
            im=ax.imshow(field,cmap='viridis' if j<2 else 'magma',vmin=0,vmax=limit)
            fig.colorbar(im,ax=ax,label='pixels')
            if holes[i].any() and not holes[i].all(): ax.contour(holes[i],levels=[.5],colors='cyan',linewidths=.4)
            if j<2:
                f=(raw[i],completed[i])[j]
                ax.quiver(xx[pick],yy[pick],f[0,pick],f[1,pick],angles='xy',scale_units='xy',scale=1,color='red')
            ax.set_title(f'{i} -> {i+1}: '+['Raw RAFT','DFC completed','Raw pseudo-EPE','DFC pseudo-EPE'][j])
    fig.suptitle('Adjacent forward flows / cyan: completion holes / reference RAFT is not true ocean velocity')
    fig.savefig(path,dpi=120);plt.close(fig)


def run(a):
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('空の出力先を指定してください')
    if not np.isfinite([a.hours,a.fb_threshold]).all() or a.hours<=0 or a.fb_threshold<0 or a.mask_dilation<0:
        raise ValueError('時間間隔・閾値・マスク拡張幅を確認してください')
    # 不足する重みは処理開始前に検出し、ランダム重みで代用しない。
    completion=XuFlowCompletion(a.dfc_checkpoints,a.device)
    settings=flow_settings(dict(iterations=a.iterations,checkpoint=a.raft_checkpoint))
    raft=create_raft(settings).to(a.device).eval().requires_grad_(False)
    sst,rows,origin=load_sequence(a.input,a.start_index,a.hours,a.origin)
    masks,mask_index=load_masks(a.cloud_input,a.seed)
    hidden=~masks[-1]
    if not hidden.any():raise ValueError('対象時刻に人工雲がありません')
    baseline,_=baseline_and_inputs(sst,masks)
    def infer(first,second,m0,m1):
        def tensor(x,mask):
            rgb=np.where(mask,np.clip(x/35,0,1)*255,127.5).astype(np.float32)
            return torch.from_numpy(rgb)[None,None].repeat(1,3,1,1).to(a.device)
        with torch.no_grad():
            _,f=raft(tensor(first,m0),tensor(second,m1),iters=a.iterations,test_mode=True)
        out=f[0].cpu().numpy()
        if not np.isfinite(out).all():raise ValueError('RAFTに非有限出力があります')
        return out
    raw=[[],[]];reference=[[],[]];holes=[[],[]];full=np.ones(masks[0].shape,bool)
    for i in range(8):
        print(f'隣接フロー {i+1}/8（観測入力と評価専用の欠損なし入力）',flush=True)
        for d,(s,t) in enumerate(((i,i+1),(i+1,i))):
            f=infer(sst[s],sst[t],masks[s],masks[t])
            raw[d].append(f);holes[d].append(flow_holes(f,masks[s],masks[t],a.mask_dilation))
            # このフローは補完・輸送に使わず、後段の数値評価だけに使用する。
            reference[d].append(infer(sst[s],sst[t],full,full))
    raw=[np.stack(v) for v in raw];holes=[np.stack(v) for v in holes];reference=[np.stack(v) for v in reference]
    laplace=[np.stack([initialize_flow(f,m) for f,m in zip(fs,ms)]) for fs,ms in zip(raw,holes)]
    df,db,sizes=completion.complete(raw[0],raw[1],holes[0],holes[1])
    variants=dict(raw=raw,laplace=laplace,dfc=[df,db],zero=[np.zeros_like(raw[0]),np.zeros_like(raw[1])])
    a.output.mkdir(parents=True,exist_ok=True)
    arrays=dict(truth_sequence=sst,observation_masks=masks,baseline=baseline,
                reference_forward=reference[0],reference_backward=reference[1],
                holes_forward=holes[0],holes_backward=holes[1])
    reports={};available={};hybrids={};means={}
    for name,(forward,backward) in variants.items():
        candidate,count,individual=propagate_observations(sst,masks,forward,backward,a.fb_threshold)
        hybrid=np.where(count>0,candidate,baseline);valid=hidden & (count>0)
        available[name]=valid;hybrids[name]=hybrid;means[name]=candidate
        reports[name]=dict(coverage=float(valid.sum()/hidden.sum()),
                           all_hidden=metrics(hybrid,sst[-1],hidden),
                           candidate_region=metrics(candidate,sst[-1],valid),
                           baseline_same_region=metrics(baseline,sst[-1],valid),
                           flow_forward=flow_metrics(forward,reference[0],holes[0]),
                           flow_backward=flow_metrics(backward,reference[1],holes[1]))
        arrays.update({f'{name}_forward':forward,f'{name}_backward':backward,f'{name}_candidate':candidate,
                       f'{name}_count':count,f'{name}_hybrid':hybrid,f'{name}_individual_candidates':individual})
        plot(sst,masks,baseline,candidate,hybrid,count,a.output/f'{name}_transport.png')
    # 各方式のカバー率の差と、同一画素における候補精度を分けて報告する。
    common=np.logical_and.reduce(list(available.values()))
    report=dict(input_root=str(a.input.resolve()),frames=rows,origin=list(origin),target_index=8,
                cloud_input=str(a.cloud_input.resolve()),mask_index=mask_index,seed=a.seed,
                interval_hours=a.hours,mask_dilation=a.mask_dilation,fb_threshold_px=a.fb_threshold,
                raft_sha256=CHAIRS_SHA256,raft_iterations=a.iterations,
                dfc_checkpoints=completion.provenance,dfc_stage_sizes=sizes,
                dfc_stages=len(sizes),upstream_commit='9f14443b01504f36c72543497301a58251352350',
                baseline_all_hidden=metrics(baseline,sst[-1],hidden),variants=reports,
                common_candidate_region={name:metrics(c,sst[-1],common) for name,c in means.items()},
                baseline_common_region=metrics(baseline,sst[-1],common),
                modifications=['初期フローはFlowNet2ではなくRAFT', '256角用の段階サイズ',
                               '移動先の観測可否を含む欠損マスク', '候補は等重み平均、未充足は基準SST',
                               'DeepFill・GANは使用しない'],
                warning='欠損なしRAFTは疑似参照。DFCは自然動画の学習済み重みであり、SSTへの有効性は未保証。')
    plot_flow_completion(raw[0],df,reference[0],holes[0],a.output/'flow_completion.png')
    np.savez_compressed(a.output/'dfc_transport.npz',**arrays)
    (a.output/'statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(dict(baseline=report['baseline_all_hidden'],variants=reports),ensure_ascii=False,indent=2))
    print(f'保存完了: {a.output.resolve()}');return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--cloud-input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start-index',type=int,default=0)
    p.add_argument('--hours',type=float,default=6)
    p.add_argument('--origin',nargs=2,type=int)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--iterations',type=int,default=12)
    p.add_argument('--mask-dilation',type=int,default=2)
    p.add_argument('--fb-threshold',type=float,default=1)
    p.add_argument('--raft-checkpoint',default='weights/raft/raft-chairs.pth')
    p.add_argument('--dfc-checkpoints',nargs='+',default=['weights/dfc/resnet50_stage1.pth','weights/dfc/davis_stage2.pth'])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    run(p.parse_args())


if __name__=='__main__':main()
