"""2026年1〜9月の共通ブイ地点で第1段階と月別B案のRMSE・空間PSDを比較する。"""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.flow_refinement import FrozenReconstruction
from src.models.local_refiner import FlowGANRefiner
from src.preprocessing.common import write_json
from src.train.train_stage2 import digest

START, END = datetime(2026,1,1), datetime(2026,10,1)
MONTHS = [f'2026-{m:02}' for m in range(1,10)]
EDGES = np.arange(46)*.005
from scipy import fft
from scipy.ndimage import distance_transform_edt
from src.infer.full_domain import predict_full
from src.models.temporal_baseline import temporal_mean_nearest


def sea_mask(land, valid, cloud):
    # 陸地と判定不能な画素を除き、雲で欠損した海上画素は残す。
    return ~land.astype(bool) & (valid.astype(bool) | cloud.astype(bool))


def covariance(data, mask, lag):
    # FFTによる線形相関。ゼロは総和の対象外を示し、水温の観測値には数えない。
    shape=tuple(fft.next_fast_len(n+lag) for n in mask.shape)
    idx=np.arange(-lag,lag+1)
    def corr(x):
        f=fft.rfft2(x,s=shape)
        return fft.irfft2(abs(f)**2,s=shape)[np.ix_(idx,idx)]
    count=np.rint(corr(mask.astype(float)))
    result=[]
    for image in data:
        values=image[mask].astype(float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('海上の推定値が不正です')
        x=np.zeros(mask.shape)
        x[mask]=values-values.mean()
        result.append(np.divide(corr(x),count,out=np.zeros_like(count),where=count>0))
    return np.stack(result),count


def frequency_edges(dy,dx):
    """両軸のナイキスト周波数以下に収まる完全な帯域だけを使う。"""
    if not np.isfinite([dy,dx]).all() or min(dy,dx)<=0:
        raise ValueError('緯度・経度の格子間隔が不正です')
    edges=EDGES[EDGES<=.5/max(dy,dx)]
    if len(edges)<2:
        raise ValueError('格子間隔に対してPSDの周波数幅が大きすぎます')
    return edges


def spectrum(images,mask,dy,dx,lag=256):
    edges=frequency_edges(dy,dx)
    cov,count=covariance(images,mask,lag)
    # 遠いラグの打ち切りによる振動を軽減する。負の推定値はそのまま記録する。
    offsets=np.arange(-lag,lag+1)
    radius=np.hypot(offsets[:,None]*dy,offsets*dx)/(lag*min(dx,dy))
    window=np.where(radius<1,.5+.5*np.cos(np.pi*radius),0.)
    if np.any((window>0)&(count<.05*mask.sum())):
        raise ValueError('自己共分散に必要な海洋画素対が不足しています')
    ps=fft.fft2(fft.ifftshift(cov*window,axes=(-2,-1))).real/(2*lag+1)**2
    freq=np.hypot(fft.fftfreq(2*lag+1,dy)[:,None],fft.fftfreq(2*lag+1,dx))
    # 平均除去後の窓による直流への漏れも最初の帯域に集計する。
    return np.stack([np.histogram(freq,bins=edges,weights=p)[0] for p in ps])/np.diff(edges)


def save_stages(out,t,volume,pair,features,ocean):
    """同じ時刻の全域SSTと、前後2組のRAFT特徴を比較する。"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    # Refinerへ渡す6成分のうち、移動量を画素単位に戻して表示する。
    flow = features[[2,5]]*32
    vmax = max(float(np.nanpercentile(flow,99)),0.01)
    fig,axes=plt.subplots(2,3,figsize=(17,11),layout='constrained')
    fig.suptitle(f'SST reconstruction   |   {t:%Y-%m-%d %H:%M} UTC',fontsize=19)
    for ax,title,data in zip(axes[0],['1   Satellite input','2   Nine-frame mean + nearest fill','4   Refined SST'],
                             [volume[9],pair[0],pair[1]]):
        im=ax.imshow(np.where(ocean,data,np.nan),cmap='turbo',vmin=0,vmax=35,interpolation='nearest')
        ax.set_title(title)
    fig.colorbar(im,ax=axes[0].tolist(),label='SST (°C)',shrink=.8)
    for ax,title,data in zip(axes[1,:2],['3a   RAFT   −6 h → target','3b   RAFT   target → +6 h'],flow):
        im=ax.imshow(data,cmap='viridis',vmin=0,vmax=vmax,interpolation='nearest')
        ax.set_title(title)
    fig.colorbar(im,ax=axes[1,:2].tolist(),label='Pixels / 6 h (99th percentile limit)',extend='max',shrink=.8)
    diff=pair[1]-pair[0]
    lim=max(float(np.nanpercentile(abs(diff),99)),.01)
    im=axes[1,2].imshow(diff,cmap='RdBu_r',vmin=-lim,vmax=lim,interpolation='nearest')
    axes[1,2].set_title('Correction   |   refined − NN')
    fig.colorbar(im,ax=axes[1,2],label='ΔSST (°C)',extend='both',shrink=.8)
    for ax in axes.flat:
        ax.set_facecolor('#dadde0')
        ax.imshow(np.ma.masked_where(ocean,np.ones_like(ocean)),cmap=ListedColormap(['#343e49']),interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
    fig.supxlabel('Dark gray: land / excluded    •    Light gray: missing / unsupported')
    fig.savefig(out/'stages.png',dpi=200)
    plt.close(fig)
    print('処理段階の比較画像を保存',t,out/'stages.png',flush=True)


def reconstruct(stage,raft,ref,volume,ocean,device,batch_size,preview=None):
    # 平原改良版の既存の全域推論を3つの9時刻窓に適用する。
    images=[]
    for j in range(3):
        v=volume[j:j+9]
        valid=np.isfinite(v)&ocean
        if not valid.any():
            return None
        x=torch.from_numpy(np.where(valid,v/17.5-1,0).astype('f'))[None,None]
        m=torch.from_numpy(valid.astype('f'))[None,None]
        base=temporal_mean_nearest(x,m,torch.from_numpy(ocean)[None,None])['baseline']
        # NN直結では前・中央・後の全窓で偏差推定を省く。
        if stage is None:
            images.append(((base+1)*17.5)[0,0].numpy())
            continue
        pred=predict_full(stage.model,x.to(device),m.to(device),base.to(device)).cpu()
        images.append(((base+pred*float(stage.model.anomaly_scale)+1)*17.5)[0,0].numpy())
    arr=np.stack(images)
    # RAFTの入力に限り陸側を最寄りの海上値で延長する。評価には使わない。
    idx=distance_transform_edt(~ocean,return_indices=True,return_distances=False)
    arr[:,~ocean]=arr[:,idx[0][~ocean],idx[1][~ocean]]
    def starts(n):
        return np.linspace(0,n-256,1+(n-256+191)//192,dtype=int)
    tiles=[np.s_[y:y+256,x:x+256] for y in starts(ocean.shape[0])
           for x in starts(ocean.shape[1]) if ocean[y:y+256,x:x+256].any()]
    edge=np.clip((np.minimum(np.arange(256),np.arange(255,-1,-1))-6)/25,0,1)
    w=np.outer(edge,edge)
    delta=np.zeros(ocean.shape)
    denom=np.zeros_like(delta)
    if preview is not None:
        features=np.zeros((6,*ocean.shape),dtype=np.float32)
    for begin in range(0,len(tiles),batch_size):
        slices=tiles[begin:begin+batch_size]
        a=torch.from_numpy(np.stack([arr[:,ys,xs] for ys,xs in slices])).to(device)
        feat=torch.cat([flow_features(raft(a[:,i:i+1],a[:,i+1:i+2])) for i in (0,1)],1)
        changes=ref(a,feat,None)[1][:,0].cpu().numpy()
        if preview is not None:
            # 実際のRefiner入力を補正量と同じ重みで全域に合成する。
            for key,part in zip(slices,feat.cpu().numpy()):
                features[(slice(None),*key)]+=part*w
        for key,change in zip(slices,changes):
            delta[key]+=change*w
            denom[key]+=w
    result=np.stack([arr[1],arr[1]+np.divide(delta,denom,out=np.zeros_like(delta),where=denom>0)])
    result[:,~ocean]=np.nan
    if preview is not None:
        np.divide(features,denom,out=features,where=denom>0)
        features[:,~ocean | (denom==0)]=np.nan
        save_stages(*preview,volume,result,features,ocean)
    return result


class Results:
    def __init__(self,edges=EDGES):
        self.edges=edges
        self.sse=defaultdict(lambda:np.zeros(2))
        self.count=Counter()
        self.psd=defaultdict(lambda:np.zeros((2,len(self.edges)-1)))
        self.frames=Counter()

    def point(self,month,subset,errors):
        for m in (month,'all'):
            for s in (subset,'all'):
                self.count[m,s]+=1
                self.sse[m,s]+=np.square(errors)

    def frame(self,month,power):
        for m in (month,'all'):
            self.psd[m]+=power
            self.frames[m]+=1

    def save(self,out,nn_direct=False):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,5,figsize=(18,7),layout='constrained',sharex=True,sharey=True)
        freq=(self.edges[1:]+self.edges[:-1])/2
        with (out/'rmse.csv').open('w') as f,(out/'psd.csv').open('w') as g:
            a,b=csv.writer(f),csv.writer(g)
            a.writerow(['month','subset','n','baseline_C','proposed_C','proposed_minus_baseline_C'])
            b.writerow(['month','frames','cycles_per_km','wavelength_km','baseline_C2_km','proposed_C2_km'])
            for m,ax in zip(MONTHS+['all'],axes.flat):
                for s in ('cloud','observed','all'):
                    n=self.count[m,s]
                    x,y=np.sqrt(self.sse[m,s]/n) if n else (None,None)
                    a.writerow([m,s,n,x,y,y-x if n else None])
                n=self.frames[m]
                ax.set_title(f'{m} (n={n})')
                if n:
                    x,y=self.psd[m]/n
                    b.writerows((m,n,*v) for v in zip(freq,1/freq,x,y))
                    ax.plot(1/freq,x,label='Mean + NN' if nn_direct else 'Stage 1')
                    ax.plot(1/freq,y,'--',label='NN + RAFT + Refiner' if nn_direct else 'Proposed')
                    ax.set_xscale("log"); ax.set_yscale("symlog",linthresh=.001)
                    ax.grid(alpha=.3)
        axes.flat[-1].legend()
        fig.supxlabel('Wavelength (km)')
        fig.supylabel('Radial SST PSD (°C² km)')
        fig.savefig(out/'psd.png',dpi=160)
        plt.close(fig)


def collect(matches,lookup,excluded):
    groups=defaultdict(list)
    for row in matches:
        t=datetime.fromisoformat(row['satellite_time'])
        bt=datetime.fromisoformat(row['buoy_time'])
        if not (START<=bt<END and START<=t-timedelta(hours=54) and t+timedelta(hours=6)<END):
            excluded['period']+=1
            continue
        if (abs((t-bt).total_seconds())>1800 or not 0<=float(row['distance_km'])<=3
                or int(row['quality_level'])!=5 or int(row['platform_type']) not in (2,4)
                or not np.isfinite(float(row['sst_celsius']))):
            excluded['quality_or_match']+=1
            continue
        if row['frame_path']!=lookup[t]:
            raise ValueError('衛星対応表が一致しません')
        groups[t].append((bt,row['platform_id'],int(row['row']),int(row['column']),float(row['sst_celsius'])))
    return groups


@torch.no_grad()
def run(a):
    root,out=a.data_root,a.output
    direct=getattr(a,"nn_direct",False)
    if out.exists() and any(out.iterdir()) and not a.resume:
        raise ValueError('既存結果を保護するため別の --output を指定してください')
    report=json.loads((a.matchups/'summary.json').read_text())
    sig=json.loads((a.run/'main_inputs.json').read_text())['signature']
    retrained = sig['base_sha256'] is None
    if retrained and not direct:
        raise ValueError('NN直結で学習した重みには --nn-direct が必要です')
    if report['status']!='complete' or Path(report['satellite_root']).resolve()!=root.resolve():
        raise ValueError('ブイ対応付けが未完了、または参照先が異なります')
    if ((not direct and digest(a.baseline)!=sig['base_sha256']) or digest(a.weights)!=sig['flow']['raft_sha256']
            or digest(root/'dataset.json')!=sig['satellite_manifest_sha256']
            or [digest(root/f'{k}.npy') for k in ('lat','lon')]!=sig['grid_sha256']):
        raise ValueError('本学習の第1段階・RAFT・衛星データとの不一致')
    state=torch.load(a.run/'gan.pth',map_location='cpu',weights_only=True)
    if len(state['history'])!=20:
        raise ValueError('20エポックの本学習結果が必要です')
    if direct:
        print("NN直結評価：偏差生成器なし、", "NN直結で再学習" if retrained else "既存重みを流用",flush=True)
    stage=None if direct else FrozenReconstruction(a.baseline).to(a.device)
    raft=DifferentiableFrozenRAFT(a.weights,sig['flow']['iterations']).to(a.device)
    ref=FlowGANRefiner(valid_only=True).to(a.device).eval()
    ref.load_state_dict(state['refiner'])
    lat,lon=[np.load(root/f'{k}.npy').astype(float) for k in ('lat','lon')]
    dy,dlon=[111.195*abs(v[-1]-v[0])/(len(v)-1) for v in (lat,lon)]
    lookup={datetime.fromisoformat(r['time'].rstrip('Z')):r['path']
            for r in json.loads((root/'dataset.json').read_text())['himawari_frames']}
    excluded=Counter()
    with (a.matchups/'matches.csv').open() as f:
        groups=collect(csv.DictReader(f),lookup,excluded)
    print(f'候補 {len(groups)} ブイ対応時刻',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    @lru_cache(maxsize=48)
    def field(t,k):
        return np.load(root/lookup[t]/(k+'.npy'),mmap_mode='r')
    if (len(lat),len(lon))!=(1650,1650):
        raise ValueError('1650×1650の格子が必要です')
    dx=dlon*np.cos(np.deg2rad(lat.mean()))
    edges=frequency_edges(dy,dx)
    result=Results(edges)
    print(f'PSD 格子間隔 東西={dx:.5f} km 南北={dy:.5f} km '
          f'上限={edges[-1]:.3f} cycles/km 帯域数={len(edges)-1}',flush=True)
    identity=dict(gan=digest(a.run/'gan.pth'),matches=digest(a.matchups/'matches.csv'),
                  signature=sig,smoke=a.smoke,dx_km=dx,dy_km=dy)
    if direct:
        identity['mode']='nn_direct_retrained' if retrained else 'nn_direct_existing_refiner'
    marker=out/'inputs.json'
    if any(out.iterdir()) and (not marker.exists() or json.loads(marker.read_text())!=identity):
        raise ValueError('再開条件が一致しません')
    write_json(marker,identity)
    targets=sorted(t for t in lookup if START<=t-timedelta(hours=54) and t+timedelta(hours=6)<END)
    if a.smoke:
        targets=[t for t in targets if t in groups]
    # 乱数を固定し、再開時も同じ1時刻を選ぶ。通常評価の時刻順は変えない。
    sample=None
    if direct and getattr(a,'stage_preview',False):
        available=[t for t in targets if all(t+timedelta(hours=6*j) in lookup for j in range(-9,2))]
        if not available:
            raise ValueError('可視化可能な時刻がありません')
        sample=available[0] if a.smoke else np.random.default_rng(42).choice(available)
        print('可視化対象',sample,flush=True)
    with (out/'points.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['buoy_time','satellite_time','platform','row','column','subset','buoy_C','baseline_C','proposed_C'])
        for i,t in enumerate(targets,1):
            times=[t+timedelta(hours=6*j) for j in range(-9,2)]
            rows=groups.get(t,[])
            if any(v not in lookup for v in times):
                excluded['missing_frames']+=len(rows)
                continue
            dest=out/'frames'/f'{t:%Y%m%dT%H%M%S}.json'
            preview=(out,t) if t==sample and not (out/'stages.png').exists() else None
            if dest.exists() and preview is None:
                record=json.loads(dest.read_text())
            else:
                cloud=field(t,'cloud_mask').astype(bool)
                ocean=sea_mask(field(t,'land_mask'),field(t,'valid_mask'),cloud)
                volume=np.stack([field(v,'sst') for v in times])
                for j,v in enumerate(times):
                    land=field(v,'land_mask').astype(bool)
                    ocean &= ~land
                    volume[j,land | ~field(v,'valid_mask').astype(bool)]=np.nan
                pair=reconstruct(stage,raft,ref,volume,ocean,a.device,a.batch_size,preview)
                if pair is None:
                    excluded['empty_window']+=len(rows)
                    continue
                power=spectrum(pair,ocean,dy,dx)
                points=[]
                for bt,pid,r,c,temp in rows:
                    if ocean[r,c]:
                        points.append([bt.isoformat(),t.isoformat(),pid,r,c,'cloud' if cloud[r,c] else 'observed',
                                       temp,*pair[:,r,c].tolist()])
                record=dict(power=power.tolist(),points=points,ocean_pixels=int(ocean.sum()))
                if not result.frames['all']:
                    np.savez_compressed(out/'first_frame.npz',ocean=ocean,cloud=cloud&ocean,lat=lat,lon=lon,
                                        time=t.isoformat(),baseline=pair[0],proposed=pair[1])
                write_json(dest,record)
            excluded['land_or_unknown']+=len(rows)-len(record['points'])
            result.frame(t.strftime('%Y-%m'),np.asarray(record['power']))
            for point in record['points']:
                writer.writerow(point)
                result.point(point[0][:7],point[5],np.array(point[-2:])-point[6])
            if result.frames['all']==1 or i%25==0:
                print(f'{i}/{len(targets)} {t} 全域={result.frames["all"]} ブイ={result.count["all","all"]}',flush=True)
            if a.smoke and result.count['all','all']:
                break
    if not result.frames['all'] or not result.count['all','all']:
        raise ValueError(f'評価対象不足 {excluded}')
    result.save(out,nn_direct=direct)
    write_json(out/'summary.json',dict(status='smoke' if a.smoke else 'complete',excluded=excluded,
               mode=identity.get('mode','anomaly'),psd_edges_per_km=edges.tolist(),points=result.count['all','all'],frames=result.frames))
    print('完了',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key,path in [('run','outputs/main_monthly_gan_epoch20_001'),
                     ('baseline','outputs/main_training_baseline_epoch20_001/checkpoints/anomaly/latest.pth'),
                     ('weights','weights/raft/raft-chairs.pth'),('data-root','/data2/itoh/datas/unified_sst'),
                     ('matchups','/data2/itoh/datas/iquam/matchups_202601_202609_001')]:
        p.add_argument('--'+key,type=Path,default=Path(path))
    p.add_argument('--output',type=Path)
    p.add_argument('--nn-direct',action='store_true',
                   help='アノマリー生成器を省き、9時刻平均＋最近傍補間を直接RAFTとRefinerに渡す')
    p.add_argument('--stage-preview',action='store_true',help='NN直結の評価中に1時刻の処理段階を可視化')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--resume',action='store_true'); args=p.parse_args()
    if args.stage_preview and not args.nn_direct:
        p.error('--stage-preview には --nn-direct が必要です')
    if args.batch_size<1:
        p.error('バッチサイズは1以上です')
    prefix='outputs/eval_nn_direct_2026' if args.nn_direct else 'outputs/eval_domain_land_2026'
    if args.nn_direct and args.run.name=='main_nn_direct_epoch20_001':
        prefix='outputs/eval_nn_retrained_2026'
    args.output=args.output or Path(prefix+('_smoke' if args.smoke else ''))
    run(args)
