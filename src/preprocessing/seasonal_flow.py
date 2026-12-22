"""2025年のJCOPE表層水温から、6時間の見かけの移動を季節別に集計する。"""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from src.models.flow_features import DifferentiableFrozenRAFT
from src.models.raft_features import CHAIRS_SHA256
from src.preprocessing.common import write_json
from src.preprocessing.interpolation import bilinear

SEASONS = {'DJF': (1, 2, 12), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}
FIELDS = ('u', 'v', 'speed', 'curl', 'abs_curl', 'divergence')
STEP = timedelta(hours=6)


def schedule(limit=None):
    # 年内の隣接ペアを開始時刻で分類する。2月末と12月初めは接続しない。
    start = datetime(2025, 1, 1)
    times = [start + i * STEP for i in range(365 * 4 - 1)]
    return {s: [t for t in times if t.month in months][:limit] for s, months in SEASONS.items()}


def read_raw(path, time, lat, lon):
    from netCDF4 import Dataset, num2date
    with Dataset(path) as ds:
        tt, clock = ds['TT'], ds['time']
        if tt.dimensions != ('time','depth','lat','lon') or tt.units != 'degC':
            raise ValueError(f'TTの次元または単位が不正: {path}')
        dates = num2date(clock[:], clock.units, calendar=getattr(clock,'calendar','standard'))
        i, = [i for i, d in enumerate(dates) if d.isoformat() == time.isoformat()]
        z, = np.flatnonzero(np.isclose(ds['depth'][:], 0))
        return bilinear(tt[i,z].filled(np.nan), ds['lat'][:].data, ds['lon'][:].data, lat, lon)


def estimate(raft, a, b, device):
    # 256角の中央192画素を採用し、タイル境界の影響を抑える。
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        raise ValueError('両時刻で有効な海域がありません')
    pair = np.stack([a,b]).astype('float32')
    if not valid.all():
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        pair[:,~valid] = pair[:,idx[0][~valid],idx[1][~valid]]
    # 外縁では切り出し位置を格子内へ戻し、重複域を距離に応じて合成する。
    flow = np.zeros((2,*a.shape), np.float32)
    total = np.zeros(a.shape, np.float32)
    def windows(length):
        width = min(length,256)
        # 最後の窓だけ重複幅が過大にならないよう、開始位置を等間隔に配分する。
        starts = np.linspace(0,length-width,1+(length-width+191)//192,dtype=int)
        i = np.arange(width)
        weight = np.minimum(np.minimum(i+1,width-i)/32,1).astype('f')
        return [(slice(start,start+width),weight) for start in starts]
    for ys,wy in windows(a.shape[0]):
        for xs,wx in windows(a.shape[1]):
            if not valid[ys,xs].any():
                continue
            tile = torch.from_numpy(pair[:,ys,xs]).to(device)
            f = raft(tile[None,:1],tile[None,1:])[0].cpu().numpy()
            weight = wy[:,None]*wx[None,:]
            flow[:,ys,xs] += f*weight
            total[ys,xs] += weight
    if (total[valid]<=0).any():
        raise ValueError('未処理の海域があります')
    flow[:,valid] /= total[valid]
    if not np.isfinite(flow[:,valid]).all():
        raise ValueError('RAFTの出力が非有限です')
    # 移動先が陸地・領域外のベクトルも集計から除く。
    y,x = np.indices(a.shape, dtype=np.float32)
    xx, yy = x + flow[0], y + flow[1]
    ok = valid & (xx>=0) & (yy>=0) & (xx<=a.shape[1]-1) & (yy<=a.shape[0]-1)
    ok[ok] &= np.isfinite(b[np.rint(yy[ok]).astype(int),np.rint(xx[ok]).astype(int)])
    flow[:,~ok] = np.nan
    return flow


def fields(flow, lat, lon):
    # 格子の向きにかかわらず東・北を正とする。物理的な海流速度ではない。
    sx, sy = np.sign(lon[-1]-lon[0]), np.sign(lat[-1]-lat[0])
    u,v = flow[0]*sx, flow[1]*sy
    uy,ux = np.gradient(u,sy,sx)
    vy,vx = np.gradient(v,sy,sx)
    curl,div = vx-uy, ux+vy
    ok = np.isfinite(u+v+curl+div)
    ok[[0,-1],:] = False
    ok[:,[0,-1]] = False
    curl[~ok] = div[~ok] = np.nan
    return u,v,np.hypot(u,v),curl,np.abs(curl),div


def update(state, values):
    # Welford法で画素別の平均・分散を更新する。欠測はゼロとして数えない。
    for (count,mean,m2), value in zip(state,values):
        ok = np.isfinite(value)
        count += ok
        diff = np.where(ok,value-mean,0.)
        mean += diff / np.maximum(count,1)
        m2 += diff * np.where(ok,value-mean,0.)


def summarize(state):
    result = {}
    for name,(n,mean,m2) in zip(FIELDS,state):
        result[name+'_count'] = n.astype('uint16')
        result[name+'_mean'] = np.where(n,mean,np.nan).astype('float32')
        result[name+'_std'] = np.where(n,np.sqrt(np.maximum(m2,0)/np.maximum(n,1)),np.nan).astype('float32')
    return result


def save(path, **data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **data)
    tmp.replace(path)


def resolve_sources(a, plan=None):
    if plan is None:
        plan = schedule(1 if a.smoke else None)
    lat,lon = [np.load(a.input/(key+'.npy')) for key in ('lat','lon')]
    for axis in (lat,lon):
        if axis.ndim!=1 or not (np.all(np.diff(axis)>0) or np.all(np.diff(axis)<0)):
            raise ValueError('緯度・経度の順序が不正です')
    manifest = json.loads((a.input/'simulation.json').read_text())
    if manifest['units']!='degC' or manifest.get('time_basis','UTC')!='UTC':
        raise ValueError('UTC・℃の補間済みデータが必要です')
    paths = {}
    for row in manifest['frames']:
        t = datetime.fromisoformat(row['time'].rstrip('Z'))
        if t in paths:
            raise ValueError(f'時刻が重複: {t}')
        paths[t] = a.input/row['path']/'sst.npy'
    sources = {}
    for t in sorted({s for times in plan.values() for t in times for s in (t,t+STEP)}):
        p = paths.get(t)
        if p is None or not p.is_file():
            p = a.raw/f'TT_{t:%Y%m%d}.nc'
        if not p.is_file():
            raise FileNotFoundError(f'{t} の補間済みデータも原本もありません: {p}')
        sources[t] = p
    raw_count = sum(p.suffix=='.nc' for p in sources.values())
    print(f'入力 {len(sources)}時刻、うち原本から補間 {raw_count}時刻',flush=True)
    out = a.output
    info = dict(tiling="inside256_blend32_v1",year=2025, smoke=a.smoke, weights=CHAIRS_SHA256, iterations=4,
                seasons={k:list(v) for k,v in SEASONS.items()}, pairs={k:len(v) for k,v in plan.items()},
                units='east/north pixels per 6h; derivatives per grid pixel',
                sources={t.isoformat():[str(p.resolve()),p.stat().st_mtime_ns] for t,p in sources.items()},
                lat=lat.tolist(),lon=lon.tolist())
    return plan, lat, lon, sources, info


@torch.inference_mode()
def run(a):
    plan, lat, lon, sources, info = resolve_sources(a)
    out = a.output
    meta = out/'settings.json'
    if out.exists() and any(out.iterdir()):
        if not a.resume or not meta.exists() or json.loads(meta.read_text()) != info:
            raise ValueError('保存先が使用中です。同じ条件での再開は --resume を指定してください')
    write_json(meta,info)
    raft = DifferentiableFrozenRAFT(str(a.weights),4).to(a.device).eval()
    def read(t):
        p = sources[t]
        value = read_raw(p,t,lat,lon) if p.suffix=='.nc' else np.load(p)
        if value.shape != (len(lat),len(lon)):
            raise ValueError(f'格子が一致しません: {p}')
        return value
    for season,times in plan.items():
        dest = out/(season+'.npz')
        if dest.exists():
            continue
        checkpoint = out/(season+'_partial.npz')
        if checkpoint.exists():
            with np.load(checkpoint) as z:
                state,start = z['state'],int(z['done'])
        else:
            state,start = np.zeros((len(FIELDS),3,len(lat),len(lon)),np.float64),0
        previous = None
        for i,t in enumerate(times[start:],start+1):
            first = second if previous == t else read(t)
            previous = t+STEP
            second = read(previous)
            update(state,fields(estimate(raft,first,second,a.device),lat,lon))
            if i==1 or i%4==0 or i==len(times):
                print(f'{season} {i}/{len(times)} {t} UTC',flush=True)
            if i%24==0:
                save(checkpoint,state=state,done=i)
        save(dest,lat=lat,lon=lon,pairs=len(times),**summarize(state))
        checkpoint.unlink(missing_ok=True)
        del state
    from visualize.plot_seasonal_flow import plot
    plot(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('/data2/itoh/datas/JCOPE-T_aligned'))
    p.add_argument('--raw',type=Path,default=Path('/data2/itoh/JCOPE-T'))
    p.add_argument('--weights',type=Path,default=Path('weights/raft/raft-chairs.pth'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.output is None:
        args.output=Path('outputs/jcope_seasonal_flow_2025'+('_smoke' if args.smoke else ''))
    run(args)
