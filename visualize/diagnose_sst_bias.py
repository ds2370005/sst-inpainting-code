"""本評価と同じブイ地点で低温バイアスを基準SST・偏差・後段補正に分解する。"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from src.models.temporal_baseline import temporal_mean_nearest


def extract(t, rows, field):
    # 本評価と同じ11時刻の海域と、中央出力用の過去48時間を使う。
    times = [t + timedelta(hours=6*i) for i in range(-9, 2)]
    cloud = field(t, 'cloud_mask').astype(bool)
    ocean = cloud | field(t, 'valid_mask').astype(bool)
    for v in times:
        ocean &= ~field(v, 'land_mask').astype(bool)
    r, c = np.array([(int(p['row']), int(p['column'])) for p in rows]).T
    if not ocean[r,c].all() or not np.array_equal(cloud[r,c], [p['subset']=='cloud' for p in rows]):
        raise ValueError(f'海域・雲マスク不一致 {t}')
    data = np.stack([np.where(field(v,'valid_mask').astype(bool), field(v,'sst'), np.nan)
                     for v in times[1:10]])
    valid = np.isfinite(data) & ocean
    x = np.where(valid, data/17.5-1, 0).astype('f')
    result = temporal_mean_nearest(torch.from_numpy(x)[None,None],
                                   torch.from_numpy(valid)[None,None],
                                   torch.from_numpy(ocean)[None,None])
    def sample(key):
        return result[key][0,0].numpy()[r,c]
    base = (sample('baseline')+1)*17.5
    count = sample('observation_count')
    raw = data[-1,r,c]
    for i,p in enumerate(rows):
        a = float(p['baseline_C'])
        yield [*p.values(), raw[i], count[i], sample('distance_pixels')[i],
               base[i] if count[i] else '', float(base[i]), a-float(base[i]),
               float(p['proposed_C'])-a]


def summarize(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with path.open() as f:
        rows = list(csv.reader(f))[1:]
    months = np.array([p[0][:7] for p in rows])
    cloud = np.array([p[5]=='cloud' for p in rows])
    buoy, first, second, raw, count, _, mean, base, anomaly, correction = np.array(
        [[float(x or 'nan') for x in p[6:]] for p in rows]).T
    if not np.isfinite([buoy,first,second,base]).all():
        raise ValueError('比較対象に非有限値があります')
    groups = dict(cloud=cloud, observed=~cloud, cloud_nn=cloud & (count==0),
                  cloud_mean=cloud & (count>0), all=np.ones_like(cloud))
    series = dict(satellite_error=raw-buoy, mean_error=mean-buoy, base_error=base-buoy,
                  stage1_error=first-buoy, stage2_error=second-buoy,
                  anomaly_delta=anomaly, refiner_delta=correction)
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    with path.with_name('metrics.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['month','subset','quantity','n','mean_C','std_C','rmse_C','mae_C','negative_pct'])
        for month in ['all', *np.unique(months)]:
            for group, region in groups.items():
                mask = region if month=='all' else region & (months==month)
                for name, values in series.items():
                    v = values[mask & np.isfinite(values)]
                    if not len(v):
                        continue
                    # 偏差・補正量は誤差ではないためRMSEとMAEは空欄にする。
                    errors = name.endswith('_error')
                    writer.writerow([month,group,name,len(v),v.mean(),v.std(),
                                     np.sqrt(np.mean(v*v)) if errors else '',
                                     abs(v).mean() if errors else '',100*(v<0).mean()])
                    if month=='all' and group!='all':
                        print(f'{group:12} {name:18} n={len(v)} 平均={v.mean():+.4f}℃ 標準偏差={v.std():.4f}℃')
                        ax = axes.flat[list(groups).index(group)]
                        ax.hist(v,bins=np.linspace(-8,8,161),weights=np.ones(len(v))*100/len(v),
                                histtype='step',label=name)
                        ax.set(title=group,xlabel='deg C',ylabel='% per bin')
    for ax in axes.flat:
        if ax.has_data():
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path.with_name('histograms.png'))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--eval-dir',type=Path,default=Path('outputs/eval_domain_land_2026'))
    p.add_argument('--data-root',type=Path,default=Path('/data2/itoh/datas/unified_sst'))
    p.add_argument('--output',type=Path)
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2)
    out = a.output or Path('outputs/sst_bias'+('_smoke' if a.smoke else ''))
    meta = json.loads((a.eval_dir/'summary.json').read_text())
    sig = json.loads((a.eval_dir/'inputs.json').read_text())['signature']
    manifest = (a.data_root/'dataset.json').read_bytes()
    if meta['status']!='complete' or hashlib.sha256(manifest).hexdigest()!=sig['satellite_manifest_sha256']:
        raise ValueError('本評価の完了状態・衛星データを確認してください')
    lookup = {datetime.fromisoformat(r['time'].rstrip('Z')):r['path']
              for r in json.loads(manifest)['himawari_frames']}
    @lru_cache(maxsize=64)
    def field(t,key):
        return np.load(a.data_root/lookup[t]/(key+'.npy'),mmap_mode='r')
    out.mkdir(exist_ok=False,parents=True)
    dest = out/'decomposition.csv'
    n = 0
    with (a.eval_dir/'points.csv').open() as f, dest.open('w') as g:
        reader = csv.DictReader(f)
        writer = csv.writer(g)
        writer.writerow(reader.fieldnames+['satellite_C','count','distance_px','mean_C','nn_base_C','anomaly_C','refiner_C'])
        for i,(stamp,group) in enumerate(groupby(reader,lambda x:x['satellite_time']),1):
            rows = list(group)
            writer.writerows(extract(datetime.fromisoformat(stamp),rows,field))
            n += len(rows)
            if i==1 or i%50==0:
                print(f'{i}時刻 {stamp} 累計{n}件',flush=True)
            if a.smoke:
                break
    if not a.smoke and n!=meta['points']:
        raise ValueError('本評価の件数と一致しません')
    summarize(dest)
    print('完了',out)


if __name__=='__main__':
    main()
