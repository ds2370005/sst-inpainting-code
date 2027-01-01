"""同一評価点でNN単独、既存重み流用、NN直結再学習を比較する。"""
import csv
import json
import math
from itertools import zip_longest
from pathlib import Path


def read(root,name):
    with (root/name).open() as f:
        yield from csv.DictReader(f)


def compare(old,new):
    for root,mode in [(old,'nn_direct_existing_refiner'),(new,'nn_direct_retrained')]:
        if json.loads((root/'inputs.json').read_text())['mode']!=mode:
            raise ValueError(f'評価方法が異なります {root}')
        if json.loads((root/'summary.json').read_text())['status']!='complete':
            raise ValueError(f'評価未完了 {root}')
    n=0
    for a,b in zip_longest(read(old,'points.csv'),read(new,'points.csv')):
        if not a or not b or any(a[k]!=b[k] for k in a if k!='proposed_C'):
            raise ValueError(f'評価地点またはNN基準値が異なります {n+1}件目')
        n+=1
    for root in (old,new):
        if n!=json.loads((root/'summary.json').read_text())['points']:
            raise ValueError('ブイ件数不一致')
    for name,keys,unit in [('rmse',['month','subset','n'],'C'),('psd',['month','frames','cycles_per_km','wavelength_km'],'C2_km')]:
        rows=[]
        for a,b in zip_longest(read(old,name+'.csv'),read(new,name+'.csv')):
            if not a or not b or any(a[k]!=b[k] for k in keys):
                raise ValueError('評価区分不一致')
            base=float(a['baseline_'+unit])
            if not math.isclose(base,float(b['baseline_'+unit]),abs_tol=1e-9):
                raise ValueError('NN基準値不一致')
            prev,now=[float(t['proposed_'+unit]) for t in (a,b)]
            rows.append([a[k] for k in keys]+[base,prev,now,now-prev,now-base])
            if name=='rmse' and a['month']=='all':
                print(f"{a['subset']} RMSE NN={base:.6f} 流用={prev:.6f} 再学習={now:.6f} 流用との差={now-prev:+.6f}℃")
        with (new/f'compare_{name}.csv').open('w',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            w.writerow(keys+['NN','流用','再学習','再学習−流用','再学習−NN'])
            w.writerows(rows)


if __name__=='__main__':
    compare(Path('outputs/eval_nn_direct_2026'),Path('outputs/eval_nn_retrained_2026'))
