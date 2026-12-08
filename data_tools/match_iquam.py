# 役割: 品質のよいブイ観測を、ひまわりの実在時刻・最近傍格子と対応付けてCSVへ保存する。
"""復元そのものや誤差評価は行わない。深度不明を0mへ置き換えない。"""
import argparse
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
import csv
import json
from pathlib import Path
import re

import numpy as np
from netCDF4 import Dataset
from data_tools.download_iquam import PATTERN


def choose_monthly_files(root, months):
    selected=[]
    for month in months:
        candidates=[]
        for path in root.glob('*.nc'):
            m=PATTERN.fullmatch(path.name)
            if m and m[1]==month:
                candidates.append((tuple(map(int,m[2].split('.'))),tuple(map(int,m[3].split('.'))),path))
            else:
                m=re.fullmatch(month+r'_iquam_fv([\d.]+)\.nc',path.name)
                if m: candidates.append(((1,0),tuple(map(int,m[1].split('.'))),path))
        if not candidates: raise ValueError('月別ファイルがありません: '+month)
        selected.append(max(candidates,key=lambda x:(x[0],x[1],x[2].name))[2])
    return selected


def nearest_axis(axis, value):
    """昇順・降順の1次元格子に対応する最近傍添字。"""
    asc=axis if axis[-1]>axis[0] else axis[::-1]
    pos=int(np.searchsorted(asc,value))
    ids=[max(0,min(len(asc)-1,k)) for k in (pos-1,pos)]
    i=min(ids,key=lambda k:abs(asc[k]-value))
    return i if axis[-1]>axis[0] else len(axis)-1-i


def distance_km(lat,lon,y,x):
    a,b=np.deg2rad([lat,y]);dl=np.deg2rad(x-lon)
    h=np.sin((b-a)/2)**2+np.cos(a)*np.cos(b)*np.sin(dl/2)**2
    return float(6371.0088*2*np.arcsin(np.sqrt(np.clip(h,0,1))))


def nearest_time(times, stamp):
    i=bisect_left(times,stamp)
    ids=[j for j in (i-1,i) if 0<=j<len(times)]
    return min(ids,key=lambda j:(abs((times[j]-stamp).total_seconds()),times[j]))


def read_numeric(ds,name,section):
    return np.asarray(np.ma.asarray(ds.variables[name][section]).astype(float).filled(np.nan))


def match(args):
    root=args.satellite_root
    manifest=json.loads((root/'dataset.json').read_text())
    if json.loads((root/'run.json').read_text()).get('status')!='complete': raise ValueError('衛星前処理が未完了')
    lat=np.load(root/'lat.npy',allow_pickle=False);lon=np.load(root/'lon.npy',allow_pickle=False)
    for axis in (lat,lon):
        if axis.ndim!=1 or len(axis)<2 or not np.isfinite(axis).all() or not (np.all(np.diff(axis)>0) or np.all(np.diff(axis)<0)):
            raise ValueError('座標は有限で単調な1次元配列が必要です')
    start=datetime.strptime(args.start,'%Y%m%d');end=datetime.strptime(args.end,'%Y%m%d')+timedelta(days=1)
    if start>=end or args.max_minutes<0 or args.max_km<=0: raise ValueError('期間・対応閾値が不正です')
    months=[];date=start.replace(day=1)
    while date<end:
        months.append(date.strftime('%Y%m'));date=(date.replace(day=28)+timedelta(days=4)).replace(day=1)
    paths=choose_monthly_files(args.input,months)
    rows=sorted(manifest['himawari_frames'],key=lambda r:r['time'])
    times=[datetime.fromisoformat(r['time'].replace('Z','')) for r in rows]
    if not times or len(set(times))!=len(times): raise ValueError('衛星時刻が空または重複しています')
    lookup=dict(zip(times,rows));settings=manifest['settings'];size=int(settings['patch_size'])
    if min(len(lat),len(lon))<size: raise ValueError('格子がパッチより小さいです')
    if args.output.exists() and any(args.output.iterdir()): raise ValueError('空の出力先を指定してください')
    args.output.mkdir(parents=True,exist_ok=True)
    stats=Counter();monthly=Counter();buoys=set();seen=set()
    @lru_cache(maxsize=4)
    def fields(path):
        base=root/path
        return tuple(np.load(base/(key+'.npy'),mmap_mode='r',allow_pickle=False) for key in ('sst','cloud_mask','valid_mask'))
    header=['buoy_time','platform_type','platform_id','sst_celsius','depth_m','depth_known','quality_level',
            'latitude','longitude','satellite_time','frame_path','row','column','grid_latitude','grid_longitude',
            'distance_km','time_difference_seconds','cloud_missing','satellite_valid','satellite_sst_celsius',
            'patch_row','patch_column','nine_frames_available','history_30days_available','same_evaluation_period',
            'source_file','source_obs_index']
    report=dict(status='running',scope='buoy_satellite_matchups_not_reconstruction',
                start=args.start,end=args.end,platform_types=args.platform_types,quality_level=5,
                max_minutes=args.max_minutes,max_km=args.max_km,
                time_basis='年月日時分秒をUTCとして解釈。配布仕様と照合すること',
                satellite_root=str(root.resolve()),files=[str(p.resolve()) for p in paths])
    (args.output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with (args.output/'matches.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(header)
        for path in paths:
            with Dataset(path) as ds:
                if str(ds['sst'].units).lower() not in ('kelvin','k'): raise ValueError('SSTの単位が想定と違います')
                for offset in range(0,len(ds.dimensions['obs']),100000):
                    section=slice(offset,offset+100000)
                    data={k:read_numeric(ds,k,section) for k in ('lat','lon','sst','quality_level','platform_type','depth','year','month','day','hour','minute','second')}
                    data['lon']=(data['lon']+180)%360-180
                    ok=(np.isin(data['platform_type'],args.platform_types)&(data['quality_level']==5)&np.isfinite(data['sst'])
                        &(data['lat']>=lat.min())&(data['lat']<=lat.max())&(data['lon']>=lon.min())&(data['lon']<=lon.max()))
                    indices=np.flatnonzero(ok);stats['regional_quality5_candidates']+=len(indices)
                    ids=ds['platform_id'][section] if len(indices) else []
                    for i in indices:
                        try: stamp=datetime(*(int(data[k][i]) for k in ('year','month','day','hour','minute','second')))
                        except (ValueError,OverflowError): stats['invalid_datetime']+=1;continue
                        if not start<=stamp<end: stats['outside_period']+=1;continue
                        y,x=float(data['lat'][i]),float(data['lon'][i]);kind=int(data['platform_type'][i]);pid=str(ids[i]).strip()
                        if not pid: stats['missing_platform_id']+=1;continue
                        key=(kind,pid,stamp,y,x,float(data['sst'][i]))
                        if key in seen: stats['exact_duplicates']+=1;continue
                        seen.add(key)
                        j=nearest_time(times,stamp);target=times[j];delta=(target-stamp).total_seconds()
                        if abs(delta)>args.max_minutes*60 or not start<=target<end: stats['no_time_match']+=1;continue
                        r=nearest_axis(lat,y);c=nearest_axis(lon,x)
                        distance=distance_km(y,x,float(lat[r]),float(lon[c]))
                        if distance>args.max_km: stats['no_space_match']+=1;continue
                        sst,cloud,valid=fields(rows[j]['path'])
                        cloudy=bool(cloud[r,c]);observed=bool(valid[r,c])
                        if not cloudy and not observed: stats['land_or_unknown']+=1;continue
                        depth=float(data['depth'][i]);known=bool(np.isfinite(depth) and depth>=0)
                        needed=[target-timedelta(hours=settings['time_interval_hours']*k) for k in range(settings['time_steps'])]
                        history=[target-timedelta(days=k) for k in range(30)]
                        sequence=all(t in lookup for t in needed);has_history=all(t in lookup for t in history)
                        same=all(start<=t<end for t in needed+history)
                        patch_y=min(max(r-size//2,0),len(lat)-size);patch_x=min(max(c-size//2,0),len(lon)-size)
                        sat_value=float(sst[r,c]) if observed and np.isfinite(sst[r,c]) else ''
                        writer.writerow([stamp.isoformat(),kind,pid,float(data['sst'][i]-273.15),depth if known else '',int(known),5,
                            y,x,target.isoformat(),rows[j]['path'],r,c,float(lat[r]),float(lon[c]),distance,delta,
                            int(cloudy),int(observed),sat_value,patch_y,patch_x,int(sequence),int(has_history),int(same),path.name,offset+int(i)])
                        stats['matched']+=1;stats['cloud_missing' if cloudy else 'observed']+=1
                        stats['depth_known' if known else 'depth_unknown']+=1
                        if sequence and has_history and same:stats['history_and_period_ready']+=1
                        monthly[stamp.strftime('%Y-%m')]+=1;buoys.add((kind,pid))
            print(f'対応付け完了: {path.name}; 累計={stats["matched"]:,}',flush=True)
    report.update(status='complete',counts=dict(stats),monthly_matches=dict(monthly),unique_platforms=len(buoys),
                  note='対応するブイ位置を保存。まだ推論・復元誤差は計算していません。深度不明は空欄。')
    (args.output/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('/data2/itoh/datas/iquam/raw'))
    p.add_argument('--satellite-root',type=Path,default=Path('/data2/itoh/datas/unified_sst'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--start',default='20260101');p.add_argument('--end',default='20260930')
    p.add_argument('--platform-types',nargs='+',type=int,default=[2,4])
    p.add_argument('--max-minutes',type=float,default=30);p.add_argument('--max-km',type=float,default=3)
    match(p.parse_args())


if __name__=='__main__':main()
