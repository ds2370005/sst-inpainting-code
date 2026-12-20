# 役割: 海上パッチ選択から特徴量事前計算・第2段階smokeまでを1コマンドで実行する。
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from src.preprocessing.common import read_array, window_sum
from src.models.raft_features import PROJECT_ROOT, validate_chairs_file
from src.train.train_stage2 import digest


def stamp(value):
    """UTC表記とタイムゾーンなしの既存UTC表記を同じ日時にそろえる。"""
    date = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if date.tzinfo is not None:
        date = date.astimezone(timezone.utc).replace(tzinfo=None)
    return date


def select_patch(data_root, simulation_root, start, end, target_time=None, row=None, col=None):
    """11枚の海陸マスクと3つの9枚窓を調べ、推論可能な位置を決定する。"""
    root, sim_root = Path(data_root), Path(simulation_root)
    satellite = json.loads((root/'dataset.json').read_text())
    simulation = json.loads((sim_root/'simulation.json').read_text())
    if float(satellite['settings']['time_interval_hours']) != 6 or simulation.get('units') != 'degC':
        raise ValueError('6時間間隔の衛星設定と℃のJCOPEが必要です')
    for key in ('lat', 'lon'):
        if digest(root/f'{key}.npy') != digest(sim_root/f'{key}.npy'):
            raise ValueError(f'衛星とJCOPEの格子が不一致です: {key}')
    mapping = {}
    targets = set()
    for sample in satellite['samples']:
        end_time = stamp(sample['time'])
        targets.add(end_time)
        for i, path in enumerate(sample['frames']):
            t = end_time-timedelta(hours=6*(len(sample['frames'])-1-i))
            if t in mapping and mapping[t] != path:
                raise ValueError(f'同じ時刻に異なる衛星パスがあります: {t}')
            mapping[t] = path
    sim_map = {stamp(r['time']): r['path'] for r in simulation['frames']}
    lower = datetime.fromisoformat(start)
    upper = datetime.fromisoformat(end)+timedelta(days=1)
    candidates = [stamp(target_time)] if target_time else sorted(targets)
    examined = 0
    for target in candidates:
        times = [target+timedelta(hours=6*(i-9)) for i in range(11)]
        if times[0] < lower or times[-1] >= upper:
            continue
        if any(t not in mapping for t in times) or any(t not in sim_map for t in (target,times[-1])):
            continue
        examined += 1
        print(f'[選択 {examined}] 対象={target.isoformat()} の海上パッチを確認', flush=True)
        land = None
        valid = []
        for t in times:
            frame = read_array(root,mapping[t])
            sea = ~np.asarray(read_array(root,mapping[t],'land_mask'),dtype=bool)
            land = ~sea if land is None else land | ~sea
            valid.append(np.isfinite(frame) & sea)
        if min(land.shape) < 256:
            continue
        target_count = window_sum(valid[9],256)
        eligible = (window_sum(~land,256)==256*256)&(target_count>0)&(target_count<256*256)
        # 3枚の復元それぞれで、NN補間の元となる観測が最低1画素必要。
        for i in range(3):
            support = np.logical_or.reduce(valid[i:i+9])
            eligible &= window_sum(support,256)>0
        if row is not None:
            if row>=eligible.shape[0] or col>=eligible.shape[1] or not eligible[row,col]:
                continue
            y,x = row,col
        else:
            locations = np.argwhere(eligible)
            if not len(locations):
                continue
            # smoke向けに、観測率が50%に近い場所を決定論的に選択する。
            counts = target_count[locations[:,0],locations[:,1]]
            y,x = map(int,locations[np.argmin(np.abs(counts-256*256/2))])
        first = read_array(sim_root,sim_map[target])
        second = read_array(sim_root,sim_map[times[-1]])
        if first.shape != land.shape or second.shape != land.shape:
            raise ValueError('JCOPEと衛星の画像形状が不一致です')
        sim_locations = np.argwhere(window_sum(np.isfinite(first)&np.isfinite(second),256)==256*256)
        if not len(sim_locations):
            continue
        sy,sx = map(int,sim_locations[0])
        return dict(target_time=target.isoformat(),satellite_origin=[y,x],simulation_origin=[sy,sx],
                    observed_pixels=int(target_count[y,x]),examined_times=examined,
                    selection='first_eligible_time_then_nearest_50_percent_observed_patch',
                    scope='smoke_selection_not_representative_accuracy_evaluation')
    raise ValueError('期間内に11時刻の履歴・陸なし衛星パッチ・JCOPEペアがそろいません。指定日時や位置を確認してください')


def run_step(name, argv, out, summary):
    """子プロセスを逐次実行し、GPUメモリを段階ごとに解放する。"""
    print(f'=== {name} ===',flush=True)
    began = time.perf_counter()
    summary['current_stage'] = name
    (out/'pipeline.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    command = [sys.executable,'-u','-m',*map(str,argv)]
    with (out/'logs'/f'{name}.log').open('w',encoding='utf-8') as log:
        with subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding='utf-8',errors='replace') as process:
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code = process.wait()
    summary['stages'][name] = dict(seconds=time.perf_counter()-began,returncode=code,command=command)
    if code:
        raise RuntimeError(f'{name}が終了コード{code}で失敗しました。{out}/logs/{name}.log を確認してください')


def run(a):
    # カレントディレクトリが異なっても、相対パスを子プロセスで取り違えない。
    for key in ('data_root','simulation_root','base_checkpoint','raft_checkpoint','run_dir','cache_dir'):
        setattr(a,key,str(Path(getattr(a,key)).expanduser().resolve()))
    out,cache = Path(a.run_dir),Path(a.cache_dir)
    if out==cache or out in cache.parents or cache in out.parents:
        raise ValueError('run-dirとcache-dirは別の、互いに包含しないフォルダを指定してください')
    for path in (out,cache):
        if path.exists():
            raise FileExistsError(f'上書きしません。新しい保存先を指定してください: {path}')
    if not Path(a.base_checkpoint).is_file():
        raise FileNotFoundError(f'第1段階の学習済み重みがありません: {a.base_checkpoint}')
    validate_chairs_file(a.raft_checkpoint)
    for root,name in ((a.data_root,'dataset.json'),(a.simulation_root,'simulation.json')):
        if not (Path(root)/name).is_file():raise FileNotFoundError(str(Path(root)/name))
    out.mkdir(parents=True);(out/'logs').mkdir()
    cache.mkdir(parents=True)
    summary = dict(status='running',settings=vars(a).copy(),stages={})
    began = time.perf_counter()
    try:
        summary['current_stage']='selection'
        (out/'pipeline.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        selected = select_patch(a.data_root,a.simulation_root,a.start,a.end,a.target_time,a.row,a.col)
        summary['selection'] = selected
        summary['stages']['selection'] = dict(seconds=time.perf_counter()-began)
        print(json.dumps(selected,ensure_ascii=False,indent=2),flush=True)
        y,x=selected['satellite_origin'];sy,sx=selected['simulation_origin'];target=selected['target_time']
        common=['--raft-checkpoint',a.raft_checkpoint,'--iterations',a.iterations,'--device',a.device]
        run_step('01_real',['src.train.train_stage2','real','--simulation-root',a.simulation_root,
                  '--time',target,'--row',sy,'--col',sx,'--output',cache/'real/sample001.npz',*common],out,summary)
        run_step('02_prepare',['src.train.flow_refinement','prepare','--data-root',a.data_root,
                  '--target-time',target,'--row',y,'--col',x,'--output',cache/'input/satellite.npz'],out,summary)
        run_step('03_stage1',['src.train.train_stage2','stage1','--input',cache/'input/satellite.npz',
                  '--base-checkpoint',a.base_checkpoint,'--output',cache/'stage1/sample001.npz',*common],out,summary)
        run_step('04_smoke',['src.train.train_stage2','train','--stage1-cache',cache/'stage1',
                  '--real-cache',cache/'real','--output',out/'smoke','--start',a.start,'--end',a.end,
                  '--seed',a.seed,'--smoke',*common],out,summary)
        result=json.loads((out/'smoke/report.json').read_text())
        if result.get('status')!='smoke_passed':raise RuntimeError('smokeの合格レポートがありません')
        summary['status']='smoke_passed'
        summary['report']=str(out/'smoke/report.json')
        summary['figure']=str(out/'smoke/epoch_001.png')
    except BaseException as exc:
        summary['status']='failed';summary['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        summary['elapsed_seconds']=time.perf_counter()-began
        (out/'pipeline.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'全段階が完了しました: {out}/pipeline.json',flush=True)


def main():
    p=argparse.ArgumentParser(description='特徴量事前計算からフローGAN smokeまで一括実行')
    p.add_argument('--data-root',default='/data2/itoh/datas/unified_sst')
    p.add_argument('--simulation-root',default='/data2/itoh/datas/JCOPE-T_aligned')
    p.add_argument('--base-checkpoint',default=str(PROJECT_ROOT/'outputs/main_training_baseline_epoch20_001/checkpoints/anomaly/latest.pth'))
    p.add_argument('--raft-checkpoint',default=str(PROJECT_ROOT/'weights/raft/raft-chairs.pth'))
    p.add_argument('--run-dir',default=str(PROJECT_ROOT/'outputs/flow_gan_pipeline_smoke_001'))
    p.add_argument('--cache-dir',default='/data2/itoh/datas/flow_gan_pipeline_smoke_001')
    p.add_argument('--start',default='2025-01-01');p.add_argument('--end',default='2025-12-31')
    p.add_argument('--target-time',help='未指定なら期間内で条件を満たす最初の日時を自動選択')
    p.add_argument('--row',type=int);p.add_argument('--col',type=int)
    p.add_argument('--iterations',type=int,default=4);p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.iterations<1 or ((a.row is None)!=(a.col is None)) or (a.row is not None and min(a.row,a.col)<0):
        p.error('iterationsは正数、row・colは両方とも非負で指定してください')
    if datetime.fromisoformat(a.start)>datetime.fromisoformat(a.end):p.error('開始日が終了日を越えています')
    run(a)


if __name__=='__main__':main()
