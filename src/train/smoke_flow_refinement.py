# 役割: JCOPEを使う後段補正の準備・1更新・推論・可視化を1コマンドで確認する。
import argparse
import json
import subprocess
import sys
from datetime import datetime,timedelta
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from src.preprocessing.common import read_array,window_sum
from src.train.flow_refinement import prepare,simulate,cache,train,infer,save_npz,FIELDS
from src.utils.config import load_config


def run(a):
    root=Path(a.data_root);simulation=Path(a.simulation_root);out=Path(a.run_dir).resolve()
    if out.exists():raise FileExistsError(f'新しい出力先を指定してください: {out}')
    if not Path(a.base_checkpoint).is_file():raise FileNotFoundError(a.base_checkpoint)
    manifest=json.loads((root/'dataset.json').read_text())
    target=datetime.fromisoformat(a.target_time.removesuffix('Z'))
    interval=float(manifest['settings']['time_interval_hours'])
    rows=[r for r in manifest['samples'] if datetime.fromisoformat(r['time'].removesuffix('Z'))==target]
    if not rows:raise ValueError('指定時刻の衛星サンプルがありません。--target-timeを変更してください')
    # 最終時刻に欠損があり、時刻ごとに観測範囲が変わる既存パッチを選ぶ。
    chosen=None
    for row in rows:
        y,x=row['origin']
        masks=np.stack([np.isfinite(read_array(root,p)[y:y+256,x:x+256]) for p in row['frames']])
        if masks.shape==(9,256,256) and masks[-1].any() and (~masks[-1]).any() and masks.reshape(9,-1).any(1).all():
            chosen=row;break
    if chosen is None:raise ValueError('smokeに適した観測・欠損のあるパッチがありません')
    sim=json.loads((simulation/'simulation.json').read_text())
    mapping={datetime.fromisoformat(r['time'].removesuffix('Z')):r['path'] for r in sim['frames']}
    times=[target+timedelta(hours=interval*(i-9)) for i in range(11)]
    if any(t not in mapping for t in times):raise ValueError('JCOPEの11時刻分がありません')
    common=None
    for t in times:
        valid=np.isfinite(read_array(simulation,mapping[t]))
        common=valid.copy() if common is None else common&valid
    locations=np.argwhere(window_sum(common,256)==256*256)
    if not len(locations):raise ValueError('全11時刻で観測可能なJCOPE海上パッチがありません')
    sy,sx=map(int,locations[0]);y,x=chosen['origin']
    out.mkdir(parents=True)
    print(f'衛星マスク位置={[y,x]}, JCOPE位置={[sy,sx]}, 対象={a.target_time}',flush=True)
    prepare(SimpleNamespace(data_root=str(root),target_time=a.target_time,row=y,col=x,output=out/'masks.npz'))
    simulate(SimpleNamespace(simulation_root=str(simulation),masks=out/'masks.npz',target_time=a.target_time,
                             row=sy,col=sx,output=out/'simulation.npz'))
    config=load_config(a.config);config['training']['epochs']=1;config['training']['batch_size']=1
    config_path=out/'config.yaml';config_path.write_text(yaml.safe_dump(config,allow_unicode=True),encoding='utf-8')
    cache(SimpleNamespace(config=config_path,base_checkpoint=a.base_checkpoint,input=out/'simulation.npz',
                          output=out/'cache.npz',device=a.device))
    with np.load(out/'cache.npz',allow_pickle=False) as z:arrays={k:np.array(z[k]) for k in z.files}
    eligible=(arrays['gate']>0)&(arrays['truth_mask']>0)&(arrays['observed_mask']==0)&(arrays['ocean']>0)
    if not eligible.any():
        # 学習は捏造せず、無補正の診断画像を出す。
        arrays['refined']=np.where(arrays['observed_mask']>0,arrays['observed'],arrays['base'])
        arrays['correction']=np.zeros_like(arrays['base'])
        save_npz(out/'result.npz',**arrays)
        status='no_eligible_correction_pixels'
    else:
        listing=dict(split='train',start=times[0].date().isoformat(),end=times[-1].date().isoformat(),files=['cache.npz'])
        (out/'train.json').write_text(json.dumps(listing),encoding='utf-8')
        train(SimpleNamespace(config=config_path,manifest=out/'train.json',output=out/'training',device=a.device))
        infer(SimpleNamespace(checkpoint=out/'training/latest.pth',input=out/'cache.npz',output=out/'result.npz',device=a.device))
        status='one_update_complete'
    subprocess.run([sys.executable,'-m','visualize.visualize_flow_refinement','--input',str(out/'result.npz'),
                    '--output',str(out/'figures')],check=True)
    summary=dict(status=status,scope='one_sample_training_diagnostic_not_held_out_evaluation',
                 target_time=a.target_time,satellite_origin=[y,x],simulation_origin=[sy,sx],eligible_pixels=int(eligible.sum()))
    (out/'smoke.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    if status!='one_update_complete':raise SystemExit('補正対象がないため学習は未実施です。診断画像を確認し、別の日時を指定してください。')


def main():
    p=argparse.ArgumentParser(description='後段局所補正の1サンプル・1更新smoke')
    p.add_argument('--data-root',required=True);p.add_argument('--simulation-root',required=True)
    p.add_argument('--base-checkpoint',required=True);p.add_argument('--run-dir',required=True)
    p.add_argument('--config',default='config_flow_refinement.yaml');p.add_argument('--target-time',default='2025-05-10T00:00:00')
    p.add_argument('--device',default='cuda');run(p.parse_args())


if __name__=='__main__':main()
