# 役割: 実装確認用の衛星6か月とJCOPEのフローを、固定モデルで一度だけ事前計算する。
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from src.preprocessing.common import read_array, window_sum, write_json
from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.flow_refinement import FrozenReconstruction
from src.models.temporal_baseline import temporal_mean_nearest
from src.train.train_stage2 import digest, load, spec, tensor, timed
from src.train.smoke_flow_gan import stamp

FORMAT = 'flow_gan_check_v1'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def atomic_npz(path, meta, arrays):
    """完成前のnpzを正式キャッシュとして扱わない。"""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f,metadata=np.array(json.dumps(meta)),**arrays)
    temporary.replace(path)


@torch.no_grad()
def nn_images(sst_c, mask, ocean):
    """偏差生成器を使わず、本評価と同じ9時刻窓から6時間間隔の3枚を作る。"""
    if sst_c.ndim != 4 or sst_c.shape[1] != 11 or mask.shape != sst_c.shape:
        raise ValueError('同形の[B,11,H,W]が必要です')
    x = torch.where(mask.bool(), sst_c/17.5-1, 0.)
    images = []
    for j in range(3):
        base = temporal_mean_nearest(x[:,None,j:j+9], mask[:,None,j:j+9], ocean)['baseline']
        images.append((base+1)*17.5)
    return torch.cat(images, dim=1)


def signature(config):
    paths=config['paths']
    common=spec(SimpleNamespace(raft_checkpoint=paths['raft_checkpoint'],iterations=config['flow']['iterations']))
    roots=[Path(paths[k]) for k in ('data_root','simulation_root')]
    grids=[[digest(root/f'{axis}.npy') for axis in ('lat','lon')] for root in roots]
    if grids[0]!=grids[1]:raise ValueError('JCOPEと衛星の格子が一致しません')
    return dict(format=FORMAT,flow=common,grid_sha256=grids[0],
                base_sha256=None if config.get('nn_direct') else digest(paths['base_checkpoint']),sampling=config['sampling'],
                satellite_manifest_sha256=digest(roots[0]/'dataset.json'),
                simulation_manifest_sha256=digest(roots[1]/'simulation.json'),
                sources=[str(r.resolve()) for r in roots])


def history_mapping(manifest):
    """元の第1段階と同じ、対象時刻までの履歴マッピングを組み立てる。"""
    if float(manifest['settings']['time_interval_hours'])!=6:
        raise ValueError('6時間間隔の衛星設定が必要です')
    mapping={}
    for sample in manifest['samples']:
        target=stamp(sample['time'])
        for i,path in enumerate(sample['frames']):
            t=target-timedelta(hours=6*(len(sample['frames'])-1-i))
            if t in mapping and mapping[t]!=path:raise ValueError(f'衛星時刻が重複しています: {t}')
            mapping[t]=path
    return mapping


def inside_months(times, months):
    return all(t.strftime('%Y-%m') in months for t in times)


def satellite_input(root, mapping, target, origin, months):
    """自然雲だけを使用。人工マスクや正解画像を第1段階へ追加しない。"""
    times=[target+timedelta(hours=6*(i-9)) for i in range(11)]
    if not inside_months(times,months):return None,'history_outside_months'
    if any(t not in mapping for t in times):return None,'missing_history'
    y,x=map(int,origin)
    if min(y,x)<0:return None,'outside_grid'
    frames=[];land=None
    for t in times:
        value=np.array(read_array(root,mapping[t])[y:y+256,x:x+256],dtype=np.float32)
        mask=np.array(read_array(root,mapping[t],'land_mask')[y:y+256,x:x+256],dtype=bool)
        if value.shape!=(256,256) or mask.shape!=value.shape:return None,'outside_grid'
        frames.append(value);land=mask if land is None else land|mask
    if land.any():return None,'land'
    frames=np.stack(frames);valid=np.isfinite(frames)
    if not valid[9].any() or valid[9].all():return None,'target_not_partial_missing'
    if any(not valid[i:i+9].any() for i in range(3)):return None,'no_baseline_support'
    arrays=dict(sst_c=np.where(valid,frames,0).astype('float32'),mask=valid.astype('float32'),
                ocean=np.ones((1,256,256),dtype='float32'))
    meta=dict(target_time=target.isoformat(),times=[t.isoformat() for t in times],origin=[y,x],
              frame_paths=[mapping[t] for t in times])
    return (arrays,meta),None


def sample_candidates(manifest,month,seed):
    """既存のパッチ候補を日時・原点で重複排除し、固定乱数で並べる。"""
    unique={(stamp(r['time']),tuple(map(int,r['origin']))) for r in manifest['samples']
            if stamp(r['time']).strftime('%Y-%m')==month}
    rows=sorted(unique)
    np.random.default_rng(seed).shuffle(rows)
    return rows


def verify_arrays(kind,arrays):
    shapes={'features':(3,256,256)} if kind=='real' else {
        'restored':(3,256,256),'features':(6,256,256),'observed':(1,256,256),'mask':(1,256,256)}
    if any(k not in arrays or arrays[k].shape!=shape or not np.isfinite(arrays[k]).all() for k,shape in shapes.items()):
        raise ValueError(f'不正な{kind}キャッシュです')
    if kind=='stage1':
        m=arrays['mask']
        if not np.isin(m,[0,1]).all() or not m.any() or m.all():raise ValueError('対象観測マスクが不正です')


def prepare_cache(config,device,resume=False):
    paths=config['paths'];sampling=config['sampling'];root=Path(paths['data_root'])
    sim_root=Path(paths['simulation_root']);out=Path(paths['cache_dir'])
    main = sampling.get('scope')=='main_2025'
    sig=signature(config);sid=fingerprint(sig)
    if out.exists():
        if not resume:raise FileExistsError(f'キャッシュは存在します。続行には--resume: {out}')
        prior=json.loads((out/'manifest.json').read_text())
        if prior['signature']!=sig:raise ValueError('再開元とデータ・重み・抽出条件が異なります')
        if prior['status']=='complete':
            validate_cache(config)
            print('完成済みキャッシュを検査して再利用します',flush=True);return prior
    else:out.mkdir(parents=True)
    manifest=dict(format=FORMAT,status='running',signature=sig,signature_id=sid,
                  stage1=[],real=[],monthly={},scope='main_2025' if main else 'implementation_training_not_held_out_evaluation')
    write_json(out/'manifest.json',manifest)
    began=time.perf_counter();timings={}
    def store_record(kind,path,meta,arrays=None):
        if arrays is not None:
            verify_arrays(kind,arrays);atomic_npz(out/path,meta,arrays)
        manifest[kind].append(dict(path=str(path),sha256=digest(out/path),target_time=meta['target_time'],
                                   times=meta['times'],origin=meta['origin']))
    def existing(path,kind,identity):
        if not (out/path).exists():return None
        meta,arrays=load(out/path)
        if meta.get('signature_id')!=sid or meta.get('kind')!=kind or meta.get('identity')!=identity:
            raise ValueError(f'再開キャッシュの条件が違います: {path}')
        verify_arrays(kind,arrays)
        return meta
    try:
        satellite=json.loads((root/'dataset.json').read_text());mapping=history_mapping(satellite)
        simulation=json.loads((sim_root/'simulation.json').read_text())
        if simulation.get('units')!='degC':raise ValueError('JCOPEは℃単位が必要です')
        with timed(timings,'load_models',device):
            raft=DifferentiableFrozenRAFT(paths['raft_checkpoint'],config['flow']['iterations']).to(device)
            stage1=nn_images if config.get('nn_direct') else FrozenReconstruction(paths['base_checkpoint']).to(device)
        if not config.get("nn_direct") and float(stage1.config['data']['time_interval_hours'])!=6:raise ValueError('第1段階の間隔が6時間ではありません')
        months=sampling['satellite_months']
        for month in months:
            seed=sampling['seed']+int(month.replace('-',''))
            candidates=sample_candidates(satellite,month,seed);accepted=0;skips=Counter()
            for checked,(target,origin) in enumerate(candidates,1):
                if sampling['satellite_per_month'] and accepted>=sampling['satellite_per_month']:break
                name=f'{target:%Y%m%dT%H%M%S}_{origin[0]}_{origin[1]}'
                path=Path('stage1')/f'{name}.npz'
                identity=dict(target_time=target.isoformat(),origin=list(origin))
                meta=existing(path,'stage1',identity)
                if meta is None:
                    with timed(timings,'read_satellite',device):
                        result,reason=satellite_input(root,mapping,target,origin,months)
                    if reason:
                        skips[reason]+=1
                        if checked%100==0:print(f'[衛星 {month}] 検査={checked} 採用={accepted} 除外={dict(skips)}',flush=True)
                        continue
                    inputs,source=result
                    with torch.no_grad(),timed(timings,'stage1_three_images',device):
                        restored=stage1(*(tensor(inputs[k],device) for k in ('sst_c','mask','ocean')))
                    with torch.no_grad(),timed(timings,'stage1_two_flows',device):
                        features=torch.cat([flow_features(raft(restored[:,i:i+1],restored[:,i+1:i+2])) for i in (0,1)],1)
                    arrays=dict(restored=restored[0].cpu().numpy(),features=features[0].cpu().numpy(),
                                observed=inputs['sst_c'][9:10],mask=inputs['mask'][9:10])
                    meta=dict(signature_id=sid,kind='stage1',identity=identity,**source)
                    store_record('stage1',path,meta,arrays)
                else:store_record('stage1',path,meta)
                accepted+=1
                if accepted==1 or accepted%(500 if main else 16)==0:
                    print(f'[衛星 {month}] 採用={accepted} 検査={checked}/{len(candidates)}',flush=True)
                    write_json(out/'manifest.json',manifest)
            manifest['monthly'][month]=dict(kind='stage1',accepted=accepted,candidates=len(candidates),excluded=dict(skips))
            write_json(out/'manifest.json',manifest)
            if main:
                print(f'[衛星 {month}] 候補={len(candidates)} 採用={accepted} 除外={dict(skips)}',flush=True)
                continue
            if not accepted:raise ValueError(f'{month}の衛星サンプルが0件です。期間を黙って省略せず停止します')
        if main and not manifest['stage1']:
            raise ValueError('2025年の学習対象がありません')
        # 第1段階のGPUメモリを解放してからRealを作る。
        del stage1
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
        sim_map={stamp(r['time']):r['path'] for r in simulation['frames']}
        for month in sampling['real_months']:
            rng=np.random.default_rng(sampling['seed']+int(month.replace('-','')))
            candidates=sorted(t for t in sim_map if t.strftime('%Y-%m')==month and t.hour%6==0 and t.minute==0 and t.second==0)
            rng.shuffle(candidates);accepted=0;skips=Counter()
            for target in candidates:
                if sampling['real_per_month'] and accepted>=sampling['real_per_month']:break
                times=[target,target+timedelta(hours=6)]
                if not inside_months(times,sampling['real_months']) or times[1] not in sim_map:
                    skips['missing_or_outside_history']+=1;continue
                # 位置抽出は日時ごとの乱数に固定し、中断・再開でも同じ位置になる。
                position_rng=np.random.default_rng(sampling['seed']+int(target.strftime('%Y%m%d%H')))
                path=Path('real')/f'{target:%Y%m%dT%H%M%S}.npz'
                identity=dict(target_time=target.isoformat())
                meta=existing(path,'real',identity)
                if meta is None:
                    with timed(timings,'read_real_and_select_patch',device):
                        images=[read_array(sim_root,sim_map[t]) for t in times]
                        indices=np.argwhere(window_sum(np.isfinite(images[0])&np.isfinite(images[1]),256)==256*256)
                        if not len(indices):skips['no_clear_patch']+=1;continue
                        y,x=map(int,indices[int(position_rng.integers(len(indices)))])
                        pair=np.stack([im[y:y+256,x:x+256] for im in images]).astype('float32')
                    with torch.no_grad(),timed(timings,'real_raft',device):
                        p=tensor(pair,device);features=flow_features(raft(p[:,:1],p[:,1:]))[0].cpu().numpy()
                    meta=dict(signature_id=sid,kind='real',identity=identity,target_time=target.isoformat(),
                              times=[t.isoformat() for t in times],origin=[y,x])
                    store_record('real',path,meta,dict(features=features))
                else:store_record('real',path,meta)
                accepted+=1
                if accepted==1 or accepted%16==0:
                    print(f'[JCOPE {month}] 採用={accepted}',flush=True);write_json(out/'manifest.json',manifest)
            manifest['monthly']['real_'+month]=dict(kind='real',accepted=accepted,excluded=dict(skips))
            if not accepted:raise ValueError(f'{month}のJCOPEサンプルが0件です')
        manifest['status']='complete'
    except BaseException as exc:
        manifest['status']='failed';manifest['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['timings_seconds']=timings;manifest['elapsed_seconds']=time.perf_counter()-began
        write_json(out/'manifest.json',manifest)
    print(f'事前計算完了: 衛星={len(manifest["stage1"])} Real={len(manifest["real"])}',flush=True)
    return manifest


def validate_cache(config):
    """使用する全ファイルの条件・期間・ハッシュを学習前に確認する。"""
    root=Path(config['paths']['cache_dir']);manifest=json.loads((root/'manifest.json').read_text())
    sig=signature(config)
    if manifest.get('status')!='complete' or manifest.get('signature')!=sig or manifest.get('signature_id')!=fingerprint(sig):
        raise ValueError('未完成、または構成の異なるキャッシュです')
    for kind,month_key in (('stage1','satellite_months'),('real','real_months')):
        rows=manifest[kind]
        if kind=='real' and not config['sampling'][month_key] and config['sampling'].get('scope')=='main_2025':
            continue
        if not rows:raise ValueError(f'{kind}が空です')
        if len({r['path'] for r in rows})!=len(rows):raise ValueError('重複したキャッシュがあります')
        for index,row in enumerate(rows,1):
            if index==1 or index%1000==0 or index==len(rows):
                print(f'保存済みデータ検査 {kind} {index}/{len(rows)}',flush=True)
            path=root/row['path']
            if root.resolve() not in path.resolve().parents:raise ValueError('キャッシュ外の参照は使用しません')
            if digest(path)!=row['sha256']:raise ValueError(f'キャッシュの内容が変化しています: {path}')
            meta,arrays=load(path);verify_arrays(kind,arrays)
            if meta.get('signature_id')!=manifest['signature_id'] or meta.get('kind')!=kind:
                raise ValueError('キャッシュ識別情報が不一致です')
            if any(meta[k]!=row[k] for k in ('times','target_time','origin')):raise ValueError('キャッシュの日時・位置が不一致です')
            if not inside_months([stamp(t) for t in meta['times']],config['sampling'][month_key]):
                raise ValueError('履歴が指定学習月を越えています')
    return manifest
