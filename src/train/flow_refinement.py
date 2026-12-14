# 役割: 既存GANの後段用データ作成・固定特徴の保存・局所補正学習・推論を一括管理する。
import argparse
import hashlib
import json
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from src.utils.config import load_config
from src.preprocessing.common import read_array
from src.models.flow_refinement import (FrozenReconstruction,FrozenFlowTransport,LocalFlowRefiner,
                                        supervised_refinement_loss)

FIELDS=('base','candidate','support','fb_error','gate','observed','observed_mask','ocean')
FORMAT='local_flow_refinement_v1'


def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # 既存の比較結果を上書きしない。
    with path.open('xb') as f:np.savez_compressed(f,**arrays)


def prepare(args):
    root=Path(args.data_root);manifest=json.loads((root/'dataset.json').read_text())
    settings=manifest['settings'];interval=float(settings['time_interval_hours'])
    target=datetime.fromisoformat(args.target_time.removesuffix('Z'))
    mapping={}
    for sample in manifest['samples']:
        end=datetime.fromisoformat(sample['time'].removesuffix('Z'))
        for i,path in enumerate(sample['frames']):
            mapping[end-timedelta(hours=interval*(len(sample['frames'])-1-i))]=path
    times=[target+timedelta(hours=interval*(i-9)) for i in range(11)]
    missing=[t.isoformat() for t in times if t not in mapping]
    if missing:raise ValueError(f'前後の履歴フレームがありません: {missing}')
    y,x=args.row,args.col
    if min(y,x)<0:raise ValueError('切り出し位置は0以上です')
    paths=[mapping[t] for t in times]
    sst=np.stack([np.array(read_array(root,p)[y:y+256,x:x+256]) for p in paths])
    land=np.stack([np.array(read_array(root,p,'land_mask')[y:y+256,x:x+256],dtype=bool) for p in paths]).any(0)
    if sst.shape!=(11,256,256):raise ValueError('切り出し範囲が画像外です')
    valid=np.isfinite(sst)&~land[None]
    metadata=dict(target_time=target.isoformat(),time_interval_hours=interval,origin=[y,x],
                  source_root=str(root.resolve()),frame_paths=paths,units='degC')
    save_npz(args.output,sst_c=np.where(valid,sst,0).astype('float32'),mask=valid.astype('float32'),
             ocean=(~land)[None].astype('float32'),metadata=np.array(json.dumps(metadata)))


def simulate(args):
    """JCOPEを教師とし、時刻ごとに異なる実観測マスクで隠した11枚を作る。"""
    root=Path(args.simulation_root)
    manifest=json.loads((root/'simulation.json').read_text())
    if manifest.get('units')!='degC':raise ValueError('JCOPEは℃単位が必要です')
    with np.load(args.masks,allow_pickle=False) as z:
        masks=np.array(z['mask']);mask_meta=json.loads(str(z['metadata']))
    if masks.shape!=(11,256,256):raise ValueError('prepareで作った11枚のマスクを指定してください')
    if all(np.array_equal(masks[0],m) for m in masks[1:]):raise ValueError('全時刻共通の追加マスクは使用しません')
    target=datetime.fromisoformat(args.target_time.removesuffix('Z'));dt=float(mask_meta['time_interval_hours'])
    mapping={datetime.fromisoformat(r['time'].removesuffix('Z')):r['path'] for r in manifest['frames']}
    times=[target+timedelta(hours=dt*(i-9)) for i in range(11)]
    if any(t not in mapping for t in times):raise ValueError('JCOPEの前後履歴が不足しています')
    if min(args.row,args.col)<0:raise ValueError('切り出し位置は0以上です')
    y,x=args.row,args.col
    truth=np.stack([np.array(read_array(root,mapping[t])[y:y+256,x:x+256]) for t in times])
    if truth.shape!=(11,256,256) or not np.isfinite(truth).all():
        raise ValueError('初期比較は全11時刻で欠損のない海上パッチを指定してください')
    valid=masks>0
    meta=dict(units='degC',target_time=target.isoformat(),time_interval_hours=dt,origin=[y,x],
              teacher='JCOPE simulation',source_root=str(root.resolve()),mask_source=mask_meta,
              frame_paths=[mapping[t] for t in times])
    save_npz(args.output,sst_c=np.where(valid,truth,0).astype('float32'),mask=valid.astype('float32'),
             ocean=np.ones((1,256,256),dtype='float32'),truth_c=truth[9:10].astype('float32'),
             truth_mask=np.ones((1,256,256),dtype='float32'),metadata=np.array(json.dumps(meta)))


def cache(args):
    config=load_config(args.config)
    base=FrozenReconstruction(args.base_checkpoint).to(args.device)
    flow=FrozenFlowTransport(config['flow']).to(args.device)
    with np.load(args.input,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']));sst=np.array(z['sst_c']);mask=np.array(z['mask']);ocean=np.array(z['ocean'])
        truth={k:np.array(z[k]) for k in ('truth_c','truth_mask') if k in z}
    if meta.get('units')!='degC':raise ValueError('入力水温の単位はdegCが必要です')
    if sst.shape!=(11,256,256) or mask.shape!=sst.shape or ocean.shape!=(1,256,256):raise ValueError('入力形状が不正です')
    if not np.isfinite(sst[mask>0]).all() or not np.isin(mask,[0,1]).all() or not np.isin(ocean,[0,1]).all():
        raise ValueError('観測値またはマスクが不正です')
    if float(meta['time_interval_hours'])!=float(base.config['data']['time_interval_hours']):
        raise ValueError('第1段階と時間間隔が不一致です')
    tensors=[torch.tensor(a,dtype=torch.float32,device=args.device)[None] for a in (sst,mask,ocean)]
    with torch.no_grad():
        restored=base(*tensors)
        fields=flow(restored,tensors[0][:,8:11],tensors[1][:,8:11],tensors[2])
    def digest(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        return h.hexdigest()
    from src.models.raft_features import checkpoint_path,flow_settings
    meta.update(format=FORMAT,base_sha256=digest(args.base_checkpoint),
                raft_sha256=digest(checkpoint_path(flow_settings({'checkpoint':config['flow']['raft_checkpoint']}))),
                flow_settings=config['flow'],input_sha256=digest(args.input))
    save_npz(args.output,**{k:v[0].cpu().numpy() for k,v in fields.items()},
             restored=restored[0].cpu().numpy(),metadata=np.array(json.dumps(meta)),**truth)
    print(f'固定特徴を保存: {args.output}; 補正候補={int(fields["gate"].sum())}画素',flush=True)


class CacheDataset(Dataset):
    def __init__(self,manifest):
        path=Path(manifest);records=json.loads(path.read_text())
        if records.get('split')!='train':raise ValueError('学習にはsplit: trainの明示が必要です')
        self.paths=[path.parent/p for p in records['files']]
        if not self.paths:raise ValueError('学習ファイルがありません')
        self.signature=None
        for p in self.paths:
            with np.load(p,allow_pickle=False) as z:
                meta=json.loads(str(z['metadata']))
                if meta.get('format')!=FORMAT:raise ValueError('キャッシュ形式が不正です')
                signature={k:meta[k] for k in ('base_sha256','raft_sha256','flow_settings')}
                if self.signature is not None and signature!=self.signature:raise ValueError('異なる構成のキャッシュを混在できません')
                self.signature=signature
                if not records['start']<=meta['target_time'][:10]<=records['end']:raise ValueError('学習期間外の入力があります')
                target=datetime.fromisoformat(meta['target_time'].removesuffix('Z'));dt=float(meta['time_interval_hours'])
                if (target-timedelta(hours=9*dt)).date().isoformat()<records['start'] or (target+timedelta(hours=dt)).date().isoformat()>records['end']:
                    raise ValueError('前後の入力履歴が学習期間境界を越えています')
                for key in FIELDS:
                    if z[key].shape!=(1,256,256) or not np.isfinite(z[key]).all():raise ValueError(f'不正な特徴: {key}')
                if 'truth_c' not in z or 'truth_mask' not in z:raise ValueError('隠した領域の正解水温が必要です。自然雲の欠損を正解にできません')
                if z['truth_c'].shape!=(1,256,256) or z['truth_mask'].shape!=(1,256,256):raise ValueError('教師配列は[1,256,256]です')
                valid=(z['truth_mask']>0)&np.isfinite(z['truth_c'])&(z['observed_mask']==0)&(z['ocean']>0)&(z['gate']>0)
                if not valid.any():raise ValueError(f'学習可能な補正画素がありません: {p}')
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with np.load(self.paths[i],allow_pickle=False) as z:
            return {k:torch.tensor(z[k],dtype=torch.float32) for k in (*FIELDS,'truth_c','truth_mask')}


def train(args):
    torch.manual_seed(42)
    config=load_config(args.config);settings=config['training'];dataset=CacheDataset(args.manifest)
    if dataset.signature['flow_settings']!=config['flow']:raise ValueError('設定とキャッシュのフロー条件が不一致です')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    model=LocalFlowRefiner(**config['refiner']).to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    loader=DataLoader(dataset,batch_size=settings['batch_size'],shuffle=True)
    with (output/'training.jsonl').open('w') as log:
        for epoch in range(settings['epochs']):
            total=0.;count=0
            for batch in loader:
                batch={k:v.to(args.device) for k,v in batch.items()}
                pred=model(batch)['refined']
                valid=(batch['truth_mask']>0)&(batch['observed_mask']==0)&(batch['ocean']>0)&(batch['gate']>0)
                loss=supervised_refinement_loss(pred,batch['truth_c'],valid)
                optimizer.zero_grad();loss.backward();optimizer.step()
                total+=loss.item()*len(pred);count+=len(pred)
            result=dict(epoch=epoch+1,loss=total/count)
            print(result,flush=True);log.write(json.dumps(result)+'\n');log.flush()
            state=dict(format=FORMAT,config=config,signature=dataset.signature,model=model.state_dict(),epoch=epoch+1)
            torch.save(state,output/'latest.tmp');(output/'latest.tmp').replace(output/'latest.pth')


def infer(args):
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if state['format']!=FORMAT:raise ValueError('後段重みの形式が不一致です')
    model=LocalFlowRefiner(**state['config']['refiner']).to(args.device)
    model.load_state_dict(state['model'],strict=True);model.eval()
    with np.load(args.input,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata']))
        if {k:meta[k] for k in state['signature']}!=state['signature']:raise ValueError('第1段階またはフロー条件が学習時と不一致です')
        fields={k:torch.tensor(z[k],device=args.device)[None] for k in FIELDS}
        truth={k:np.array(z[k]) for k in ('truth_c','truth_mask') if k in z}
    with torch.no_grad():result=model(fields)
    save_npz(args.output,**{k:v[0].cpu().numpy() for k,v in {**fields,**result}.items()},metadata=np.array(json.dumps(meta)),**truth)


def main():
    parser=argparse.ArgumentParser(description='固定した既存GANに接続する局所フロー補正')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--data-root',required=True);p.add_argument('--target-time',required=True)
    p.add_argument('--row',type=int,required=True);p.add_argument('--col',type=int,required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('simulate');p.add_argument('--simulation-root',required=True);p.add_argument('--masks',required=True)
    p.add_argument('--target-time',required=True);p.add_argument('--row',type=int,required=True)
    p.add_argument('--col',type=int,required=True);p.add_argument('--output',required=True)
    p=sub.add_parser('cache');p.add_argument('--base-checkpoint',required=True);p.add_argument('--input',required=True)
    p.add_argument('--config',default='config_flow_refinement.yaml');p.add_argument('--output',required=True);p.add_argument('--device',default='cpu')
    p=sub.add_parser('train');p.add_argument('--manifest',required=True);p.add_argument('--config',default='config_flow_refinement.yaml')
    p.add_argument('--output',required=True);p.add_argument('--device',default='cpu')
    p=sub.add_parser('infer');p.add_argument('--input',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cpu')
    args=parser.parse_args();globals()[args.command](args)


if __name__=='__main__':main()
