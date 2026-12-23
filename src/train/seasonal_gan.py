"""月別の固定CNN特徴分布とFlow PatchGANで第1段階の中央画像を補正する。"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from src.models.flow_discriminator import FlowDiscriminator
from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.flow_feature_matching import feature_matching_loss
from src.models.local_refiner import FlowGANRefiner
from src.models.seasonal_encoder import reference
from src.preprocessing.common import write_json
from src.preprocessing.seasonal_flow import save
from src.train.flow_gan_check_data import fingerprint
from src.train.flow_gan_check_training import batch_from_record, loss_gradient_norm
from src.train.train_stage2 import digest
from src.train.jcope_encoder import cache_year, pretrain, maps, checkpoint, crop
from visualize.seasonal_cnn import plot, preview


def target_month(row):
    t = datetime.fromisoformat(row['target_time'].replace('Z','+00:00'))
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc)
    return f'2025{t.month:02d}'


def monthly_loss(encoder,fake,ref):
    # 2組とも中央時刻の月を使い、有効地点の各チャネルで直接損失を計算する。
    mean,std,valid = ref
    if not valid.any():
        raise ValueError('対象月・海域の参照特徴がありません')
    z = (encoder(fake*32)-mean)/std
    values = z.masked_select(valid)
    return F.smooth_l1_loss(values,torch.zeros_like(values))


def refine(model,raft,b):
    # B案では補正に参照統計やゲートを使わない。前後画像は固定する。
    images=b['restored']
    result,correction,_=model(images,b['features'],None)
    fake=flow_features(raft(torch.cat([images[:,:1],result]),torch.cat([result,images[:,2:3]])))
    return result,correction,fake


def train(a,encoder,files):
    manifest=json.loads((a.stage1/'manifest.json').read_text())
    rows=manifest['stage1'][:1] if a.smoke else manifest['stage1']
    stats={}
    for s in {target_month(row) for row in rows}:
        with np.load(a.output/f'{s}.npz') as z:
            stats[s]=dict(z)
    for index,row in enumerate(rows,1):
        if index==1 or index%5000==0 or index==len(rows):
            print(f'学習前のファイル照合 {index}/{len(rows)}',flush=True)
        if digest(a.stage1/row['path'])!=row['sha256']:
            raise ValueError(f"第1段階キャッシュ不一致: {row['path']}")
    model=FlowGANRefiner(valid_only=True).to(a.device)
    d=FlowDiscriminator().to(a.device)
    raft=DifferentiableFrozenRAFT(str(a.weights),4).to(a.device)
    gopt=torch.optim.Adam(model.parameters(),lr=1e-4)
    dopt=torch.optim.Adam(d.parameters(),lr=1e-4)
    path=a.output/'gan.pth'
    history=[]
    if path.exists():
        state=torch.load(path,map_location=a.device,weights_only=True)
        for key,obj in [('refiner',model),('disc',d),('gopt',gopt),('dopt',dopt)]:
            obj.load_state_dict(state[key])
        history=state['history']
    def sample(row):
        key=target_month(row)
        ref=reference(stats[key],row['origin'],256,a.device,1 if a.smoke else 8)
        return batch_from_record(a.stage1,row,a.device),key,ref

    @torch.no_grad()
    def show(epoch):
        for i,row in enumerate(selection):
            b,key,ref=sample(row)
            pred,delta,fake=refine(model,raft,b)
            original=b['features'].reshape_as(fake)
            arrays={k:x[0,0].cpu().numpy() for k,x in dict(base=b['restored'][:,1:2],refined=pred,
                    correction=delta).items()}
            arrays.update(month=key,before=monthly_loss(encoder,original,ref).item(),
                          after=monthly_loss(encoder,fake,ref).item())
            name=a.output/f'epoch_{epoch:02d}_sample_{i}'
            save(name.with_suffix('.npz'),**arrays)
            preview(name.with_suffix('.png'),arrays)
    selection = [rows[i] for i in np.random.default_rng(42).choice(len(rows),min(3,len(rows)),replace=False)]
    write_json(a.output/'preview_selection.json',selection)
    if not history:
        show(0)
    for epoch in range(len(history),a.epochs):
        rng=np.random.default_rng(42+epoch)
        totals={}
        for step,index in enumerate(rng.permutation(len(rows)),1):
            b,key,ref=sample(rows[index])
            real=torch.cat([crop(rng.choice(files[key]),rng,a.device,True)[0]/32 for _ in range(2)])
            gopt.zero_grad()
            pred,delta,fake=refine(model,raft,b)
            month_loss=monthly_loss(encoder,fake,ref)
            d.requires_grad_(True)
            dopt.zero_grad()
            ld=F.softplus(-d(real)).mean()+F.softplus(d(fake.detach())).mean()
            if not ld.isfinite():
                raise ValueError('識別器損失が非有限です')
            ld.backward()
            torch.nn.utils.clip_grad_norm_(d.parameters(),10,error_if_nonfinite=True)
            dopt.step()
            d.requires_grad_(False)
            logits,ff=d.forward_with_features(fake)
            _,rf=d.forward_with_features(real)
            adv=F.softplus(-logits).mean()
            fm=feature_matching_loss(ff,rf)
            rec=((pred-b['observed']).abs()*b['mask']).sum()/b['mask'].sum()
            total=rec+.1*adv+.1*fm+.01*delta.square().mean()+a.strength*month_loss
            if not total.isfinite():
                raise ValueError('生成器損失が非有限です')
            if epoch==0 and step==1:
                grad=loss_gradient_norm(month_loss,model,a.strength)
                write_json(a.output/'month_gradient.json',grad)
                if not 0<grad['weighted']<float('inf'):
                    raise ValueError('月別特徴損失の勾配を確認できません')
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            gopt.step()
            losses=dict(total=total,rec=rec,adv=adv,fm=fm,monthly=month_loss,disc=ld)
            for k,v in losses.items():
                totals[k]=totals.get(k,0)+v.detach().item()
            if step==1 or step%25==0 or step==len(rows):
                print(f'GAN {epoch+1}/{a.epochs} {step}/{len(rows)} 月別特徴損失={month_loss.item():.5g}',flush=True)
        history.append({k:v/len(rows) for k,v in totals.items()})
        show(epoch+1)
        write_json(a.output/'gan_loss.json',history)
        checkpoint(path,refiner=model.state_dict(),disc=d.state_dict(),gopt=gopt.state_dict(),
                   dopt=dopt.state_dict(),history=history)


def run_settings(a):
    settings={k:str(v) for k,v in vars(a).items() if k not in ('resume','phase','device')}
    settings['method']='monthly_B_valid_v2'
    return settings


def run(a):
    torch.manual_seed(42)
    settings=run_settings(a)
    dest=a.output/'config.json'
    if a.output.exists() and any(a.output.iterdir()):
        if not a.resume or not dest.exists() or json.loads(dest.read_text())!=settings:
            raise ValueError('出力先または再開条件を確認してください')
    write_json(dest,settings)
    files,lat,lon=cache_year(a)
    source_id = a.output/'source_id.json'
    source_hash = digest(a.cache/'sources.json')
    if source_id.exists() and json.loads(source_id.read_text()) != source_hash:
        raise ValueError('事前学習に使用したJCOPE入力が変わっています')
    write_json(source_id, source_hash)
    encoder=pretrain(a,files)
    maps(a,files,encoder,lat,lon)
    plot(a.output)
    if a.phase=='all':
        manifest=json.loads((a.stage1/'manifest.json').read_text())
        sig=manifest['signature']
        if (manifest['status']!='complete' or not manifest['stage1'] or sig['flow']['iterations']!=4
                or sig['flow']['raft_sha256']!=digest(a.weights)
                or sig['grid_sha256']!=[digest(a.input/f'{k}.npy') for k in ('lat','lon')]):
            raise ValueError('第1段階の格子・RAFT条件・キャッシュを確認してください')
        identity=a.output/'stage1.json'
        if identity.exists() and json.loads(identity.read_text())!=fingerprint(manifest):
            raise ValueError('第1段階キャッシュが変わっています')
        write_json(identity,fingerprint(manifest))
        train(a,encoder,files)
    print(f'完了: {a.output}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('/data2/itoh/datas/JCOPE-T_aligned'))
    p.add_argument('--raw',type=Path,default=Path('/data2/itoh/JCOPE-T'))
    p.add_argument('--stage1',type=Path,default=Path('/data2/itoh/datas/flow_gan_check_epoch10_001'))
    p.add_argument('--weights',type=Path,default=Path('weights/raft/raft-chairs.pth'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--phase',choices=['all','maps'],default='all')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--ae-epochs',type=int,default=10)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--strength',type=float,default=.1)
    a=p.parse_args()
    if min(a.ae_epochs,a.epochs)<1 or not 0<a.strength<float('inf'):
        p.error('エポック数と月別特徴損失係数は正の値にしてください')
    if a.smoke:
        a.epochs=a.ae_epochs=1
    suffix='_smoke' if a.smoke else ''
    a.cache=a.cache or Path('/data2/itoh/datas/jcope_flow_2025_valid'+('_monthly_smoke' if a.smoke else ''))
    a.output=a.output or Path('outputs/monthly_gan_2025_valid'+suffix)
    run(a)
