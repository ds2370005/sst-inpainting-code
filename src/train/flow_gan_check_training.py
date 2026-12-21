# 役割: 保存済みの複数サンプルを一巡する10エポック学習と、損失別の比較診断を行う。
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.flow_discriminator import FlowDiscriminator
from src.models.local_refiner import FlowGANRefiner
from src.models.flow_feature_matching import feature_matching_loss
from src.train.train_stage2 import load, tensor, timed
from src.train.flow_gan_check_data import validate_cache, fingerprint
from src.preprocessing.common import write_json


def epoch_schedule(count,real_count,real_batch,seed,epoch):
    """衛星は毎エポック全件を一度ずつ。比較モード間で順序・Real・ペアを統一する。"""
    rng=np.random.default_rng(seed+epoch)
    order=rng.permutation(count)
    for index in order:
        real=rng.choice(real_count,size=min(real_batch,real_count),replace=False)
        yield int(index),[int(i) for i in real],int(rng.integers(2))


def batch_from_record(root,record,device):
    return {k:tensor(v,device) for k,v in load(root/record['path'])[1].items()}


def corrected_flow(raft,b,refined,pair):
    first,second=(b['restored'][:,:1],refined) if pair==0 else (refined,b['restored'][:,2:3])
    return flow_features(raft(first,second))


def loss_gradient_norm(loss,model,weight=1.):
    """損失ごとの影響を計測。optimizerの.gradには蓄積しない。"""
    gradients=torch.autograd.grad(loss,tuple(model.parameters()),retain_graph=True,allow_unused=True)
    norm=sum(g.square().sum() for g in gradients if g is not None).sqrt()
    return dict(unweighted=float(norm.detach()),weighted=float(norm.detach())*weight)


def plot_curves(path,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,key in zip(axes.flat,('loss_total','loss_rec','loss_flow','loss_fm','loss_residual','loss_d')):
        ax.plot([r['epoch'] for r in rows],[r[key] for r in rows],marker='o');ax.set_title(key)
        ax.set_xlabel('Epoch');ax.grid(alpha=.3)
    fig.suptitle('Training losses only — not reconstruction accuracy')
    fig.tight_layout();fig.savefig(path);plt.close(fig)


def previews(out,epoch,model,disc,raft,root,records,ids,device,mode):
    """毎回同じ入力を保存する。自然雲内部の誤差や精度とは呼ばない。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    model.eval();disc.eval();reports=[]
    folder=out/'previews'/f'epoch_{epoch:03d}';folder.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        for number,index in enumerate(ids):
            record=records[index];b=batch_from_record(root,record,device)
            raw,result,delta=model(b['restored'],b['features'],b['observed'],b['mask'])
            # 観測値の合成条件をそろえ、合成による変化をCNNの効果と取り違えない。
            base=torch.where(b['mask'].bool(),b['observed'],b['restored'][:,1:2])
            correction=result-base
            score=None
            if raft is not None:
                logits=disc(corrected_flow(raft,b,result,0))
                score=1-F.interpolate(logits.sigmoid(),size=result.shape[-2:],mode='bilinear',align_corners=False)
            values=[b['observed'],base,result,correction,b['mask'],score]
            titles=['Observed SST','Stage 1 + observed copy','Refined SST','Applied correction (C)',
                    'Observed mask','Low realism (not physical error)' if score is not None else 'Flow discriminator disabled']
            fig,axes=plt.subplots(2,3,figsize=(14,8))
            for i,(ax,value,title) in enumerate(zip(axes.flat,values,titles)):
                ax.set_title(title,fontsize=10)
                if value is None:ax.axis('off');continue
                array=value[0,0].cpu().numpy()
                if i==0:array=np.ma.masked_where(b['mask'][0,0].cpu().numpy()==0,array)
                bounds=(0,35) if i<3 else ((-2,2) if i==3 else (0,1))
                cmap=plt.get_cmap('coolwarm' if i<4 else 'gray').copy();cmap.set_bad('lightgray')
                image=ax.imshow(array,vmin=bounds[0],vmax=bounds[1],cmap=cmap);fig.colorbar(image,ax=ax)
            fig.suptitle(f'TRAINING preview / {mode} / epoch={epoch} / {record["target_time"]} / no cloud truth')
            fig.tight_layout();fig.savefig(folder/f'sample_{number:02d}.png');plt.close(fig)
            arrays=dict(base=base[0].cpu().numpy(),stage1_raw=b['restored'][0,1:2].cpu().numpy(),
                        refined=result[0].cpu().numpy(),correction=correction[0].cpu().numpy(),
                        observed=b['observed'][0].cpu().numpy(),mask=b['mask'][0].cpu().numpy())
            if score is not None:arrays['low_realism']=score[0].cpu().numpy()
            np.savez_compressed(folder/f'sample_{number:02d}.npz',**arrays)
            missing=~b['mask'].bool()
            reports.append(dict(path=record['path'],target_time=record['target_time'],origin=record['origin'],
                                raw_observed_mae_c=float((raw-b['observed']).abs()[b['mask'].bool()].mean()),
                                cloud_correction_rms_c=float(correction[missing].square().mean().sqrt()),
                                scope='training_diagnostic_no_cloud_ground_truth'))
    write_json(folder/'samples.json',reports);model.train()


def train_check(config,device,resume=False):
    settings=config['training'];mode=settings['mode'];use_flow=mode!='rec_only';use_fm=mode=='adv_fm'
    root=Path(config['paths']['cache_dir']);out=Path(config['paths']['run_dir'])/mode
    manifest=validate_cache(config)
    records=manifest['stage1'];real_records=manifest['real']
    # 学習設定と参照キャッシュの一覧を固定し、異なる実験への途中再開を防ぐ。
    identity=dict(cache_manifest_hash=fingerprint(manifest),training=settings,flow=config['flow'])
    checkpoint=out/'latest.pth'
    if out.exists():
        if not resume:raise FileExistsError(f'出力先が存在します。再開には--resume: {out}')
        saved=json.loads((out/'experiment.json').read_text())
        if saved['identity']!=identity:raise ValueError('再開時の学習設定またはキャッシュが異なります')
    else:
        out.mkdir(parents=True)
        write_json(out/'experiment.json',dict(identity=identity,config=config,
                   scope='implementation_check_uses_2026_training_not_2026_holdout_evaluation'))
    (out/'updates').mkdir(exist_ok=True)
    seed=settings['seed'];torch.manual_seed(seed)
    if str(device).startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    times={};start_time=time.perf_counter()
    with timed(times,'model_load',device):
        refiner=FlowGANRefiner().to(device);disc=FlowDiscriminator().to(device)
        raft=DifferentiableFrozenRAFT(config['paths']['raft_checkpoint'],config['flow']['iterations']).to(device) if use_flow else None
    og=torch.optim.Adam(refiner.parameters(),lr=settings['learning_rate'])
    od=torch.optim.Adam(disc.parameters(),lr=settings['learning_rate'])
    start_epoch=0;history=[];gradient_report=None
    if resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        if state['identity']!=identity:raise ValueError('チェックポイントの条件が異なります')
        refiner.load_state_dict(state['refiner']);disc.load_state_dict(state['discriminator'])
        og.load_state_dict(state['optimizer_g']);od.load_state_dict(state['optimizer_d'])
        start_epoch=state['epoch'];history=state['history'];gradient_report=state['gradient_report']
    frozen_before=[p.detach().clone() for p in raft.parameters()] if raft is not None else []
    ids=sorted(map(int,np.random.default_rng(seed).choice(len(records),size=min(settings['preview_count'],len(records)),replace=False)))
    write_json(out/'preview_selection.json',[records[i] for i in ids])
    if start_epoch==0:
        with timed(times,'initial_previews',device):previews(out,0,refiner,disc,raft,root,records,ids,device,mode)
    weights=dict(rec=settings['lambda_rec'],flow=settings['lambda_flow'] if use_flow else 0.,
                 fm=settings['lambda_fm'] if use_fm else 0.,residual=settings['lambda_residual'])
    for epoch in range(start_epoch,settings['epochs']):
        began=time.perf_counter();totals={k:0. for k in ('loss_total','loss_rec','loss_flow','loss_fm','loss_residual','loss_d')}
        epoch_times={};refiner.train();disc.train()
        log_path=out/'updates'/f'epoch_{epoch+1:03d}.jsonl'
        with log_path.open('w',encoding='utf-8') as log:
            for step,(index,real_ids,pair) in enumerate(epoch_schedule(len(records),len(real_records),settings['real_batch_size'],seed,epoch),1):
                timing={}
                with timed(timing,'cache_read',device):
                    b=batch_from_record(root,records[index],device)
                    if use_flow:
                        real=torch.cat([tensor(load(root/real_records[i]['path'])[1]['features'],device) for i in real_ids])
                og.zero_grad(set_to_none=True)
                with timed(timing,'refiner_forward',device):
                    raw,refined,delta=refiner(b['restored'],b['features'],b['observed'],b['mask'])
                adv=fm=delta.sum()*0;ld=delta.detach().sum()*0
                if use_flow:
                    with timed(timing,'refined_raft_forward',device):fake=corrected_flow(raft,b,refined,pair)
                    with timed(timing,'discriminator_update',device):
                        disc.requires_grad_(True);od.zero_grad(set_to_none=True)
                        ld=F.softplus(-disc(real)).mean()+F.softplus(disc(fake.detach())).mean()
                        if not torch.isfinite(ld):raise RuntimeError('識別器損失が非有限です')
                        ld.backward()
                        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in disc.parameters()):raise RuntimeError('識別器の勾配が非有限です')
                        od.step();od.zero_grad(set_to_none=True);disc.requires_grad_(False)
                    with timed(timing,'flow_and_feature_matching_losses',device):
                        logits,fake_features=disc.forward_with_features(fake)
                        adv=F.softplus(-logits).mean()
                        if use_fm:
                            with torch.no_grad():_,real_features=disc.forward_with_features(real)
                            fm=feature_matching_loss(fake_features,real_features)
                with timed(timing,'reconstruction_losses',device):
                    rec=((raw-b['observed']).abs()*b['mask']).sum()/b['mask'].sum()
                    residual=delta.square().mean()
                    loss=weights['rec']*rec+weights['flow']*adv+weights['fm']*fm+weights['residual']*residual
                if not torch.isfinite(loss):raise RuntimeError('生成器損失が非有限です')
                if gradient_report is None:
                    with timed(timing,'individual_gradient_checks',device):
                        gradient_report={k:loss_gradient_norm(value,refiner,weights[k]) for k,value in
                                         [('rec',rec),('residual',residual)]+([('flow',adv)] if use_flow else [])+([('fm',fm)] if use_fm else [])}
                    for key in ('flow','fm'):
                        if weights[key]>0 and (not np.isfinite(gradient_report[key]['weighted']) or gradient_report[key]['weighted']<=0):
                            raise RuntimeError(f'{key}損失からRefinerへの勾配が有限・非ゼロではありません')
                    write_json(out/'gradient_check.json',gradient_report)
                    print('損失別勾配: '+json.dumps(gradient_report),flush=True)
                with timed(timing,'generator_backward_update',device):
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in refiner.parameters()):raise RuntimeError('Refinerの勾配が非有限です')
                    if epoch==0 and step==1:before=[p.detach().clone() for p in refiner.parameters()]
                    og.step()
                    if epoch==0 and step==1 and not any(not torch.equal(p,q) for p,q in zip(refiner.parameters(),before)):
                        raise RuntimeError('初回のRefiner更新を確認できません')
                losses=dict(loss_total=float(loss.detach()),loss_rec=float(rec.detach()),loss_flow=float(adv.detach()),
                            loss_fm=float(fm.detach()),loss_residual=float(residual.detach()),loss_d=float(ld.detach()))
                for key,value in losses.items():totals[key]+=value
                for key,value in timing.items():epoch_times[key]=epoch_times.get(key,0.)+value
                row=dict(epoch=epoch+1,step=step,steps=len(records),sample=records[index]['path'],pair=pair,
                         real_samples=[real_records[i]['path'] for i in real_ids] if use_flow else [],
                         timings_seconds=timing,**losses)
                log.write(json.dumps(row)+'\n')
                if step==1 or step%settings['log_every']==0 or step==len(records):
                    log.flush();print(f'epoch={epoch+1}/{settings["epochs"]} batch={step}/{len(records)} '+
                                     ' '.join(f'{k}={v:.7g}' for k,v in losses.items()),flush=True)
        with timed(epoch_times,'frozen_weight_check',device):
            frozen=raft is None or all(p.grad is None and torch.equal(p,q) for p,q in zip(raft.parameters(),frozen_before))
            if not frozen:raise RuntimeError('RAFTの固定重みが変化しました')
        with timed(epoch_times,'fixed_previews',device):previews(out,epoch+1,refiner,disc,raft,root,records,ids,device,mode)
        row=dict(epoch=epoch+1,samples=len(records),seconds=time.perf_counter()-began,
                 raft_unchanged=frozen,timings_seconds=epoch_times,**{k:v/len(records) for k,v in totals.items()})
        history.append(row)
        state=dict(identity=identity,epoch=epoch+1,refiner=refiner.state_dict(),discriminator=disc.state_dict(),
                   optimizer_g=og.state_dict(),optimizer_d=od.state_dict(),history=history,gradient_report=gradient_report)
        torch.save(state,out/'latest.tmp');(out/'latest.tmp').replace(checkpoint)
        # チェックポイントを正として、途中再開時も重複しないエポック履歴を出す。
        write_json(out/'epochs.json',history);plot_curves(out/'loss_curves.png',history)
        print(f'epoch={epoch+1} 完了: {row["seconds"]:.1f}秒 平均損失={row["loss_total"]:.6f}',flush=True)
    # 最終保存後に中断した場合も、--resumeで完了レポートを再生成できる。
    write_json(out/'epochs.json',history);plot_curves(out/'loss_curves.png',history)
    report=dict(status='complete',epochs_completed=len(history),stage1_samples=len(records),real_samples=len(real_records),
                mode=mode,effective_weights=weights,epoch_definition='one_shuffled_pass_without_replacement',
                gradient_check=gradient_report,session_elapsed_seconds=time.perf_counter()-start_time,
                total_epoch_seconds=sum(r['seconds'] for r in history),setup_timings=times,
                scope='training_diagnostics_only_no_proof_of_eddy_reconstruction',
                previews='fixed_training_samples',cache_manifest=str(root/'manifest.json'))
    if str(device).startswith('cuda'):report['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
    write_json(out/'report.json',report)
    return report
