# 役割: 第1段階を変更せず、フローGANの事前計算・学習・勾配検査・時間計測を行う。
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.flow_discriminator import FlowDiscriminator
from src.models.local_refiner import FlowGANRefiner
from src.models.flow_refinement import FrozenReconstruction
from src.models.raft_features import checkpoint_path, flow_settings
from src.preprocessing.common import read_array, window_sum


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@contextmanager
def timed(times, key, device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    start = time.perf_counter()
    yield
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    times[key] = times.get(key, 0.) + time.perf_counter() - start


def spec(a):
    path = checkpoint_path(flow_settings({'checkpoint': a.raft_checkpoint}))
    return dict(format='flow_gan_v1', raft_sha256=digest(path), iterations=a.iterations,
                scale=32., units='degC', interval_hours=6, direction='earlier_to_later',
                representation='sst_0_35_repeated_rgb', size=256)


def save(path, meta, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f, metadata=np.array(json.dumps(meta)), **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z['metadata'])), {k: np.array(z[k]) for k in z.files if k != 'metadata'}


def tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)[None]


def precompute(a):
    times = {}
    signature = spec(a)
    with timed(times, 'raft_load', a.device):
        raft = DifferentiableFrozenRAFT(a.raft_checkpoint, a.iterations).to(a.device)
    if a.command == 'real':
        root = Path(a.simulation_root)
        manifest = json.loads((root / 'simulation.json').read_text())
        if manifest['units'] != 'degC':
            raise ValueError('℃単位の整列済みJCOPEが必要です')
        stamp = datetime.fromisoformat(a.time.rstrip('Z'))
        mapping = {datetime.fromisoformat(r['time'].rstrip('Z')): r['path'] for r in manifest['frames']}
        dates = [stamp, stamp + timedelta(hours=6)]
        with timed(times, 'read_simulation', a.device):
            images = [read_array(root, mapping[t]) for t in dates]
            if a.row is None:
                valid = np.isfinite(images[0]) & np.isfinite(images[1])
                loc = np.argwhere(window_sum(valid, 256) == 256 * 256)
                if not len(loc):
                    raise ValueError('欠損のない海上256パッチがありません')
                y, x = map(int, loc[0])
            else:
                y, x = a.row, a.col
            pair = np.stack([im[y:y+256, x:x+256] for im in images]).astype('float32')
            if pair.shape != (2, 256, 256) or not np.isfinite(pair).all():
                raise ValueError('Realは2時刻とも欠損のない256海上パッチが必要です')
        with torch.no_grad(), timed(times, 'real_raft_features', a.device):
            p = tensor(pair, a.device)
            features = flow_features(raft(p[:, :1], p[:, 1:]))[0].cpu().numpy()
        signature.update(kind='real', times=[t.isoformat() for t in dates], origin=[y, x],
                         source=str(root.resolve()), grid_sha256=[digest(root / f'{k}.npy') for k in ('lat','lon')])
        arrays = dict(features=features)
    else:
        meta, arrays_in = load(a.input)
        if meta.get('units') != 'degC' or float(meta.get('time_interval_hours', 0)) != 6:
            raise ValueError('既存prepareで作成した6時間間隔・℃の11枚を指定してください')
        sst, mask, ocean = [arrays_in[k] for k in ('sst_c', 'mask', 'ocean')]
        if sst.shape != (11,256,256) or mask.shape != sst.shape or ocean.shape != (1,256,256):
            raise ValueError('11枚・256パッチの入力が必要です')
        if not np.isin(mask,[0,1]).all() or not (ocean == 1).all() or not np.isfinite(sst).all():
            raise ValueError('最小版は陸なし海上パッチ・有限水温・二値マスクのみ対応します')
        if not mask[9].any() or mask[9].all():
            raise ValueError('対象時刻には観測と欠損の両方が必要です')
        with timed(times, 'stage1_load', a.device):
            stage1 = FrozenReconstruction(a.base_checkpoint).to(a.device)
        if float(stage1.config['data']['time_interval_hours']) != 6:
            raise ValueError('第1段階の間隔が6時間ではありません')
        with timed(times, 'stage1_three_reconstructions', a.device):
            restored = stage1(tensor(sst,a.device), tensor(mask,a.device), tensor(ocean,a.device))
        with torch.no_grad(), timed(times, 'baseline_two_raft_pairs', a.device):
            features = torch.cat([flow_features(raft(restored[:,i:i+1], restored[:,i+1:i+2])) for i in (0,1)],1)
        target = datetime.fromisoformat(meta['target_time'].rstrip('Z'))
        root = Path(meta['source_root'])
        signature.update(kind='stage1', times=[(target+timedelta(hours=h)).isoformat() for h in (-54,6)],
                         input_sha256=digest(a.input), base_sha256=digest(a.base_checkpoint), source_metadata=meta,
                         grid_sha256=[digest(root / f'{k}.npy') for k in ('lat','lon')])
        arrays = dict(restored=restored[0].cpu().numpy(), features=features[0].cpu().numpy(),
                      observed=sst[9:10], mask=mask[9:10])
    signature['timings_seconds'] = times
    save(a.output, signature, **arrays)
    print(json.dumps(signature, ensure_ascii=False, indent=2), flush=True)


def draw(path, base, refined, delta, logits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    score = F.interpolate(logits.sigmoid(), size=base.shape[-2:], mode='bilinear', align_corners=False)
    fig, axes = plt.subplots(1,4,figsize=(14,4))
    for ax, im, title, bounds in zip(axes,[base,refined,delta,1-score],
            ['Stage 1','Refined SST','Correction (C)','Low realism score (not physical error)'],
            [(0,35),(0,35),(-2,2),(0,1)]):
        m=ax.imshow(im.detach().cpu().numpy()[0,0],vmin=bounds[0],vmax=bounds[1],cmap='coolwarm')
        ax.set_title(title,fontsize=9);fig.colorbar(m,ax=ax)
    fig.tight_layout();fig.savefig(path);plt.close(fig)


def train(a):
    if min(a.epochs,a.steps,a.iterations)<1 or min(a.lambda_rec,a.lambda_residual,a.lambda_flow)<0 or a.lambda_flow<=0:
        raise ValueError('正の更新回数・フロー係数、非負のその他係数が必要です')
    if not np.isfinite([a.lr,a.lambda_rec,a.lambda_residual,a.lambda_flow]).all() or a.lr<=0:
        raise ValueError('学習率と損失係数は有限、学習率は正数が必要です')
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    signature = spec(a)
    stages = [(load(p)[0], p) for p in sorted(Path(a.stage1_cache).glob('*.npz'))]
    reals = [(load(p)[0], p) for p in sorted(Path(a.real_cache).glob('*.npz'))]
    if not stages or not reals:
        raise ValueError('両方のキャッシュフォルダにnpzが必要です')
    base_hashes = {m.get('base_sha256') for m,_ in stages}
    if len(base_hashes)!=1:
        raise ValueError('第1段階の異なる重みを混在できません')
    for expected, rows in [('stage1',stages),('real',reals)]:
        for meta, path in rows:
            _, arrays = load(path)
            if meta['kind'] != expected or any(meta.get(k)!=v for k,v in signature.items()):
                raise ValueError('RAFT・特徴量キャッシュの条件が不一致です')
            if meta['grid_sha256'] != stages[0][0]['grid_sha256']:
                raise ValueError('Realと衛星の格子が一致しません')
            if any(not a.start <= t[:10] <= a.end for t in meta['times']):
                raise ValueError('入力履歴が指定学習期間を越えています')
            if any(not np.isfinite(x).all() for x in arrays.values()):
                raise ValueError('キャッシュに非有限値があります')
            shapes = {'features':(3,256,256)} if expected=='real' else {
                'restored':(3,256,256),'features':(6,256,256),'observed':(1,256,256),'mask':(1,256,256)}
            if any(arrays[k].shape!=shape for k,shape in shapes.items()):
                raise ValueError('キャッシュ形状が不正です')
            if expected=='stage1' and (not np.isin(arrays['mask'],[0,1]).all() or not arrays['mask'].any() or arrays['mask'].all()):
                raise ValueError('対象マスクには観測と欠損の両方が必要です')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    (out/'settings.json').write_text(json.dumps(vars(a),indent=2),encoding='utf-8')
    times={}
    with timed(times,'model_load',a.device):
        raft=DifferentiableFrozenRAFT(a.raft_checkpoint,a.iterations).to(a.device)
        refiner=FlowGANRefiner().to(a.device);disc=FlowDiscriminator().to(a.device)
    frozen_before=[p.detach().clone() for p in raft.parameters()]
    og=torch.optim.Adam(refiner.parameters(),lr=a.lr);od=torch.optim.Adam(disc.parameters(),lr=a.lr)
    epochs,steps=(1,1) if a.smoke else (a.epochs,a.steps)
    for epoch in range(epochs):
        for step in range(steps):
            step_start=time.perf_counter()
            timing={}
            with timed(timing,'cache_to_device',a.device):
                stage_path=stages[int(rng.integers(len(stages)))][1]
                real_path=reals[int(rng.integers(len(reals)))][1]
                b={k:tensor(v,a.device) for k,v in load(stage_path)[1].items()}
                real=tensor(load(real_path)[1]['features'],a.device)
            pair=int(rng.integers(2))
            og.zero_grad(set_to_none=True)
            with timed(timing,'refiner_forward',a.device):
                raw,refined,delta=refiner(b['restored'],b['features'],b['observed'],b['mask'])
            with timed(timing,'refined_raft_forward',a.device):
                first,second=(b['restored'][:,:1],refined) if pair==0 else (refined,b['restored'][:,2:3])
                fake=flow_features(raft(first,second))
            with timed(timing,'discriminator_update',a.device):
                disc.requires_grad_(True);od.zero_grad(set_to_none=True)
                ld=F.softplus(-disc(real)).mean()+F.softplus(disc(fake.detach())).mean()
                ld.backward();od.step();od.zero_grad(set_to_none=True)
            disc.requires_grad_(False)
            with timed(timing,'generator_losses',a.device):
                logits=disc(fake);adv=F.softplus(-logits).mean()
                rec=((raw-b['observed']).abs()*b['mask']).sum()/b['mask'].sum()
                residual=delta.square().mean()
                loss=a.lambda_flow*adv+a.lambda_rec*rec+a.lambda_residual*residual
            grad_norm=None
            if step==0 and epoch==0:
                with timed(timing,'flow_only_gradient_check',a.device):
                    gradients=torch.autograd.grad(adv,tuple(refiner.parameters()),retain_graph=True,allow_unused=True)
                    grad_norm=float(sum(g.square().sum() for g in gradients if g is not None).sqrt())
                if not np.isfinite(grad_norm) or grad_norm<=0:
                    raise RuntimeError('フロー損失単独からRefinerへの有限・非ゼロ勾配がありません')
            with timed(timing,'generator_backward_update',a.device):
                before=[p.detach().clone() for p in refiner.parameters()]
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in refiner.parameters()):
                    raise RuntimeError('Refinerの勾配が非有限です')
                og.step()
            with timed(timing,'parameter_integrity_checks',a.device):
                changed=any(not torch.equal(p,q) for p,q in zip(refiner.parameters(),before))
                frozen=all(torch.equal(p,q) and p.grad is None for p,q in zip(raft.parameters(),frozen_before))
            timing['update_wall_total']=time.perf_counter()-step_start
            if not changed or not frozen:
                raise RuntimeError('Refiner更新またはRAFT固定の検査に失敗しました')
            row=dict(epoch=epoch+1,step=step+1,pair=pair,stage1_cache=str(stage_path),real_cache=str(real_path),loss_d=ld.item(),loss_flow=adv.item(),
                     loss_rec=rec.item(),loss_residual=residual.item(),loss_total=loss.item(),
                     flow_only_refiner_grad_norm=grad_norm,refiner_changed=changed,raft_unchanged=frozen,
                     timings_seconds=timing)
            print(json.dumps(row,ensure_ascii=False),flush=True)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        with torch.no_grad(), timed(times,'visualization_and_final_inference',a.device):
            _,result,correction=refiner(b['restored'],b['features'],b['observed'],b['mask'])
            first,second=(b['restored'][:,:1],result) if pair==0 else (result,b['restored'][:,2:3])
            final_logits=disc(flow_features(raft(first,second)))
            draw(out/f'epoch_{epoch+1:03d}.png',b['restored'][:,1:2],result,correction*(1-b['mask']),final_logits)
            np.savez_compressed(out/'preview.npz',base=b['restored'][0,1:2].cpu().numpy(),
                                refined=result[0].cpu().numpy(),score=final_logits.sigmoid()[0].cpu().numpy())
        torch.save(dict(refiner=refiner.state_dict(),discriminator=disc.state_dict(),signature=signature,
                        base_sha256=next(iter(base_hashes)),settings=vars(a),epoch=epoch+1),out/'latest.pth')
    report=dict(status='smoke_passed' if a.smoke else 'complete',scope='training_diagnostic_not_accuracy_evaluation',
                setup_and_final_seconds=times,last_update=row,stage1_precompute_seconds=[m['timings_seconds'] for m,_ in stages],
                real_precompute_seconds=[m['timings_seconds'] for m,_ in reals])
    if str(a.device).startswith('cuda'):report['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description='第2段階フローGAN最小版（バッチ1）')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('real','stage1','train'):
        q=sub.add_parser(name)
        q.add_argument('--raft-checkpoint',default='weights/raft/raft-chairs.pth')
        q.add_argument('--iterations',type=int,default=4)
        q.add_argument('--device',default='cuda');q.add_argument('--output',required=True)
        if name=='real':
            q.add_argument('--simulation-root',required=True);q.add_argument('--time',required=True)
            q.add_argument('--row',type=int);q.add_argument('--col',type=int)
        elif name=='stage1':
            q.add_argument('--input',required=True);q.add_argument('--base-checkpoint',required=True)
        else:
            q.add_argument('--stage1-cache',required=True);q.add_argument('--real-cache',required=True)
            q.add_argument('--start',default='2025-01-01');q.add_argument('--end',default='2025-12-31')
            q.add_argument('--epochs',type=int,default=1);q.add_argument('--steps',type=int,default=10)
            q.add_argument('--smoke',action='store_true');q.add_argument('--seed',type=int,default=42)
            q.add_argument('--lr',type=float,default=1e-4)
            q.add_argument('--lambda-flow',type=float,default=.1)
            q.add_argument('--lambda-rec',type=float,default=1.)
            q.add_argument('--lambda-residual',type=float,default=.01)
    a=p.parse_args()
    if a.iterations<1: p.error('iterationsは正数です')
    if a.command=='real' and ((a.row is None)!=(a.col is None) or (a.row is not None and min(a.row,a.col)<0)):
        p.error('row・colは両方とも非負で指定してください')
    (train if a.command=='train' else precompute)(a)


if __name__=='__main__':
    main()
