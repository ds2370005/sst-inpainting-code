"""年間の各6時間ペアを一度保存し、CNN学習後に全域の月別特徴統計を作る。"""
import json
import numpy as np
import torch
from src.preprocessing.seasonal_flow import resolve_sources, read_raw, estimate, save, STEP, schedule
from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.seasonal_encoder import FlowAutoencoder, valid_cells, encoded_size
from src.preprocessing.common import write_json


def checkpoint(path, **values):
    tmp = path.with_suffix('.tmp')
    torch.save(values,tmp)
    tmp.replace(path)


def monthly_schedule(smoke=False):
    times = sorted(t for group in schedule().values() for t in group)
    return {f'2025{m:02d}': [t for t in times if t.month == m][:1 if smoke else None]
            for m in range(1, 13)}


def cache_year(a):
    # 通常版は既存の年間キャッシュの照合条件を保ち、集計だけ月別に変更する。
    plan = monthly_schedule(a.smoke)
    _,lat,lon,sources,info = resolve_sources(a, plan if a.smoke else None)
    root = a.cache
    if root == a.output:
        raise ValueError('年間フローと学習結果は別の場所に保存してください')
    meta = root/'sources.json'
    if root.exists() and any(root.iterdir()):
        if not meta.exists() or json.loads(meta.read_text()) != info:
            raise ValueError('年間フローの入力が違います。別の --cache を指定してください')
    write_json(meta,info)
    files = {k:[root/f'{t:%Y%m%d%H}.npy' for t in times] for k,times in plan.items()}
    raft = None
    def read(t):
        p = sources[t]
        im = read_raw(p,t,lat,lon) if p.suffix=='.nc' else np.load(p)
        if im.shape != (len(lat),len(lon)):
            raise ValueError(f'格子不一致: {p}')
        return im
    previous = None
    with torch.no_grad():
        for k,times in plan.items():
            for i,(t,path) in enumerate(zip(times,files[k]),1):
                if path.exists():
                    continue
                if raft is None:
                    raft = DifferentiableFrozenRAFT(str(a.weights),4).to(a.device)
                first = second if previous==t else read(t)
                previous = t+STEP
                second = read(previous)
                flow = estimate(raft,first,second,a.device)
                tmp = path.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.save(f,flow)
                tmp.replace(path)
                if i==1 or i%10==0:
                    print(f'年間RAFT {k} {i}/{len(times)}',flush=True)
    return files,lat,lon


def inputs(array,device):
    x = torch.tensor(array,device=device,dtype=torch.float32)[None]
    mask = x.isfinite().all(1,keepdim=True).float()
    return flow_features(x.nan_to_num())*32, mask


def crop(path,rng,device,clear=False):
    # 学習は毎ペア1パッチ。識別器には全画素が有効な海上パッチを使う。
    f = np.load(path,mmap_mode='r')
    for _ in range(256):
        y,x = rng.integers(np.array(f.shape[1:])-255)
        patch = f[:,y:y+256,x:x+256]
        if np.isfinite(patch).all(axis=0).mean() >= (1 if clear else .7):
            return inputs(patch,device)
    raise ValueError(f'有効な海域が見つかりません: {path}')


def pretrain(a,files):
    model = FlowAutoencoder().to(a.device)
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    path = a.output/'encoder.pth'
    history = []
    if path.exists():
        state = torch.load(path,map_location=a.device,weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        history = state['history']
    paths = sum(files.values(),[])
    for epoch in range(len(history),a.ae_epochs):
        rng = np.random.default_rng(42+epoch)
        order = rng.permutation(len(paths))
        total = 0.
        for i in range(0,len(paths),8):
            pairs = [crop(paths[j],rng,a.device) for j in order[i:i+8]]
            x,m = [torch.cat(v) for v in zip(*pairs)]
            # 復号の先頭は入力の6画素目。256角では末尾の2画素は符号化されない。
            prediction = model(x)
            target = x[:,:,6:-8,6:-8]
            m = m[:,:,6:-8,6:-8]
            loss = ((prediction-target).abs()*m).sum()/(3*m.sum())
            if not torch.isfinite(loss):
                raise ValueError('CNN損失が非有限です')
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(pairs)
        history.append(total/len(paths))
        checkpoint(path,model=model.state_dict(),optimizer=opt.state_dict(),history=history)
        write_json(a.output/'encoder_loss.json',history)
        print(f'CNN {epoch+1}/{a.ae_epochs} L1={history[-1]:.6f}',flush=True)
    return model.encoder.eval().requires_grad_(False)


@torch.no_grad()
def maps(a,files,encoder,lat,lon):
    for k,paths in files.items():
        dest = a.output/f'{k}.npz'
        if dest.exists():
            continue
        shape = (encoded_size(len(lat)),encoded_size(len(lon)))
        n = np.zeros(shape,np.int32)
        mean = np.zeros((8,*shape),float)
        m2 = np.zeros_like(mean)
        for i,path in enumerate(paths,1):
            x,m = inputs(np.load(path),a.device)
            z = encoder(x)[0].cpu().numpy()
            ok = valid_cells(m)[0,0].cpu().numpy().astype(bool)
            if not np.isfinite(z).all():
                raise ValueError(f'特徴量が非有限です: {path}')
            n += ok
            diff = (z-mean)*ok
            mean += diff/np.maximum(n,1)
            m2 += diff*(z-mean)
            if i%50==0:
                print(f'特徴集計 {k} {i}/{len(paths)}',flush=True)
        save(dest,mean=mean.astype('f'),std=np.sqrt(np.maximum(m2,0)/np.maximum(n,1)).astype('f'),
             count=n,lat=lat[3:3+4*shape[0]].reshape(-1,4).mean(1),lon=lon[3:3+4*shape[1]].reshape(-1,4).mean(1))
