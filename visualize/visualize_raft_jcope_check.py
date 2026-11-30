# 役割: JCOPEの既知移動・実時間差を雲あり／なしで比較し、RAFTの挙動を診断する。
"""既知移動の誤差と実時間差の整合性を比較する。実際の海流の精度評価ではない。"""
import argparse
import json
from datetime import datetime, timedelta, timezone
from scipy.ndimage import map_coordinates
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.raft_features import create_raft, flow_settings, checkpoint_path, CHAIRS_SHA256
from src.preprocessing.common import window_sum


def select_patch(field, size=256, origin=None):
    """欠損のない海上パッチを選ぶ。自動選択では中央に最も近い適格位置を使用する。"""
    if field.ndim != 2 or min(field.shape) < size:
        raise ValueError('入力はパッチ以上の大きさの2次元水温配列が必要です')
    if origin is None:
        ys, xs = np.nonzero(window_sum(np.isfinite(field), size) == size * size)
        if not len(ys):
            raise ValueError('完全に有効な256パッチがありません。別のフレームを選んでください')
        index = np.argmin((ys - (field.shape[0]-size)/2)**2 + (xs - (field.shape[1]-size)/2)**2)
        origin = (int(ys[index]), int(xs[index]))
    y, x = origin
    if y < 0 or x < 0 or y+size > field.shape[0] or x+size > field.shape[1]:
        raise ValueError('指定位置が画像範囲外です')
    patch = np.array(field[y:y+size, x:x+size], dtype=np.float32)
    if not np.isfinite(patch).all():
        raise ValueError('指定パッチに陸域または欠損があります')
    return patch, (y, x)


def translated_pair(source, dx, dy, margin):
    """折り返しなしで移動画像を作る。評価域は正解の移動量だけから決める。"""
    h, w = source.shape
    if margin < 0 or abs(dx)+2*margin >= w or abs(dy)+2*margin >= h:
        raise ValueError('移動量または余白が大きすぎて評価画素が残りません')
    destination = np.full_like(source, source.mean())
    sy, sx = max(0, -dy), max(0, -dx)
    ey, ex = min(h, h-dy), min(w, w-dx)
    destination[sy+dy:ey+dy, sx+dx:ex+dx] = source[sy:ey, sx:ex]
    yy, xx = np.indices(source.shape)
    mask = ((xx >= margin) & (xx < w-margin) & (yy >= margin) & (yy < h-margin)
            & (xx+dx >= margin) & (xx+dx < w-margin)
            & (yy+dy >= margin) & (yy+dy < h-margin))
    truth = np.empty((2, h, w), dtype=np.float32)
    truth[0], truth[1] = dx, dy
    return destination, truth, mask


def score_flow(predicted, truth, mask):
    """正解が既知の領域で画素単位の端点誤差を集計する。非有限値は隠さず失敗扱い。"""
    if not np.isfinite(predicted[:, mask]).all():
        raise ValueError('評価領域内のRAFT出力に非有限値があります')
    if not mask.any():
        return dict(pixels=0, epe_mean_px=None), np.full(mask.shape, np.nan)
    error = np.linalg.norm(predicted-truth, axis=0)
    e = error[mask]
    stats = dict(pixels=int(mask.sum()), epe_mean_px=float(e.mean()),
                 epe_median_px=float(np.median(e)), epe_p95_px=float(np.percentile(e, 95)),
                 epe_max_px=float(e.max()),
                 predicted_dx_mean_px=float(predicted[0, mask].mean()),
                 predicted_dy_mean_px=float(predicted[1, mask].mean()),
                 within_1px_fraction=float((e <= 1).mean()))
    return stats, np.where(mask, error, np.nan)


def sample_at(array, flow):
    """前向きフローの到達位置から第2画像を補間する。範囲外は欠損とする。"""
    yy, xx = np.indices(array.shape)
    return map_coordinates(np.asarray(array, dtype=float), [yy+flow[1], xx+flow[0]],
                           order=1, mode='constant', cval=np.nan)


def load_cloud_masks(path, seed):
    """保存済み観測マスクから異なる2枚を無作為選択する。1が観測、0が欠損。"""
    with np.load(path, allow_pickle=False) as data:
        masks = np.asarray(data['mask_volume'])
    original_shape = masks.shape
    # プレビューはバッチ次元を付けず[1,T,H,W]で保存する。
    # チャネル軸だけを外し、時刻軸や空間軸は並べ替えない。
    if masks.ndim == 5 and masks.shape[1] == 1:
        masks = masks[:, 0].reshape(-1, *masks.shape[-2:])
    elif masks.ndim == 4 and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim != 3 or masks.shape[1:] != (256,256):
        raise ValueError(f'mask_volumeの形状が未対応です: {original_shape}。'
                         '[B,1,T,256,256]、[1,T,256,256]、[T,256,256]が必要です')
    if not np.isin(masks, [0,1]).all():
        raise ValueError('観測マスクは0/1で指定してください')
    masks = masks.astype(bool)
    candidates = [i for i,m in enumerate(masks) if m.any() and not m.all()]
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    for i in candidates:
        for j in candidates:
            if i != j and not np.array_equal(masks[i], masks[j]):
                return masks[i], masks[j], [int(i),int(j)]
    raise ValueError('異なる部分欠損マスクが2枚必要です。全欠損・全有効は選択しません')


def parse_time(value):
    """表記差を吸収してUTC日時へ揃える。時刻の一致で6時間後を探す。"""
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def temporal_measure(source, destination, flow, backward, source_mask, dest_mask, interior):
    """同じ画素で補正前後の水温差と往復整合性を測る。正解フローの誤差ではない。"""
    warped = sample_at(destination, flow)
    support = sample_at(dest_mask.astype(float), flow)
    mask = interior & source_mask & dest_mask & (support >= 1-1e-6) & np.isfinite(warped)
    back = np.stack([sample_at(component, flow) for component in backward])
    mask &= np.isfinite(back).all(axis=0)
    residual = warped-source
    fb = np.linalg.norm(flow+back, axis=0)
    return mask, residual, fb


def summarize_temporal(source, destination, residual, fb, mask):
    """共通評価画素でのみ比較し、評価不能時はnullを保存する。"""
    if not mask.any():
        return dict(pixels=0, mae_before_c=None, mae_after_c=None, forward_backward_mean_px=None)
    return dict(pixels=int(mask.sum()), mae_before_c=float(np.abs(destination-source)[mask].mean()),
                mae_after_c=float(np.abs(residual)[mask].mean()),
                forward_backward_mean_px=float(fb[mask].mean()))


def plot_results(source, cases, path, vmin, vmax):
    """雲あり・なしの入力、移動ベクトル、評価値を並べる。"""
    fig, axes = plt.subplots(len(cases), 4, figsize=(16,4*len(cases)), constrained_layout=True)
    yy, xx = np.indices(source.shape)
    cmap = plt.get_cmap('turbo').copy(); cmap.set_bad('lightgray')
    for row, c in enumerate(cases):
        for col, (field, valid) in enumerate(((source,c['source_mask']), (c['destination'],c['dest_mask']))):
            im=axes[row,col].imshow(np.where(valid,field,np.nan),cmap=cmap,vmin=vmin,vmax=vmax)
            fig.colorbar(im,ax=axes[row,col],label='deg C')
        axes[row,0].set_title(c['name']+' / source')
        axes[row,1].set_title('Destination / gray = missing')
        axes[row,2].imshow(c['mask'],cmap='gray',vmin=0,vmax=1)
        pick=c['mask'] & (xx%16==0) & (yy%16==0)
        axes[row,2].quiver(xx[pick],yy[pick],c['flow'][0,pick],c['flow'][1,pick],
                           angles='xy',scale_units='xy',scale=1,color='red')
        axes[row,2].set_title(f"Evaluation area: {c['mask'].mean():.1%}")
        im=axes[row,3].imshow(c['error'],cmap='magma',vmin=0)
        fig.colorbar(im,ax=axes[row,3],label='Absolute residual (deg C)' if c['temporal'] else 'EPE (px)')
        axes[row,3].set_title('Warp residual (not flow accuracy)' if c['temporal'] else 'Known translation error')
    fig.suptitle('Frozen FlyingChairs RAFT / raw SST / diagnostic only')
    fig.savefig(path,dpi=140); plt.close(fig)


def run(args):
    """既知移動と実時間差を、それぞれ雲なし・雲ありの同一条件で比較する。"""
    if not np.isfinite([args.vmin,args.vmax,args.hours]).all() or args.vmax<=args.vmin or args.hours<=0:
        raise ValueError('正規化範囲または時間差が不正です')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('出力先は空のフォルダを指定してください')
    manifest=json.loads((args.input/'simulation.json').read_text())
    if manifest.get('units')!='degC': raise ValueError('℃の整列済みJCOPEが必要です')
    rows=manifest['frames']
    if not 0<=args.frame_index<len(rows): raise ValueError('フレーム番号が範囲外です')
    row=rows[args.frame_index]
    target=parse_time(row['time'])+timedelta(hours=args.hours)
    matches=[r for r in rows if parse_time(r['time'])==target]
    if len(matches)!=1: raise ValueError(f'{target}のフレームが一意に見つかりません')
    later=matches[0]
    field=np.load(args.input/row['path']/'sst.npy',mmap_mode='r',allow_pickle=False)
    second=np.load(args.input/later['path']/'sst.npy',mmap_mode='r',allow_pickle=False)
    if field.shape!=second.shape: raise ValueError('2時刻の格子形状が異なります')
    # 同じ地理的位置で、両時刻とも陸域・欠損を含まないパッチを使用する。
    _,origin=select_patch(np.where(np.isfinite(second),field,np.nan),origin=args.origin)
    source,_=select_patch(field,origin=origin)
    destination,_=select_patch(second,origin=origin)
    m0,m1,indices=load_cloud_masks(args.cloud_input,args.seed)
    settings=flow_settings(dict(checkpoint=args.checkpoint,iterations=args.iterations))
    model=create_raft(settings).to(args.device).eval().requires_grad_(False)
    def infer(first, last, valid0, valid1):
        def tensor(image,valid):
            normalized=np.clip((image-args.vmin)/(args.vmax-args.vmin),0,1)*255
            # 欠損は入力範囲の中央値。偏差入力のゼロ埋めに相当する中立値とする。
            normalized=np.where(valid,normalized,127.5).astype(np.float32)
            return torch.from_numpy(normalized)[None,None].repeat(1,3,1,1).to(args.device)
        with torch.no_grad(),torch.autocast(device_type=torch.device(args.device).type,enabled=False):
            _,result=model(tensor(first,valid0),tensor(last,valid1),iters=args.iterations,test_mode=True)
        result=result[0].cpu().numpy()
        if not np.isfinite(result).all(): raise ValueError('RAFT出力に非有限値があります')
        return result
    full=np.ones(source.shape,dtype=bool)
    shifted,truth,overlap=translated_pair(source,args.dx,args.dy,args.margin)
    _,_,interior=translated_pair(source,0,0,args.margin)
    common=overlap & m0 & (sample_at(m1.astype(float),truth)>=1-1e-6)
    cases=[]
    for name,dst,a,b,temporal,reference,mask in [
        ('identity',source,full,full,False,np.zeros_like(truth),interior),
        ('translation_clear',shifted,full,full,False,truth,common),
        ('translation_cloud',shifted,m0,m1,False,truth,common),
        ('temporal_clear',destination,full,full,True,None,interior),
        ('temporal_cloud',destination,m0,m1,True,None,interior)]:
        print(f'{name}: 推定開始',flush=True)
        flow=infer(source,dst,a,b)
        c=dict(name=name,destination=dst,source_mask=a,dest_mask=b,flow=flow,temporal=temporal,mask=mask)
        if temporal:
            backward=infer(dst,source,b,a)
            support,residual,fb=temporal_measure(source,dst,flow,backward,a,b,interior)
            c.update(mask=support,residual=residual,fb=fb,backward=backward)
        else:
            stats,error=score_flow(flow,reference,mask)
            c.update(statistics=stats,error=error,truth=reference)
            # 雲なし全域の値も残すが、雲ありとの比較は共通領域の値を使用する。
            if name=='translation_clear': c['all_clear_statistics']=score_flow(flow,reference,overlap)[0]
        cases.append(c)
    # 実時間差も両推定で評価可能な共通画素を使う。採用率を併記して選択偏りを明示する。
    shared=cases[-2]['mask'] & cases[-1]['mask']
    for c in cases[-2:]:
        c['individual_support_mask']=c['mask'].copy()
        c['mask']=shared
        c['statistics']=summarize_temporal(source,destination,c['residual'],c['fb'],shared)
        c['error']=np.where(shared,np.abs(c['residual']),np.nan)
    args.output.mkdir(parents=True,exist_ok=True)
    arrays={'source_sst':source}
    for c in cases:
        for k,v in c.items():
            if isinstance(v,np.ndarray): arrays[c['name']+'_'+k]=v
    np.savez_compressed(args.output/'raft_jcope_check.npz',**arrays)
    report=dict(source_root=str(args.input.resolve()),frame=row,later_frame=later,origin=list(origin),
                interval_hours=args.hours,seed=args.seed,cloud_input=str(args.cloud_input.resolve()),
                selected_mask_indices=indices,cloud_fractions=[float((~m0).mean()),float((~m1).mean())],
                normalization_range_c=[args.vmin,args.vmax],missing_input_rgb=127.5,
                clipped_fractions=[float(((f<args.vmin)|(f>args.vmax)).mean()) for f in (source,destination)],
                checkpoint=str(checkpoint_path(settings)),weights_sha256=CHAIRS_SHA256,
                iterations=args.iterations,margin=args.margin,translation_xy=[args.dx,args.dy],
                note='実時間差の水温残差・往復整合性は海流精度ではない。雲マスクは観測マスク由来で陸域等も含み得る。',
                cases=[dict(name=c['name'],statistics=c['statistics'],evaluation_fraction=float(c['mask'].mean()),
                            all_clear_statistics=c.get('all_clear_statistics')) for c in cases])
    (args.output/'statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    plot_results(source,cases,args.output/'raft_jcope_check.png',args.vmin,args.vmax)
    print(f'保存完了: {args.output.resolve()}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='simulation.jsonを含む整列済みJCOPEフォルダ')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cloud-input', type=Path, required=True, help='mask_volumeを含むひまわりのpreview_input.npz')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hours', type=float, default=6, help='実際のJCOPEの比較時間差')
    parser.add_argument('--frame-index', type=int, default=0)
    parser.add_argument('--origin', nargs=2, type=int, metavar=('ROW','COL'))
    parser.add_argument('--dx', type=int, default=4, help='右方向の移動画素数')
    parser.add_argument('--dy', type=int, default=2, help='画像の下方向の移動画素数')
    parser.add_argument('--margin', type=int, default=16, help='移動元・先とも評価から除外する端の幅')
    parser.add_argument('--vmin', type=float, default=0)
    parser.add_argument('--vmax', type=float, default=35)
    parser.add_argument('--checkpoint', default='weights/raft/raft-chairs.pth')
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
