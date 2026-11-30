# 役割: 雲のないJCOPE画像の既知の移動を使い、RAFTの向きと誤差を確認する。
"""同一画像と人工的な平行移動の診断。実際の海流の精度評価ではない。"""
import argparse
import json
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
    error = np.linalg.norm(predicted-truth, axis=0)
    e = error[mask]
    stats = dict(pixels=int(mask.sum()), epe_mean_px=float(e.mean()),
                 epe_median_px=float(np.median(e)), epe_p95_px=float(np.percentile(e, 95)),
                 epe_max_px=float(e.max()),
                 predicted_dx_mean_px=float(predicted[0, mask].mean()),
                 predicted_dy_mean_px=float(predicted[1, mask].mean()),
                 within_1px_fraction=float((e <= 1).mean()))
    return stats, np.where(mask, error, np.nan)


def plot_results(source, cases, path, vmin, vmax):
    """水温、推定ベクトル、正解に対する誤差と評価領域を並べて保存する。"""
    fig, axes = plt.subplots(len(cases), 4, figsize=(16, 8), squeeze=False, constrained_layout=True)
    yy, xx = np.indices(source.shape)
    for row, case in enumerate(cases):
        dst, flow, mask, error = (case[k] for k in ('destination', 'flow', 'mask', 'error'))
        for col, field in enumerate((source, dst)):
            im = axes[row,col].imshow(field, cmap='turbo', vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=axes[row,col], label='deg C')
        axes[row,0].set_title(case['name'] + ': source SST')
        axes[row,1].set_title(f"Destination: dx={case['dx']}, dy={case['dy']} px")
        ax = axes[row,2]
        ax.imshow(mask, cmap='gray', vmin=0, vmax=1)
        pick = mask & (xx % 16 == 0) & (yy % 16 == 0)
        ax.quiver(xx[pick], yy[pick], flow[0,pick], flow[1,pick], color='red',
                  angles='xy', scale_units='xy', scale=1)
        ax.set_title('Predicted flow (arrows: actual pixels)')
        im = axes[row,3].imshow(error, cmap='magma', vmin=0)
        fig.colorbar(im, ax=axes[row,3], label='Endpoint error (px)')
        axes[row,3].set_title(f"Mean EPE: {case['statistics']['epe_mean_px']:.3f} px")
        for ax in axes[row]:
            ax.set_xlabel('Column'); ax.set_ylabel('Row')
    fig.suptitle('Frozen FlyingChairs RAFT: known translation on cloud-free JCOPE SST\n'
                 'White mask = fixed evaluation area; this is not ocean-current validation')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args):
    """整列済みJCOPEの1時刻を読み、学習せず2種類の既知移動を診断する。"""
    if not np.isfinite([args.vmin, args.vmax]).all() or args.vmax <= args.vmin:
        raise ValueError('水温の正規化範囲が不正です')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('出力先は空のフォルダを指定してください')
    manifest = json.loads((args.input/'simulation.json').read_text())
    if manifest.get('units') != 'degC':
        raise ValueError('入力は℃単位の整列済みJCOPEが必要です')
    rows = manifest['frames']
    if args.frame_index < 0 or args.frame_index >= len(rows):
        raise ValueError('フレーム番号が範囲外です')
    row = rows[args.frame_index]
    field = np.load(args.input/row['path']/'sst.npy', mmap_mode='r', allow_pickle=False)
    source, origin = select_patch(field, origin=args.origin)
    # 2画像に共通の固定範囲を使用する。画像ごとの正規化は行わない。
    settings = flow_settings(dict(checkpoint=args.checkpoint, iterations=args.iterations))
    model = create_raft(settings).to(args.device).eval().requires_grad_(False)
    def tensor(image):
        normalized = np.clip((image-args.vmin)/(args.vmax-args.vmin), 0, 1)*255
        return torch.from_numpy(normalized.copy())[None,None].repeat(1,3,1,1).to(args.device)
    cases = []
    for name, dx, dy in [('identity', 0, 0), ('translation', args.dx, args.dy)]:
        print(f'{name}: RAFT開始 / 原点={origin}, dx={dx}, dy={dy}', flush=True)
        destination, truth, mask = translated_pair(source, dx, dy, args.margin)
        with torch.no_grad(), torch.autocast(device_type=torch.device(args.device).type, enabled=False):
            _, result = model(tensor(source), tensor(destination), iters=args.iterations, test_mode=True)
        flow = result[0].cpu().numpy()
        stats, error = score_flow(flow, truth, mask)
        cases.append(dict(name=name, dx=dx, dy=dy, destination=destination, flow=flow,
                          truth=truth, mask=mask, error=error, statistics=stats))
        print(f'{name}: 平均端点誤差={stats["epe_mean_px"]:.4f}px', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = dict(source_sst=source)
    for case in cases:
        for key in ('destination', 'flow', 'truth', 'mask', 'error'):
            arrays[case['name']+'_'+key] = case[key]
    np.savez_compressed(args.output/'raft_jcope_check.npz', **arrays)
    report = dict(source_root=str(args.input.resolve()), frame=row, origin=list(origin),
                  patch_shape=list(source.shape), source_std_c=float(source.std()),
                  normalization_range_c=[args.vmin,args.vmax],
                  clipped_fraction=float(((source<args.vmin)|(source>args.vmax)).mean()),
                  checkpoint=str(checkpoint_path(settings)), weights_sha256=CHAIRS_SHA256,
                  iterations=args.iterations, margin=args.margin, device=args.device,
                  note='生のSSTでの既知移動診断。偏差入力・実時系列・海流の精度を保証しない。',
                  cases=[{k:c[k] for k in ('name','dx','dy','statistics')} for c in cases])
    (args.output/'statistics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    plot_results(source, cases, args.output/'raft_jcope_check.png', args.vmin, args.vmax)
    print(f'保存完了: {args.output.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='simulation.jsonを含む整列済みJCOPEフォルダ')
    parser.add_argument('--output', type=Path, required=True)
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
