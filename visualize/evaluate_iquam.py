# 役割: ブイ対応点で基準SST・復元SSTの月別誤差を計算し、ランダムな処理画像を保存する。
"""本学習の最終重みを使う独立期間の点評価。全域画像の復元ではない。"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from src.models.generator import build_anomaly_generator
from src.models.temporal_baseline import temporal_mean_nearest
from src.utils.checkpoint import load_generator_state
from src.utils.config import load_config
from src.utils.normalization import anomaly_to_sst_scale


def metrics(errors):
    """各ブイ観測を1件として集計する。RMSEはMSEの平方根。"""
    errors = np.asarray(errors, dtype=np.float64)
    if not len(errors):
        return dict(n=0, mse=None, rmse=None, bias=None)
    if not np.isfinite(errors).all():
        raise ValueError('非有限の誤差を検出しました')
    mse = float(np.mean(errors ** 2))
    return dict(n=len(errors), mse=mse, rmse=float(np.sqrt(mse)), bias=float(errors.mean()))


def summarize(records, months):
    """月別・全観測・月等重みの平均を分け、欠測月をゼロ扱いしない。"""
    result = []
    for subset in ('cloud', 'observed', 'all'):
        chosen = [r for r in records if subset == 'all' or r['subset'] == subset]
        for method in ('baseline', 'model'):
            monthly = []
            for month in months + ['overall']:
                rows = chosen if month == 'overall' else [r for r in chosen if r['buoy_time'][:7] == month]
                m = metrics([r[method + '_c'] - float(r['sst_celsius']) for r in rows])
                result.append(dict(subset=subset, method=method, period=month, **m))
                if month != 'overall' and m['n']:
                    monthly.append(m)
            result.append(dict(subset=subset, method=method, period='equal_month_mean',
                               n=sum(m['n'] for m in monthly), months_with_data=len(monthly),
                               **{k: float(np.mean([m[k] for m in monthly])) if monthly else None
                                  for k in ('mse', 'rmse', 'bias')}))
    return result


def preview(output, number, volume, baseline, anomaly, pred, row, times):
    """画像は水温単位で保存し、ブイの真値は点としてのみ表示する。"""
    import matplotlib.pyplot as plt
    valid = np.isfinite(volume)
    count = valid.sum(0)
    mean = np.divide(np.nansum(volume, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
    y = int(row['row']) - int(row['patch_row']); x = int(row['column']) - int(row['patch_column'])
    cmap = plt.get_cmap('turbo').copy(); cmap.set_bad('lightgray')
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), constrained_layout=True)
    fields = [volume[-1], mean, baseline, anomaly, pred]
    names = ['Observed target', 'Nine-frame mean (before fill)', 'Mean + nearest', 'Predicted anomaly', 'Reconstructed SST']
    for i, (ax, field, name) in enumerate(zip(axes, fields, names)):
        im = ax.imshow(field, cmap='coolwarm' if i == 3 else cmap, vmin=-5 if i == 3 else 0, vmax=5 if i == 3 else 35)
        ax.scatter([x], [y], marker='+', c='black'); ax.set_title(name)
        fig.colorbar(im, ax=ax, label='deg C', shrink=.75)
    fig.suptitle(f"{row['satellite_time']} | buoy={float(row['sst_celsius']):.3f} C | {row['subset']} | point reference only")
    fig.savefig(output / f'preview_{number:03d}.png', dpi=130); plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), constrained_layout=True)
    for ax, field, stamp in zip(axes.flat, volume, times):
        im = ax.imshow(field, cmap=cmap, vmin=0, vmax=35); ax.set_title(stamp.isoformat())
    fig.colorbar(im, ax=axes.ravel().tolist(), label='deg C', shrink=.5)
    fig.savefig(output / f'input_{number:03d}.png', dpi=120); plt.close(fig)
    np.savez_compressed(output / f'preview_{number:03d}.npz', input_sst=volume,
                        mean_before_fill=mean, baseline=baseline, anomaly=anomaly, reconstructed=pred)
    (output / f'preview_{number:03d}.json').write_text(json.dumps(row, ensure_ascii=False, indent=2))


def run(a):
    started = time.perf_counter()
    config = load_config(a.run_dir / 'config.yaml'); data = config['data']
    if data.get('baseline_method') != 'temporal_mean_nearest' or data.get('baseline_scope') != 'patch':
        raise ValueError('9時刻平均＋最近傍補間のパッチモデル専用です')
    if a.batch_size < 1 or a.preview_count < 0 or (a.max_patches is not None and a.max_patches < 1):
        raise ValueError('件数指定が不正です')
    from src.datasets.period_split import select_period
    select_period([], config, 'evaluation')  # 学習と評価の重複も検査する。
    period = config['experiment']['periods']['evaluation']
    start = datetime.fromisoformat(period['start']); end = datetime.fromisoformat(period['end']) + timedelta(days=1)
    months = []; cursor = start.replace(day=1)
    while cursor < end:
        months.append(cursor.strftime('%Y-%m')); cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
    report = json.loads((a.matchups / 'summary.json').read_text())
    if report['status'] != 'complete' or Path(report['satellite_root']).resolve() != a.data_root.resolve():
        raise ValueError('対応表が未完了、または衛星データ保存先が不一致です')
    manifest = json.loads((a.data_root / 'dataset.json').read_text())
    if json.loads((a.data_root / 'run.json').read_text())['status'] != 'complete':
        raise ValueError('前処理が未完了です')
    lookup = {datetime.fromisoformat(r['time'].replace('Z', '')): r['path'] for r in manifest['himawari_frames']}
    size = int(data['patch_size']); steps = int(data['time_steps']); interval = int(data['time_interval_hours'])
    if steps != 9 or any(manifest['settings'][k] != data[k] for k in ('patch_size', 'time_steps', 'time_interval_hours', 'min_temp', 'max_temp')):
        raise ValueError('学習設定と前処理設定が不一致です')
    checkpoint = a.run_dir / 'checkpoints/anomaly/latest.pth'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved.get('epoch') != config['training']['epochs'] or saved.get('config', {}).get('data') != data or saved.get('config', {}).get('experiment') != config['experiment']:
        raise ValueError('最終重みと学習設定が一致しません')
    device = torch.device(a.device)
    model = build_anomaly_generator(config, load_flow_weights=False).to(device)
    load_generator_state(model, saved); model.eval()
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError('空の出力先を指定してください')
    a.output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list); excluded = Counter()
    with (a.matchups / 'matches.csv').open() as f:
        for row in csv.DictReader(f):
            t = datetime.fromisoformat(row['satellite_time']); bt = datetime.fromisoformat(row['buoy_time'])
            if not start <= bt < end or not start <= t - timedelta(days=29) < end or t >= end:
                excluded['outside_strict_period'] += 1; continue
            needed = [t - timedelta(hours=interval*k) for k in range(steps)] + [t - timedelta(days=k) for k in range(30)]
            if not all(v in lookup for v in needed):
                excluded['missing_history'] += 1; continue
            if row['frame_path'] != lookup[t]:
                raise ValueError('対応表と衛星索引が不一致です')
            row['subset'] = 'cloud' if int(row['cloud_missing']) else 'observed'
            groups[(t, int(row['patch_row']), int(row['patch_column']))].append(row)
    keys = sorted(groups)
    if a.max_patches is not None: keys = keys[:a.max_patches]
    # 評価できたパッチから固定乱数のリザーバ抽出を行い、誤差で選別しない。
    rng = np.random.default_rng(a.seed)
    previews = []; eligible_patches = 0
    state = dict(status='running', checkpoint=str(checkpoint.resolve()), epoch=saved['epoch'],
                 period=period, matching=report, seed=a.seed, partial=a.max_patches is not None,
                 candidate_patches=len(groups), requested_patches=len(keys),
                 units={'mse': 'degC^2', 'rmse': 'degC'},
                 note='各観測を等重み。自然雲位置が主評価。深度不明・測定差を含む。月はブイ観測時刻で分類。30日履歴を評価期間内に限定。陸を含むパッチは除外。')
    def save_state():
        (a.output / 'summary.json').write_text(json.dumps(state, ensure_ascii=False, indent=2))
    save_state(); records = []
    @lru_cache(maxsize=12)
    def field(path, name):
        return np.load(a.data_root / path / (name + '.npy'), mmap_mode='r', allow_pickle=False)
    factor = (data['max_temp'] - data['min_temp']) / 2
    with (a.output / 'predictions.csv').open('w', newline='') as handle, torch.inference_mode():
        writer = None
        for offset in range(0, len(keys), a.batch_size):
            batch = []; info = []
            for index in range(offset, min(offset+a.batch_size, len(keys))):
                t, y, x = keys[index]; rows = groups[keys[index]]
                times = [t-timedelta(hours=interval*k) for k in reversed(range(steps))]
                target = lookup[t]; crop = (slice(y,y+size), slice(x,x+size))
                ocean = field(target, 'valid_mask')[crop].astype(bool) | field(target, 'cloud_mask')[crop].astype(bool)
                if ocean.shape != (size,size) or not ocean.all():
                    excluded['land_or_unknown_patch'] += len(rows); continue
                volume = np.stack([np.array(field(lookup[v], 'sst')[crop], copy=True) for v in times])
                if not np.isfinite(volume).any():
                    excluded['empty_volume'] += len(rows); continue
                batch.append(volume); info.append((index, rows, times))
            if not batch: continue
            values = np.stack(batch); valid = np.isfinite(values)
            sst = torch.from_numpy(np.where(valid, (values-data['min_temp'])/factor-1, 0).astype('float32'))[:,None].to(device)
            mask = torch.from_numpy(valid.astype('float32'))[:,None].to(device)
            base = temporal_mean_nearest(sst, mask)['baseline']
            ano = model(sst, mask, base.unsqueeze(2))
            pred = base + ano * anomaly_to_sst_scale(data)
            base_c = (base[:,0].cpu().numpy()+1)*factor + data['min_temp']
            pred_c = (pred[:,0].cpu().numpy()+1)*factor + data['min_temp']
            ano_c = ano[:,0].cpu().numpy()*data['anomaly_range']
            if not np.isfinite(pred_c).all() or not np.isfinite(base_c).all(): raise ValueError('推論に非有限値があります')
            for b, (index, rows, times) in enumerate(info):
                for original in rows:
                    row = dict(original); yy = int(row['row'])-int(row['patch_row']); xx = int(row['column'])-int(row['patch_column'])
                    if not 0 <= yy < size or not 0 <= xx < size: raise ValueError('ブイ位置がパッチ外です')
                    row.update(baseline_c=float(base_c[b,yy,xx]), model_c=float(pred_c[b,yy,xx]))
                    for name in ('baseline','model'):
                        row[name+'_error_c'] = row[name+'_c']-float(row['sst_celsius'])
                    if writer is None: writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); records.append(row)
                eligible_patches += 1
                slot = len(previews) if len(previews) < a.preview_count else int(rng.integers(eligible_patches))
                if slot < a.preview_count:
                    item = (index, values[b].copy(), base_c[b].copy(), ano_c[b].copy(), pred_c[b].copy(), dict(records[-1]), times)
                    if slot == len(previews): previews.append(item)
                    else: previews[slot] = item
            handle.flush()
            if offset == 0 or offset // a.batch_size % 20 == 0:
                print(f'推論 {min(offset+a.batch_size,len(keys))}/{len(keys)} パッチ、評価観測={len(records):,}', flush=True)
    if not records: raise ValueError('評価可能な観測がありません。除外条件を確認してください')
    for item in previews:
        preview(a.output, *item)
    results = summarize(records, months)
    with (a.output / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['subset','method','period','n','months_with_data','mse','rmse','bias'])
        writer.writeheader(); writer.writerows(results)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12,8), constrained_layout=True)
    for i, subset in enumerate(('cloud','observed')):
        for j, metric in enumerate(('mse','rmse')):
            for method in ('baseline','model'):
                rows = [r for r in results if r['subset']==subset and r['method']==method and r['period'] in months]
                axes[i,j].plot(months, [r[metric] if r[metric] is not None else np.nan for r in rows], 'o-', label=method)
            axes[i,j].set_title(subset+' / '+metric.upper()); axes[i,j].set_ylabel('deg C squared' if metric=='mse' else 'deg C')
            axes[i,j].tick_params(axis='x', rotation=45); axes[i,j].legend(); axes[i,j].grid(alpha=.3)
    fig.savefig(a.output / 'monthly_metrics.png', dpi=150); plt.close(fig)
    state.update(status='complete', evaluated_observations=len(records), evaluated_patches=eligible_patches,
                 preview_patches=[item[0] for item in previews], excluded=dict(excluded), metrics=results,
                 elapsed_seconds=time.perf_counter()-started)
    save_state(); print(f'評価完了: {a.output}', flush=True)


def main():
    import matplotlib
    matplotlib.use('Agg')
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir','data-root','matchups','output'): p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--device', default='cuda'); p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--preview-count', type=int, default=12); p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--max-patches', type=int, help='動作確認専用。全評価では指定しない')
    run(p.parse_args())


if __name__ == '__main__': main()
