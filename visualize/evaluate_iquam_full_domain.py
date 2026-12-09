"""日本周辺を時刻ごとに全域復元し、対応するiQuam観測点で評価する。"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from src.datasets.period_split import select_period
from src.infer.full_domain import predict_full
from src.models.generator import build_anomaly_generator
from src.models.temporal_baseline import temporal_mean_nearest
from src.preprocessing.full_domain_input import load_full_frames
from src.utils.checkpoint import load_generator_state
from src.utils.config import load_config
from src.utils.normalization import anomaly_to_sst_scale
from visualize.evaluate_iquam import summarize


def reconstruct(model, sst, mask, ocean, data, device):
    """海域全体で平均・補間した後、生成器を1回通す。"""
    diag = temporal_mean_nearest(sst, mask, ocean)
    baseline = diag['baseline']
    anomaly = predict_full(model, sst.to(device), mask.to(device), baseline.to(device)).cpu()
    ocean = ocean[0, 0].numpy()
    scale = (data['max_temp'] - data['min_temp']) / 2

    def celsius(tensor):
        return (tensor.cpu().numpy() + 1) * scale + data['min_temp']

    target = np.where(mask[0, 0, -1].numpy() > 0, celsius(sst[0, 0, -1]), np.nan)
    count = diag['observation_count'][0, 0].numpy()
    return dict(
        observed_sst=target,
        mean_before_fill=np.where(count > 0, celsius(baseline[0, 0]), np.nan),
        baseline_sst=np.where(ocean, celsius(baseline[0, 0]), np.nan),
        anomaly_c=np.where(ocean, anomaly[0, 0].numpy() * data['anomaly_range'], np.nan),
        reconstructed_sst=np.where(ocean, celsius((baseline + anomaly * anomaly_to_sst_scale(data))[0, 0]), np.nan),
        ocean_mask=ocean,
    )


def save_preview(output, stamp, arrays, lat, lon, rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 5, figsize=(21, 5), constrained_layout=True)
    fields = ('observed_sst', 'mean_before_fill', 'baseline_sst', 'anomaly_c', 'reconstructed_sst')
    titles = ('Observed SST', 'Nine-frame mean', 'Mean + nearest', 'Predicted anomaly', 'Reconstructed SST')
    for ax, name, title in zip(axes, fields, titles):
        anomaly = name == 'anomaly_c'
        ax.set_facecolor('lightgray')
        field = arrays[name] if lat[0] < lat[-1] else arrays[name][::-1]
        dx = (lon[1] - lon[0]) / 2
        dy = abs(lat[1] - lat[0]) / 2
        im = ax.imshow(field, origin='lower', extent=(lon[0]-dx, lon[-1]+dx, min(lat)-dy, max(lat)+dy),
                       cmap='coolwarm' if anomaly else 'turbo', vmin=-5 if anomaly else 0, vmax=5 if anomaly else 35)
        for subset, color in (('cloud', 'black'), ('observed', 'white')):
            points = [r for r in rows if r['subset'] == subset]
            ax.scatter([float(r['grid_longitude']) for r in points], [float(r['grid_latitude']) for r in points],
                       c=color, s=8, marker='+')
        ax.set_title(title)
        ax.set_xlabel('Longitude (°E)')
        fig.colorbar(im, ax=ax, label='°C', shrink=.55)
    axes[0].set_ylabel('Latitude (°N)')
    fig.suptitle(f'{stamp} UTC | buoy matchup: black = cloud, white = observed')
    fig.savefig(output, dpi=150)
    plt.close(fig)


def run(args):
    cfg = load_config(args.run_dir / 'config.yaml')
    data = cfg['data']
    if data.get('baseline_method') != 'temporal_mean_nearest' or int(data['time_steps']) != 9:
        raise ValueError('9時刻平均＋最近傍補間のモデルが必要です')
    select_period([], cfg, 'evaluation')
    period = cfg['experiment']['periods']['evaluation']
    start = datetime.fromisoformat(period['start'])
    end = datetime.fromisoformat(period['end']) + timedelta(days=1)
    root = args.data_root
    report = json.loads((args.matchups / 'summary.json').read_text())
    if report['status'] != 'complete' or Path(report['satellite_root']).resolve() != root.resolve():
        raise ValueError('対応表の状態またはデータ保存先が不一致です')
    if json.loads((root / 'run.json').read_text())['status'] != 'complete':
        raise ValueError('ひまわりの前処理が未完了です')
    manifest = json.loads((root / 'dataset.json').read_text())
    settings = manifest['settings']
    for key in ('min_temp', 'max_temp', 'time_steps', 'time_interval_hours'):
        if settings[key] != data[key]:
            raise ValueError(f'前処理と学習の設定が異なります: {key}')
    lat = np.load(root / 'lat.npy', allow_pickle=False)
    lon = np.load(root / 'lon.npy', allow_pickle=False)
    if lat.shape != (1650,) or lon.shape != (1650,):
        raise ValueError('1650×1650の前処理済み日本周辺格子が必要です')
    frame_rows = manifest['himawari_frames']
    lookup = {datetime.fromisoformat(r['time'].removesuffix('Z')): r['path'] for r in frame_rows}
    if len(lookup) != len(frame_rows):
        raise ValueError('同一時刻の衛星フレームが重複しています')
    offsets = [timedelta(hours=data['time_interval_hours'] * k) for k in reversed(range(9))]
    excluded = Counter()
    groups = defaultdict(list)
    with (args.matchups / 'matches.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            stamp = datetime.fromisoformat(row['satellite_time'])
            buoy_time = datetime.fromisoformat(row['buoy_time'])
            # 先行評価と同じ期間条件を適用する。モデルに渡すのは9時刻のみ。
            if not (start <= buoy_time < end and start <= stamp - timedelta(days=29) and stamp < end):
                excluded['outside_strict_period'] += 1
                continue
            if any(stamp - delta not in lookup for delta in offsets) or any(
                stamp - timedelta(days=k) not in lookup for k in range(30)
            ):
                excluded['missing_history'] += 1
                continue
            if row['frame_path'] != lookup[stamp]:
                raise ValueError('対応表と衛星フレーム索引が不一致です')
            groups[stamp].append(row)

    checkpoint = args.run_dir / 'checkpoints/anomaly/latest.pth'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved.get('epoch') != cfg['training']['epochs'] or saved.get('config', {}).get('data') != data or saved.get('config', {}).get('experiment') != cfg['experiment']:
        raise ValueError('最終エポックの重みと設定が不一致です')
    device = torch.device(args.device)
    model = build_anomaly_generator(cfg, load_flow_weights=False)
    if getattr(model, 'flow_features', None) is not None:
        raise ValueError('この評価はRAFTなしの生成器を対象としています')
    load_generator_state(model, saved)
    model.to(device).eval()

    stamps = sorted(groups)
    if args.max_times is not None:
        stamps = stamps[:args.max_times]
    if not stamps:
        raise ValueError('評価可能な時刻がありません')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('空の出力先を指定してください')
    rng = np.random.default_rng(args.seed)
    previews = set(rng.choice(len(stamps), min(len(stamps), args.preview_count), replace=False).tolist())
    state = dict(status='running', period=period, checkpoint=str(checkpoint.resolve()), epoch=saved['epoch'],
                 scope='full_domain', shape=[1650, 1650], partial=args.max_times is not None,
                 checkpoint_baseline_scope=data.get('baseline_scope'), candidate_times=len(groups),
                 requested_times=len(stamps), seed=args.seed, preview_times=[stamps[i].isoformat() for i in sorted(previews)],
                 units={'mse': 'degC^2', 'rmse': 'degC', 'bias': 'degC'})
    (output / 'summary.json').write_text(json.dumps(state, indent=2))
    records = []
    with (output / 'predictions.csv').open('w', newline='') as handle, torch.inference_mode():
        writer = None
        for index, stamp in enumerate(stamps):
            paths = [lookup[stamp - delta] for delta in offsets]
            sst, mask, ocean = load_full_frames(root, paths, data)
            if sst.shape[-2:] != (1650, 1650):
                raise ValueError('フレームの形状が日本周辺格子と一致しません')
            fields = reconstruct(model, sst, mask, ocean, data, device)
            rows = []
            for source in groups[stamp]:
                y, x = int(source['row']), int(source['column'])
                if not (0 <= y < len(lat) and 0 <= x < len(lon)):
                    raise ValueError('ブイ対応格子が画像範囲外です')
                if not fields['ocean_mask'][y, x]:
                    excluded['not_ocean'] += 1
                    continue
                ref = float(source['sst_celsius'])
                base = float(fields['baseline_sst'][y, x])
                pred = float(fields['reconstructed_sst'][y, x])
                if not np.isfinite([ref, base, pred]).all():
                    raise ValueError(f'評価値が非有限です: {stamp}, ({y}, {x})')
                row = {k: v for k, v in source.items() if k not in ('patch_row', 'patch_column')}
                row.update(subset='cloud' if int(source['cloud_missing']) else 'observed',
                           baseline_c=base, model_c=pred, baseline_error_c=base-ref, model_error_c=pred-ref)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
            records.extend(rows)
            label = stamp.strftime('%Y%m%dT%H%M%S')
            if args.save_all or index in previews:
                np.savez_compressed(output / f'{label}.npz', **fields, lat=lat, lon=lon)
            if index in previews:
                save_preview(output / f'{label}.png', stamp.isoformat(), fields, lat, lon, rows)
            if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(stamps):
                print(f'全域復元 {index+1}/{len(stamps)} 時刻、評価観測 {len(records):,}件', flush=True)
    if not records:
        raise ValueError('評価可能なブイ観測がありません')
    months = []
    cursor = start.replace(day=1)
    while cursor < end:
        months.append(cursor.strftime('%Y-%m'))
        cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
    metrics = summarize(records, months)
    with (output / 'metrics.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['subset', 'method', 'period', 'n', 'months_with_data', 'mse', 'rmse', 'bias'])
        writer.writeheader()
        writer.writerows(metrics)
    state.update(status='complete', reconstructed_times=len(stamps), evaluated_observations=len(records),
                 excluded=dict(excluded), metrics=metrics)
    (output / 'summary.json').write_text(json.dumps(state, indent=2))
    print(f'評価完了: {output}', flush=True)


def main():
    import matplotlib
    matplotlib.use('Agg')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run-dir', 'data-root', 'matchups', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--preview-count', type=int, default=12)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--max-times', type=int, help='動作確認用の時刻数上限')
    parser.add_argument('--save-all', action='store_true', help='全時刻の全域配列をNPZで保存する')
    args = parser.parse_args()
    if args.preview_count < 0 or (args.max_times is not None and args.max_times < 1):
        parser.error('時刻数の指定が不正です')
    run(args)


if __name__ == '__main__':
    main()
