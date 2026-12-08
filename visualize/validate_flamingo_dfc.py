# 役割: DAVISフラミンゴ動画で、RAFT＋公式DFC重みによるフロー補完と背景の輸送を確認する。
"""鳥の背後の正解は不明。Xuの完全な動画修復処理ではなく、接続の診断に使用する。"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from scipy.ndimage import binary_dilation

from src.models.raft_features import create_raft, flow_settings, CHAIRS_SHA256
from src.models.xu_flow_completion import XuFlowCompletion
from visualize.validate_jcope_dfc import flow_holes
from visualize.visualize_raft_jcope_check import sample_at


def transport_rgb(images, observed, forward, backward, target, radius=10, threshold=1.):
    """対象から前後に対応を辿り、観測された背景のみを平均する。欠損物体の色は使わない。"""
    h, w = observed.shape[-2:]
    total = np.zeros((h, w, 3), np.float64)
    count = np.zeros((h, w), np.int32)
    for direction in (-1, 1):
        displacement = np.zeros((2, h, w), np.float32)
        alive = np.ones((h, w), bool)
        current = target
        for _ in range(radius):
            source = current + direction
            if not 0 <= source < len(images):
                break
            pair = min(current, source)
            toward, reverse = (backward[pair], forward[pair]) if direction < 0 else (forward[pair], backward[pair])
            step = np.stack([sample_at(c, displacement) for c in toward])
            destination = displacement + step
            back = np.stack([sample_at(c, destination) for c in reverse])
            error = np.linalg.norm(step + back, axis=0)
            alive &= np.isfinite(destination).all(0) & np.isfinite(error) & (error <= threshold)
            displacement = destination
            support = sample_at(observed[source].astype(float), displacement) >= 1 - 1e-6
            clean = np.where(observed[source, ..., None], images[source], 0)
            rgb = np.stack([sample_at(clean[..., c], displacement) for c in range(3)], axis=-1)
            valid = alive & support & np.isfinite(rgb).all(-1)
            total += np.where(valid[..., None], rgb, 0)
            count += valid
            current = source
    result = np.full_like(total, 160)
    np.divide(total, count[..., None], out=result, where=count[..., None] > 0)
    result[observed[target]] = images[target][observed[target]]
    return np.clip(np.rint(result), 0, 255).astype(np.uint8), count


def panel(images, observed, raw, dfc, index):
    """同じ対象フレームを横並びにし、未復元は灰色で表示する。"""
    h, w = images.shape[1:3]
    canvas = Image.new('RGB', (w*4, h+34), 'white')
    fields = [images[index], np.where(observed[index, ..., None], images[index], 160), raw, dfc]
    names = ['Original (not background truth)', 'Masked input', 'RAFT transport', 'RAFT + DFC transport']
    draw = ImageDraw.Draw(canvas)
    for j, (field, name) in enumerate(zip(fields, names)):
        canvas.paste(Image.fromarray(field.astype(np.uint8)), (j*w, 34))
        draw.text((j*w+4, 5), f'{index:03d} | {name}', fill='black')
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/flamingo_source/DAVIS'))
    p.add_argument('--output', type=Path, default=Path('outputs/flamingo_dfc_001'))
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--radius', type=int, default=10)
    p.add_argument('--fb-threshold', type=float, default=1.)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError('空の出力先を指定してください')
    if a.height < 128 or a.height % 8 or a.radius < 1 or a.fb_threshold < 0:
        raise ValueError('高さは128以上の8の倍数、半径は正、閾値は非負にしてください')
    torch.set_num_threads(a.threads)
    started = time.perf_counter()
    paths = sorted((a.input/'JPEGImages/480p/flamingo').glob('*.jpg'))
    if len(paths) < 2:
        raise ValueError('DAVISのフラミンゴ画像がありません')
    images, holes = [], []
    for path in paths:
        rgb = np.asarray(Image.open(path).convert('RGB'))
        original_shape = rgb.shape[:2]
        size = (int(round(rgb.shape[1]*a.height/rgb.shape[0]/8))*8, a.height)
        images.append(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))
        # パレットをRGBに変換せず、DAVISの全前景ラベルを除去対象とする。
        mask = np.asarray(Image.open(a.input/'Annotations/480p/flamingo'/f'{path.stem}.png')) > 0
        mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
        holes.append(binary_dilation(mask, iterations=3))
    images, holes = np.stack(images), np.stack(holes)
    observed = ~holes
    a.output.mkdir(parents=True, exist_ok=True)
    raft = create_raft(flow_settings()).to(a.device).eval().requires_grad_(False)
    completion = XuFlowCompletion(['weights/dfc/resnet50_stage1.pth', 'weights/dfc/davis_stage2.pth'], a.device)
    raw, missing = [[], []], [[], []]
    for i in range(len(images)-1):
        for d, (s, t) in enumerate(((i, i+1), (i+1, i))):
            # RGBの欠損を中立値で埋める。元の鳥の画素をRAFTにも渡さない。
            tensors = [torch.from_numpy(np.where(observed[k, ..., None], images[k], 127.5).astype(np.float32).transpose(2, 0, 1).copy())[None].to(a.device) for k in (s, t)]
            with torch.no_grad():
                _, flow = raft(*tensors, iters=12, test_mode=True)
            flow = flow[0].cpu().numpy()
            if not np.isfinite(flow).all():
                raise ValueError('RAFT出力が非有限です')
            raw[d].append(flow)
            missing[d].append(flow_holes(flow, observed[s], observed[t], dilation=2))
        print(f'RAFT往復: {i+1}/{len(images)-1}', flush=True)
    raw, missing = [np.stack(x) for x in raw], [np.stack(x) for x in missing]
    np.savez_compressed(a.output/'raw_flows.npz', forward=raw[0], backward=raw[1], holes_forward=missing[0], holes_backward=missing[1])
    forward, backward, sizes = completion.complete(*raw, *missing)
    np.savez_compressed(a.output/'completed_flows.npz', forward=forward, backward=backward)
    reports, animation = [], []
    for i in range(len(images)):
        outputs, row = [], {'frame': paths[i].name, 'hidden_pixels': int(holes[i].sum())}
        for name, flows in [('raw', raw), ('dfc', (forward, backward))]:
            restored, count = transport_rgb(images, observed, *flows, i, a.radius, a.fb_threshold)
            row[name+'_filled_pixels'] = int(((count > 0) & holes[i]).sum())
            row[name+'_observed_unchanged'] = bool(np.array_equal(restored[observed[i]], images[i][observed[i]]))
            folder = a.output/name
            folder.mkdir(exist_ok=True)
            Image.fromarray(restored).save(folder/f'{i:05d}.png')
            outputs.append(restored)
        reports.append(row)
        if i % 4 == 0 or i == len(images)//2:
            view = panel(images, observed, *outputs, i)
            animation.append(view)
            if i == len(images)//2:
                view.save(a.output/'comparison.png')
        print(f'背景輸送: {i+1}/{len(images)}', flush=True)
    animation[0].save(a.output/'comparison.gif', save_all=True, append_images=animation[1:], duration=200, loop=0)
    total = sum(r['hidden_pixels'] for r in reports)
    report = dict(source='https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip',
                  frames=len(images), original_shape=list(original_shape), processed_shape=list(images.shape[1:]),
                  input_mode='masked RGB, neutral 127.5', mask='all DAVIS foreground labels, dilation 3px',
                  raft_sha256=CHAIRS_SHA256, dfc_checkpoints=completion.provenance, stage_sizes=sizes,
                  radius=a.radius, fb_threshold_px=a.fb_threshold, elapsed_seconds=time.perf_counter()-started,
                  filled_fraction={name: sum(r[name+'_filled_pixels'] for r in reports)/total for name in ('raw', 'dfc')},
                  limitations=['Xu完全再現ではない: RAFT置換、ResNet50の2段階、独自の往復整合輸送。', '未復元部分は灰色。生成による仕上げは行わない。', '物体背後の正解がないため、充填率は精度を表さない。'], per_frame=reports)
    (a.output/'statistics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k:report[k] for k in ('frames','filled_fraction','elapsed_seconds')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
