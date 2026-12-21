"""第2段階の外周補正を、同一重み・同一地点で要因別に比較する。"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from src.models.flow_discriminator import FlowDiscriminator
from src.models.flow_features import DifferentiableFrozenRAFT, flow_features
from src.models.local_refiner import FlowGANRefiner


def reflection(model, mode="reflect"):
    other = copy.deepcopy(model)
    for layer in other.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.padding_mode = mode
    return other


def metrics(x, width=5):
    x = np.asarray(x, dtype=np.float64).squeeze()
    if x.ndim != 2 or min(x.shape) <= 2 * width or width < 1 or not np.isfinite(x).all():
        raise ValueError('画像サイズ・外周幅・有限値を確認してください')
    edge = np.ones(x.shape, bool)
    edge[width:-width, width:-width] = False
    energy = x ** 2
    return dict(area_pct=100 * edge.mean(),
                energy_pct=100 * energy[edge].sum() / energy.sum() if energy.sum() else None,
                edge_rms=np.sqrt(energy[edge].mean()), inner_rms=np.sqrt(energy[~edge].mean()))


def raft_features(raft, images, pad):
    # 反射で入力を広げてから元の座標に戻す。移動量の単位は変えない。
    x = F.pad(images, (pad,) * 4, mode='reflect') if pad else images
    flows = [flow_features(raft(x[:, i:i+1], x[:, i+1:i+2])) for i in range(2)]
    features = torch.cat(flows, 1)
    return features[..., pad:-pad, pad:-pad] if pad else features


def compare(model, disc, images, features, padded):
    _, original, gate = model(images, features, disc)
    reflected = model.net[0].padding_mode == 'reflect'
    mirror = reflection(model, 'zeros' if reflected else 'reflect')
    # ゲートとCNN入力を別々に置換し、両経路を区別する。
    def fixed(net, inputs):
        return net(images, inputs, None)[1] * gate

    proposal = model.net(torch.cat((images / 35, features), 1))
    mean = F.avg_pool2d(F.pad(proposal, (4,) * 4, mode='reflect'), 9, 1)
    return {
        'baseline': original,
        ('cnn_zero' if reflected else 'cnn_reflect'): fixed(mirror, features),
        'mean_reflect': gate * model.max_correction * (proposal - mean).tanh(),
        'disc_reflect': model(images, features, reflection(disc))[1],
        'uniform_gate': model(images, features, None)[1] * gate.mean(),
        'zero_flow_fixed_gate': fixed(model, torch.zeros_like(features)),
        'raft_pad_fixed_gate': fixed(model, padded),
        'raft_pad_gate_only': model(images, features, None)[1] * model(images, padded, disc)[2],
        'raft_pad': model(images, padded, disc)[1],
        'cnn_and_raft': mirror(images, padded, disc)[1],
    }


def save_results(folder, maps, width):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arrays = {k: v.cpu().numpy().squeeze() for k, v in maps.items()}
    stats = {k: metrics(v, width) for k, v in arrays.items()}
    np.savez_compressed(folder.with_suffix('.npz'), **arrays)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), layout='constrained')
    for ax, (key, value) in zip(axes.flat, arrays.items()):
        m = stats[key]
        share = m['energy_pct']
        label = 'n/a' if share is None else f'{share:.1f}%'
        ax.set_title(f"{key}\nedge energy {label} / RMS {m['edge_rms']:.4f}", fontsize=10)
        im = ax.imshow(value, cmap='coolwarm', vmin=-.05, vmax=.05)
    fig.colorbar(im, ax=axes, label='Correction (deg C)', extend='both')
    fig.savefig(folder.with_suffix('.png'), dpi=130)
    plt.close(fig)
    return stats


@torch.inference_mode()
def run(args):
    root = args.run_dir / 'adv_fm'
    state = torch.load(root/'latest.pth', map_location='cpu', weights_only=True)
    model, disc = FlowGANRefiner(), FlowDiscriminator()
    # 畳み込みの境界設定は重みに含まれないため、旧実験はゼロ埋めで復元する。
    if state['identity']['version'] == 'full_field_gate_v1':
        model = reflection(model, 'zeros')
    for net, key in [(model, 'refiner'), (disc, 'discriminator')]:
        net.load_state_dict(state[key])
        net.to(args.device).eval()
    config = json.loads((root/'experiment.json').read_text())['config']
    cache = args.cache_dir or Path(config['paths']['cache_dir'])
    selected = json.loads((root/'preview_selection.json').read_text())
    epoch = state['epoch']
    out = args.output or args.run_dir / 'border_diagnostics'
    out.mkdir(parents=True, exist_ok=True)
    report = dict(epoch=epoch, width=args.width, pad=args.pad, control_only=args.control_only, samples=[])
    if not args.control_only:
        weights = args.weights or Path(config['paths']['raft_checkpoint'])
        signature = json.loads((cache/'manifest.json').read_text())['signature']['flow']
        if hashlib.sha256(weights.read_bytes()).hexdigest() != signature['raft_sha256']:
            raise ValueError('RAFT重みが事前計算時と異なります')
        raft = DifferentiableFrozenRAFT(weights, config['flow']['iterations']).to(args.device)
    def tensor(x):
        return torch.as_tensor(x, device=args.device, dtype=torch.float32).unsqueeze(0)
    for i, record in enumerate(selected):
        name = f'sample_{i:02d}'
        with np.load(root/'previews'/f'epoch_{epoch:03d}'/(name+'.npz')) as z:
            base, gate, saved = (tensor(z[k]) for k in ('base', 'gate', 'correction'))
        if args.control_only:
            # 欠けている前後画像の代わりに同一画像を反復した対照実験。実フローの再現ではない。
            images = base.repeat(1, 3, 1, 1)
            zeros = images.new_zeros((1, 6, *images.shape[-2:]))
            maps = {'baseline': saved}
            for kind, x in [('repeat', images), ('constant', torch.full_like(images, 15))]:
                for mode, net in [('zero_pad', reflection(model, 'zeros')), ('reflect', reflection(model))]:
                    maps[kind+'_'+mode] = net(x, zeros, None)[1] * gate
                    maps[kind+'_'+mode+'_flat'] = net(x, zeros, None)[1] * gate.mean()
            maps['baseline_flat'] = saved / gate.clamp_min(1e-7) * gate.mean()
        else:
            path = cache/record['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f'キャッシュ不一致: {path}')
            with np.load(path) as z:
                images, features = tensor(z['restored']), tensor(z['features'])
            torch.testing.assert_close(images[:, 1:2], base)
            maps = compare(model, disc, images, features, raft_features(raft, images, args.pad))
            torch.testing.assert_close(maps['baseline'], saved, atol=1e-5, rtol=1e-4)
        stats = save_results(out/name, maps, args.width)
        report['samples'].append(dict(source=record['path'], metrics=stats))
        for key, m in stats.items():
            print(f"{name} {key:26} 外周RMS={m['edge_rms']:.6f} 内部RMS={m['inner_rms']:.6f}")
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=Path('outputs/flow_gan_gate_epoch10_001'))
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--width', type=int, default=5)
    p.add_argument('--pad', type=int, default=32)
    p.add_argument('--control-only', action='store_true')
    a = p.parse_args()
    if not 0 < a.pad < 256 or a.pad % 8:
        p.error('padは256未満の正の8の倍数です')
    if a.control_only and a.output is None:
        a.output = a.run_dir/'border_controls'
    run(a)
