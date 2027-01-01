"""2025年の全候補から第1段階の出力を作成し、月別B案を20エポック学習する。"""
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import torch

from src.preprocessing.common import write_json
from src.train.flow_gan_check_data import prepare_cache, signature
from src.train.jcope_encoder import monthly_schedule
from src.train.train_stage2 import digest
from src.train.seasonal_gan import run, run_settings

MONTHS = [f'2025-{m:02d}' for m in range(1, 13)]


def check_baseline(state):
    months = state['config']['data'].get('training_months') or []
    if state.get('epoch') != 20 or sorted(months) != MONTHS:
        raise ValueError('第1段階には2025年1〜12月を指定した20エポック目の重みが必要です')


def check_rows(rows):
    if not rows or any(len(r['times']) != 11 or r['target_time'] != r['times'][9]
                       or any(t[:7] not in MONTHS for t in r['times']) for r in rows):
        raise ValueError('学習サンプルが空、または2025年の11時刻の条件に一致しません')


def prepare_output(training,identity,resume):
    out = training.output
    marker = out/'main_inputs.json'
    if out.exists() and any(out.iterdir()):
        if not resume or not marker.exists() or json.loads(marker.read_text()) != identity:
            raise ValueError('本学習の出力先か再開条件を確認してください')
    dest = out/'config.json'
    settings = run_settings(training)
    if dest.exists():
        if json.loads(dest.read_text()) != settings:
            raise ValueError('本学習の設定が一致しません')
    else:
        # 旧版が事前計算まで完了して停止した場合も、準備ファイルだけなら復旧できる。
        allowed = {'main_inputs.json', 'monthly_samples.json', *identity['references']}
        if out.exists() and any(f.name not in allowed for f in out.iterdir()):
            raise ValueError('設定のない出力先に準備ファイル以外のデータがあります')
    write_json(marker,identity)
    write_json(dest,settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--baseline', type=Path, default=Path(
        'outputs/main_training_baseline_epoch20_001/checkpoints/anomaly/latest.pth'))
    parser.add_argument('--reference', type=Path, default=Path('outputs/monthly_gan_2025_valid'))
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--stage1', type=Path, default=None)
    parser.add_argument('--nn-direct',action='store_true',help='偏差生成器を省いてRefinerと識別器を新規学習')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output = args.output or Path('outputs/main_nn_direct_epoch20_001' if args.nn_direct else 'outputs/main_monthly_gan_epoch20_001')
    args.stage1 = args.stage1 or Path('/data2/itoh/datas/main_nn_direct_2025' if args.nn_direct else '/data2/itoh/datas/main_stage1_2025_valid')
    ref, out = args.reference, args.output
    cfg = json.loads((ref/'config.json').read_text())
    if cfg['method'] != 'monthly_B_valid_v2' or cfg['smoke'] != 'False':
        raise ValueError('月別B案の反射なし・年間集計済みフォルダを指定してください')
    if out.resolve()==ref.resolve() or args.stage1.resolve()==Path(cfg['stage1']).resolve():
        raise ValueError('実装確認用の保存先は本学習に使用できません')
    cache = Path(cfg['cache'])
    if digest(cache/'sources.json') != json.loads((ref/'source_id.json').read_text()):
        raise ValueError('年間フローと参照マップの入力が違います')
    groups = monthly_schedule()
    for times in groups.values():
        for t in times:
            path = cache/f'{t:%Y%m%d%H}.npy'
            if not path.is_file():
                raise FileNotFoundError(path)
    if not args.nn_direct:
        check_baseline(torch.load(args.baseline,map_location='cpu',weights_only=True))
    if len(torch.load(ref/'encoder.pth',map_location='cpu',weights_only=True)['history']) != 10:
        raise ValueError('月別CNNの事前学習が10エポック完了していません')
    # 本学習は第1段階だけを新規に事前計算。Realは月別の年間フローを直接使う。
    config = dict(nn_direct=args.nn_direct,paths=dict(data_root='/data2/itoh/datas/unified_sst',simulation_root=cfg['input'],
                             cache_dir=str(args.stage1),base_checkpoint=str(args.baseline),
                             raft_checkpoint=cfg['weights']),flow=dict(iterations=4),
                  sampling=dict(scope='main_2025',satellite_months=MONTHS,satellite_per_month=0,
                                real_months=[],seed=42))
    names = ['encoder.pth','encoder_loss.json','source_id.json']+[f'{k}.npz' for k in groups]
    identity = dict(signature=signature(config),references={k:digest(ref/k) for k in names})
    training = SimpleNamespace(input=Path(cfg['input']),raw=Path(cfg['raw']),weights=Path(cfg['weights']),
                        cache=cache,stage1=args.stage1,output=out,device=args.device,
                        smoke=False,epochs=20,ae_epochs=10,strength=.1,phase='all',resume=True)
    prepare_output(training,identity,args.resume)
    # 実装確認のgan.pthは2026年を含むため引き継がない。
    for k in names:
        shutil.copyfile(ref/k,out/k)
    print('NN直結（偏差生成器なし）' if args.nn_direct else '第1段階固定', '2025年の全衛星候補を検査します',flush=True)
    manifest = prepare_cache(config,args.device,args.resume)
    check_rows(manifest['stage1'])
    write_json(out/'monthly_samples.json',manifest['monthly'])
    print(f"第2段階の本学習: {len(manifest['stage1'])}件、20エポック",flush=True)
    run(training)


if __name__=='__main__':
    main()
