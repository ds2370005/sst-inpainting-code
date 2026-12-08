# 役割: Xu公式のFlowNet2→ResNet101 DFC→DeepFill付き伝播を、代替モデルなしで呼び出す。
"""既定は事前確認のみ。CUDA環境と公式重みを準備して --execute を指定する。"""
import argparse
import importlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / 'third_party/DeepFlowInpainting'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/flamingo_source/DAVIS')
    p.add_argument('--weights', type=Path, default=ROOT/'weights/xu_official')
    p.add_argument('--output', type=Path, default=ROOT/'outputs/flamingo_xu_official_001')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    a.input, a.weights, a.output = [v.expanduser().resolve() for v in (a.input, a.weights, a.output)]
    errors = []
    environment = {'platform': platform.platform(), 'python': sys.version}
    try:
        import torch
        environment.update(torch=torch.__version__, cuda_available=torch.cuda.is_available())
        if not torch.cuda.is_available():
            errors.append('公式FlowNet2に必要なCUDAが使用できません。')
    except ImportError:
        errors.append('PyTorchがありません。')
    # 公式推論で必要になる拡張も、GPUが見えるだけで済ませず確認する。
    for module in ('correlation_cuda', 'resample2d_cuda', 'channelnorm_cuda', 'cvbase', 'mmcv', 'cv2', 'scipy'):
        try:
            importlib.import_module(module)
        except Exception as exc:
            errors.append('{}を読み込めません: {}'.format(module, exc))
    names = ('FlowNet2_checkpoint.pth.tar', 'resnet101_movie.pth', 'imagenet_deepfill.pth')
    for name in names:
        if not (a.weights/name).is_file():
            errors.append('必要な公式重みがありません: {}'.format(a.weights/name))
    frames = sorted((a.input/'JPEGImages/480p/flamingo').glob('*.jpg'))
    masks = a.input/'Annotations/480p/flamingo'
    if len(frames) < 2 or any(not (masks/(f.stem+'.png')).is_file() for f in frames):
        errors.append('DAVISフラミンゴ画像と対応マスクが不足しています。')
    command = [sys.executable, str(OFFICIAL/'tools/video_inpaint.py'),
               '--frame_dir', str(a.output/'frames'), '--MASK_ROOT', str(a.output/'masks'),
               '--img_size', '512', '832', '--FlowNet2', '--DFC', '--ResNet101', '--Propagation',
               '--pretrained_model_flownet2', str(a.weights/names[0]),
               '--PRETRAINED_MODEL_1', str(a.weights/names[1]),
               '--pretrained_model_inpaint', str(a.weights/names[2])]
    report = {'environment': environment, 'frames': len(frames), 'blockers': errors,
              'command': command, 'status': 'blocked' if errors else 'preflight_passed',
              'note': '公式デモ経路。DAVISのマスクを使うため公開GIFと同一条件とは未確認。'}
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit('既存結果を上書きしないため、空の出力先を指定してください。')
    a.output.mkdir(parents=True, exist_ok=True)
    report_path = a.output/'preflight.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(2)
    if not a.execute:
        return
    # 公式コードは入力の親に中間結果を書くため、専用出力内へコピーする。
    from PIL import Image
    import numpy as np
    (a.output/'frames').mkdir()
    (a.output/'masks').mkdir()
    for f in frames:
        shutil.copyfile(str(f), str(a.output/'frames'/f.name))
        with Image.open(masks/(f.stem+'.png')) as im:
            mask = (np.asarray(im) > 0).astype(np.uint8)*255
        Image.fromarray(mask).save(a.output/'masks'/(f.stem+'.png'))
    # 独自輸送、RAFT、ResNet50、CPU代替はここでは使用しない。
    with (a.output/'official.log').open('w') as log:
        result = subprocess.run(command, cwd=str(OFFICIAL), stdout=log, stderr=subprocess.STDOUT)
    report['status'] = 'completed' if result.returncode == 0 else 'failed'
    report['returncode'] = result.returncode
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
