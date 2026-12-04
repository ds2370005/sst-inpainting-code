# 役割: Xuらの公式配布先から、確認できたDFC-Netの第1・第2段階の重みを取得する。
"""重みはプロジェクト直下のweights/dfcへ保存する。第3段階は自動で代用しない。"""
import argparse
import hashlib
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
FILES = {'resnet50_stage1.pth': '16hmQgpp_cPBzw5Dug9EnjVnwy7a6KF9M',
         'davis_stage2.pth': '1ZPNMenpk18erSmCHdVqqFfs9yNV-QveL'}

HASHES = {'resnet50_stage1.pth': '13e27c633ffc0316ab56933be3231d4004351ef5f886754082a45fcb9a18e704',
          'davis_stage2.pth': '985637a0e4ff29b3b1dc51f58bc2edfa3f52677df0bf938ce94e23afda33d8c8'}


def verify(path, name):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != HASHES[name]:
        raise ValueError(f'公式取得時のハッシュと不一致です: {path}。既存ファイルは変更しません。')
    return digest


def download(output):
    import gdown
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, file_id in FILES.items():
        path = output/name
        if not path.exists():
            tmp = output/(name+'.tmp')
            result = gdown.download(id=file_id, output=str(tmp), quiet=False, resume=True)
            if result is None: raise RuntimeError(f'取得失敗: {name}')
            verify(tmp, name)
            state = torch.load(tmp, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or 'model' not in state: raise ValueError(f'重み形式が不正: {name}')
            del state
            tmp.replace(path)
        digest = verify(path, name)
        manifest[name] = dict(url=f'https://drive.google.com/file/d/{file_id}/view',
                              sha256=digest, bytes=path.stat().st_size)
        print(f'確認: {path}')
    (output/'download_manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'weights/dfc')
    download(parser.parse_args().output)
