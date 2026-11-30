# 役割: 公式配布からFlyingChairs専用RAFT重みだけを保存し、ハッシュで検証する。
"""サーバーでも同じ重みを取得するための補助コマンド。学習は実行しない。"""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from src.models.raft_features import CHAIRS_SHA256, PROJECT_ROOT, validate_chairs_file

URL = 'https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip'


def download(output, archive=None):
    """既存の正しい重みは再取得せず、不一致ファイルは上書きしない。"""
    output = Path(output)
    if output.exists():
        validate_chairs_file(output)
        print(f'検証済み: {output}')
        return output
    with tempfile.TemporaryDirectory(prefix='raft-chairs-') as temporary:
        bundle = Path(archive) if archive else Path(temporary)/'models.zip'
        if archive is None:
            print('公式重みアーカイブを取得します（約78MiB）。', flush=True)
            with urllib.request.urlopen(URL, timeout=60) as response, bundle.open('wb') as handle:
                while True:
                    block = response.read(1024*1024)
                    if not block:
                        break
                    handle.write(block)
        with zipfile.ZipFile(bundle) as z:
            # 任意の格納パスを展開せず、指定したファイルだけを取り出す。
            names = [n for n in z.namelist() if n=='models/raft-chairs.pth']
            if len(names)!=1:
                raise ValueError('公式アーカイブにraft-chairs.pthがありません')
            data = z.read(names[0])
        if hashlib.sha256(data).hexdigest()!=CHAIRS_SHA256:
            raise ValueError('FlyingChairs重みのハッシュが一致しません')
        output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent,suffix='.tmp',delete=False) as f:
            pending=Path(f.name)
            f.write(data)
        try:
            pending.replace(output)
        finally:
            pending.unlink(missing_ok=True)
    print(f'保存・検証完了: {output}')
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT_ROOT/'weights/raft/raft-chairs.pth')
    parser.add_argument('--archive',type=Path,help='取得済み公式ZIPを使用する場合のパス')
    args=parser.parse_args()
    download(args.output,args.archive)


if __name__=='__main__':
    main()
