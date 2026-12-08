# 役割: iQuam公式一覧から指定月の最新版を選び、再開可能な一時ファイルへ取得する。
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urljoin
from urllib.request import urlopen

BASE = 'https://www.star.nesdis.noaa.gov/pub/socd/sst/iquam/v2.10/'
PATTERN = re.compile(r'(\d{6})-STAR-L2i_GHRSST-SST-iQuam-V2\.10-v([\d.]+)-fv([\d.]+)\.nc$')


def select_files(html, months):
    class Links(HTMLParser):
        def __init__(self):
            super().__init__(); self.names=[]
        def handle_starttag(self, tag, attrs):
            href=dict(attrs).get('href','')
            if tag=='a' and '/' not in href and PATTERN.fullmatch(href): self.names.append(href)
    parser=Links(); parser.feed(html)
    selected={}
    for month in months:
        choices=[n for n in parser.names if n.startswith(month+'-')]
        if not choices: raise ValueError('公式一覧に対象月がありません: '+month)
        selected[month]=max(choices,key=lambda n:tuple(tuple(map(int,x.split('.'))) for x in PATTERN.fullmatch(n).groups()[1:]))
    return selected


def verify(path):
    from netCDF4 import Dataset
    with Dataset(path) as ds:
        for name in ('sst','lat','lon','platform_type','platform_id','quality_level','year','month','day','hour','minute','second'):
            if name not in ds.variables: raise ValueError('変数が不足: '+name)
        if len(ds.dimensions['obs'])==0: raise ValueError('観測数が0です')
        # 圧縮データの切断も検知するため、必要な全変数を分割して読み出す。
        for start in range(0,len(ds.dimensions['obs']),100000):
            for var in ds.variables.values():
                if var.dimensions==('obs',): var[start:start+100000]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('/data2/itoh/datas/iquam/raw'))
    p.add_argument('--months',nargs='+',default=['2026%02d'%m for m in range(2,10)])
    p.add_argument('--limit-rate',default='5M')
    p.add_argument('--attempts',type=int,default=10)
    p.add_argument('--list-only',action='store_true')
    a=p.parse_args()
    if a.attempts<1: p.error('attemptsは1以上')
    if any(not re.fullmatch(r'\d{4}(0[1-9]|1[0-2])',m) for m in a.months): p.error('年月はYYYYMM形式')
    with urlopen(BASE,timeout=60) as response: html=response.read().decode()
    selected=select_files(html,a.months)
    for m,n in selected.items(): print(m,urljoin(BASE,n),flush=True)
    if a.list_only: return
    a.output.mkdir(parents=True,exist_ok=True)
    manifest={}
    for month,name in selected.items():
        path=a.output/name; tmp=a.output/(name+'.tmp'); url=urljoin(BASE,name)
        if not path.exists():
            for attempt in range(a.attempts):
                print(f'取得 {month}: {attempt+1}/{a.attempts}',flush=True)
                result=subprocess.run(['curl','--fail','--location','--continue-at','-', '--retry','0',
                    '--connect-timeout','30','--speed-limit','1024','--speed-time','120',
                    '--limit-rate',a.limit_rate,'--output',str(tmp),url])
                if result.returncode==0: break
                if attempt+1<a.attempts: time.sleep(10)
            else: raise RuntimeError(f'取得失敗。一時ファイルを保持: {tmp}')
            verify(tmp);tmp.replace(path)
        else: verify(path)
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
        manifest[month]=dict(file=str(path.resolve()),url=url,bytes=path.stat().st_size,sha256=digest.hexdigest())
        meta=a.output/'download_manifest.json'
        previous=json.loads(meta.read_text()) if meta.exists() else {}
        previous.update(manifest)
        pending=meta.with_suffix('.json.tmp');pending.write_text(json.dumps(previous,indent=2));pending.replace(meta)
        print(f'読み出し確認完了: {path}',flush=True)


if __name__=='__main__': main()
