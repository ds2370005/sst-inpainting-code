# 役割: 月別の事前計算から10エポックの実装確認学習まで、1コマンドで管理する。
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import time
import yaml
from src.models.raft_features import PROJECT_ROOT
from src.preprocessing.common import write_json
from src.train.smoke_flow_gan import run_step


def load_settings(path,run_dir=None,cache_dir=None,mode=None):
    config=yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    paths=config['paths'];sampling=config['sampling'];training=config['training']
    if run_dir:paths['run_dir']=run_dir
    if cache_dir:paths['cache_dir']=cache_dir
    if mode:training['mode']=mode
    for key,value in paths.items():
        p=Path(value).expanduser();paths[key]=str((p if p.is_absolute() else PROJECT_ROOT/p).resolve())
    for key in ('satellite_months','real_months'):
        months=sampling[key]
        if not isinstance(months,list) or not months or len(set(months))!=len(months):raise ValueError(f'{key}は重複のない月一覧です')
        for m in months:
            if datetime.strptime(m,'%Y-%m').strftime('%Y-%m')!=m:raise ValueError('月はYYYY-MMで指定してください')
    for key in ('satellite_per_month','real_per_month','seed'):
        if type(sampling[key]) is not int or sampling[key]<0:raise ValueError(f'{key}は0以上の整数です')
    if type(config['flow']['iterations']) is not int or config['flow']['iterations']<1:raise ValueError('iterationsは正の整数です')
    for key in ('epochs','real_batch_size','preview_count','log_every'):
        if type(training[key]) is not int or training[key]<1:raise ValueError(f'{key}は正の整数です')
    if type(training['seed']) is not int or training['seed']<0:raise ValueError('seedは0以上の整数です')
    if training['mode'] not in ('rec_only','adv','adv_fm'):raise ValueError('modeが未対応です')
    import math
    for key in ('learning_rate','lambda_rec','lambda_flow','lambda_fm','lambda_residual'):
        value=float(training[key])
        if not math.isfinite(value) or value<0:raise ValueError(f'{key}は有限の非負数です')
        training[key]=value
    if min(training['learning_rate'],training['lambda_rec'])<=0:raise ValueError('学習率・観測再構成係数は正数が必要です')
    if training['mode']!='rec_only' and training['lambda_flow']<=0:raise ValueError('敵対的損失係数が0です')
    if training['mode']=='adv_fm' and training['lambda_fm']<=0:raise ValueError('特徴マッチング係数が0です')
    cache,run=Path(paths['cache_dir']),Path(paths['run_dir'])
    if cache==run or cache in run.parents or run in cache.parents:raise ValueError('保存先は互いに包含しない別フォルダにしてください')
    for key in ('data_root','simulation_root'):
        source=Path(paths[key])
        if any(source==p or source in p.parents or p in source.parents for p in (cache,run)):
            raise ValueError('入力データと出力フォルダを分離してください')
    return config


def run(config,config_path,device,phase='all',resume=False,compare=False):
    from src.train.flow_gan_check_data import prepare_cache
    from src.train.flow_gan_check_training import train_check
    if phase=='prepare':return prepare_cache(config,device,resume)
    if phase=='train':return train_check(config,device,resume)
    out=Path(config['paths']['run_dir']);identity=dict(config=config,compare=compare)
    if out.exists():
        if not resume:raise FileExistsError(f'既存フォルダは上書きしません。再開には--resume: {out}')
        if json.loads((out/'pipeline.json').read_text())['identity']!=identity:
            raise ValueError('一括実行の再開条件が異なります')
    else:out.mkdir(parents=True)
    (out/'logs').mkdir(exist_ok=True)
    effective=out/'config.yaml';effective.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    summary=dict(status='running',identity=identity,stages={});began=time.perf_counter()
    extra=['--resume'] if resume else []
    try:
        run_step('01_prepare',['src.train.run_flow_gan_check','--config',effective,'--phase','prepare','--device',device,*extra],out,summary)
        modes=['rec_only','adv','adv_fm'] if compare else [config['training']['mode']]
        for mode in modes:
            mode_config=copy.deepcopy(config);mode_config['training']['mode']=mode
            mode_path=out/f'config_{mode}.yaml';mode_path.write_text(yaml.safe_dump(mode_config,allow_unicode=True,sort_keys=False),encoding='utf-8')
            run_step('02_train_'+mode,['src.train.run_flow_gan_check','--config',mode_path,'--phase','train','--device',device,*extra],out,summary)
        summary['status']='complete';summary['modes']=modes
    except BaseException as exc:
        summary['status']='failed';summary['error']=f'{type(exc).__name__}: {exc}';raise
    finally:
        summary['session_seconds']=time.perf_counter()-began;write_json(out/'pipeline.json',summary)
    print(f'実装確認学習が完了しました: {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description='実データ6か月・月別抽出・第2段階10エポック学習')
    p.add_argument('--config',default=str(PROJECT_ROOT/'config_flow_gan_check.yaml'))
    p.add_argument('--device',default='cuda');p.add_argument('--run-dir');p.add_argument('--cache-dir')
    p.add_argument('--mode',choices=['rec_only','adv','adv_fm'])
    p.add_argument('--compare',action='store_true',help='同一キャッシュで3条件をそれぞれ10エポック実行')
    p.add_argument('--resume',action='store_true',help='キャッシュと最後の完了エポックから再開')
    p.add_argument('--phase',choices=['all','prepare','train'],default='all')
    p.add_argument('--same-as',type=Path,help='比較元の実験と同じ768件のキャッシュで学習する')
    a=p.parse_args()
    if a.compare and a.phase!='all':p.error('--compareは一括実行時に指定してください')
    config=load_settings(a.config,a.run_dir,a.cache_dir,a.mode)
    if a.same_as:
        from src.train.flow_gan_check_data import fingerprint
        if a.phase != 'train':
            p.error('--same-as は既存キャッシュ専用です。--phase train を指定してください')
        previous=json.loads((a.same_as/'adv_fm/experiment.json').read_text())
        manifest=json.loads((Path(config['paths']['cache_dir'])/'manifest.json').read_text())
        if (len(manifest['stage1']) != 768 or
                fingerprint(manifest) != previous['identity']['cache_manifest_hash']):
            p.error('前回の768件とキャッシュが一致しません')
        print('前回と同一の768件を確認しました',flush=True)
    run(config,a.config,a.device,a.phase,a.resume,a.compare)


if __name__=='__main__':main()
