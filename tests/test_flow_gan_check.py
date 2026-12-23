# 役割: 特徴統計、月別抽出、全件一巡、途中再開、比較条件の独立性を確認する。
import copy
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
import yaml
from src.models.flow_discriminator import FlowDiscriminator
from src.models.flow_feature_matching import feature_matching_loss
from src.train.flow_gan_check_data import prepare_cache, validate_cache
from src.train.flow_gan_check_training import epoch_schedule, train_check, previews
from src.train.run_flow_gan_check import load_settings


def test_feature_matching_is_position_independent_and_detaches_real():
    fake=torch.randn(2,8,12,12,requires_grad=True)
    real=torch.randn(3,8,12,12,requires_grad=True)
    original=feature_matching_loss([fake],[real])
    assert torch.allclose(original,feature_matching_loss([fake.flip(-1)],[real.flip(-2)]))
    original.backward()
    assert fake.grad is not None and fake.grad.abs().sum()>0
    assert real.grad is None
    assert feature_matching_loss([fake],[fake.detach()]).item()==0


def test_discriminator_features_preserve_old_logits():
    model=FlowDiscriminator();x=torch.randn(1,3,32,32)
    logits,features=model.forward_with_features(x)
    assert torch.equal(logits,model(x))
    assert [f.shape[1] for f in features]==[32,64,64]


def test_full_epoch_and_comparison_schedule():
    a=list(epoch_schedule(13,7,4,42,0));b=list(epoch_schedule(13,7,4,42,0))
    assert a==b
    assert sorted(i for i,_,_ in a)==list(range(13))
    assert all(len(set(ids))==4 for _,ids,_ in a)
    assert [i for i,_,_ in a]!=[i for i,_,_ in epoch_schedule(13,7,4,42,1)]


class TinyRAFT(nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__();self.scale=nn.Parameter(torch.tensor(.15),requires_grad=False)
    def forward(self,first,second):
        delta=(second-first)*self.scale
        return torch.cat((delta,delta*.5),1)


class TinyStage1(nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__();self.config={'data':{'time_interval_hours':6}}
    def forward(self,sst,mask,ocean):
        outputs=[]
        for i in range(3):
            x=sst[:,i:i+9];m=mask[:,i:i+9]
            outputs.append((x*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)+.3)
        return torch.cat(outputs,1)


@pytest.fixture
def cached(tmp_path,monkeypatch):
    from src.train import flow_gan_check_data as data
    from src.train import flow_gan_check_training as training
    torch.set_num_threads(2)
    monkeypatch.setattr(data,'DifferentiableFrozenRAFT',TinyRAFT)
    monkeypatch.setattr(data,'FrozenReconstruction',TinyStage1)
    monkeypatch.setattr(training,'DifferentiableFrozenRAFT',TinyRAFT)
    # 画像と統計の保存は専用テストで実行する。
    monkeypatch.setattr(training,'previews',lambda *a,**k:None)
    monkeypatch.setattr(training,'plot_curves',lambda *a,**k:None)
    satellite=tmp_path/'sat';simulation=tmp_path/'sim'
    satellite.mkdir();simulation.mkdir()
    for root in (satellite,simulation):
        np.save(root/'lat.npy',np.arange(256));np.save(root/'lon.npy',np.arange(257))
    samples=[];simframes=[]
    for month in ('2025-04','2026-04'):
        start=datetime.fromisoformat(month+'-03T00:00:00')
        paths=[]
        for i in range(11):
            t=start+timedelta(hours=6*i);relative=t.strftime('%Y%m%dT%H%M%S');paths.append(relative)
            sampledir=satellite/relative;sampledir.mkdir()
            y,x=np.mgrid[:256,:257];value=(17+np.sin(x/17)+np.cos(y/23)+i*.04).astype('float32')
            if i==9:value[60:180,60:180]=np.nan
            np.save(sampledir/'sst.npy',value);np.save(sampledir/'land_mask.npy',np.zeros((256,257),bool))
            if month=='2025-04':
                simdir=simulation/relative;simdir.mkdir()
                np.save(simdir/'sst.npy',np.nan_to_num(value,nan=17.))
                simframes.append(dict(time=t.isoformat(),path=relative))
        for i in (8,9,10):
            for origin in ([0,0],[0,1]):
                samples.append(dict(time=(start+timedelta(hours=6*i)).isoformat(),frames=paths[i-8:i+1],origin=origin))
    (satellite/'dataset.json').write_text(json.dumps(dict(settings={'time_interval_hours':6},samples=samples)))
    (simulation/'simulation.json').write_text(json.dumps(dict(units='degC',frames=simframes)))
    weight=tmp_path/'weight.pth';weight.write_bytes(b'fixture')
    config=yaml.safe_load(Path('config_flow_gan_check.yaml').read_text())
    config['paths']=dict(data_root=str(satellite),simulation_root=str(simulation),base_checkpoint=str(weight),
                         raft_checkpoint=str(weight),cache_dir=str(tmp_path/'cache'),run_dir=str(tmp_path/'run'))
    config['sampling'].update(satellite_months=['2025-04','2026-04'],real_months=['2025-04'],
                              satellite_per_month=1,real_per_month=2)
    config['training'].update(epochs=2,preview_count=1,real_batch_size=2,log_every=10)
    prepare_cache(config,'cpu')
    return config


def test_precompute_months_and_resume(cached):
    config=cached;manifest=validate_cache(config)
    assert len(manifest['stage1'])==2 and len(manifest['real'])==2
    assert {r['target_time'][:7] for r in manifest['stage1']}=={'2025-04','2026-04'}
    assert {r['target_time'][:7] for r in manifest['real']}=={'2025-04'}
    assert prepare_cache(config,'cpu',resume=True)==manifest
    with pytest.raises(FileExistsError):prepare_cache(config,'cpu')
    # 1件を欠損させ、未完了状態から再開した結果が元の抽出集合に戻ることを確認する。
    root=Path(config['paths']['cache_dir']);(root/manifest['stage1'][0]['path']).unlink()
    manifest['status']='failed';(root/'manifest.json').write_text(json.dumps(manifest))
    resumed=prepare_cache(config,'cpu',resume=True)
    assert [r['path'] for r in resumed['stage1']]==[r['path'] for r in manifest['stage1']]
    validate_cache(config)


def test_saved_preview_statistics(cached, monkeypatch):
    from src.train import flow_gan_check_training as training
    monkeypatch.setattr(training, 'previews', previews)
    cached['training']['epochs'] = 1
    train_check(cached, 'cpu', resume=True)
    for epoch in ('epoch_000', 'epoch_001'):
        folder = Path(cached['paths']['run_dir']) / 'adv_fm' / 'previews' / epoch
        assert (folder / 'sample_00.png').stat().st_size > 0
        stats = json.loads((folder / 'samples.json').read_text())[0]
        with np.load(folder / 'sample_00.npz') as z:
            mask = z['mask'].astype(bool)
            mae = np.abs(z['refined'] - z['observed'])[mask].mean()
            assert stats['refined_observed_mae_c'] == pytest.approx(mae)
            for key, region in [('observed', mask), ('cloud', ~mask)]:
                rms = np.sqrt(np.mean(z['correction'][region] ** 2))
                assert stats[key + '_correction_rms_c'] == pytest.approx(rms)


def test_training_full_epochs_fm_and_resume(cached):
    config=cached
    report=train_check(config,'cpu')
    assert report['epochs_completed']==2 and report['stage1_samples']==2
    assert report['gradient_check']['flow']['weighted']>0
    assert report['gradient_check']['fm']['weighted']>0
    out=Path(config['paths']['run_dir'])/'adv_fm'
    for e in (1,2):
        logs=[json.loads(line) for line in (out/'updates'/f'epoch_{e:03d}.jsonl').read_text().splitlines()]
        assert len(logs)==2 and len({r['sample'] for r in logs})==2
        assert all(r['loss_fm']>=0 for r in logs)
    before=(out/'latest.pth').read_bytes()
    resumed=train_check(config,'cpu',resume=True)
    assert resumed['epochs_completed']==2 and (out/'latest.pth').read_bytes()==before
    # 別の比較条件も同じ入力順・ペアで学習する。
    config=copy.deepcopy(config);config['training']['mode']='rec_only'
    rec_report=train_check(config,'cpu')
    assert rec_report['effective_weights']['flow']==0 and rec_report['effective_weights']['fm']==0
    rec_out=Path(config['paths']['run_dir'])/'rec_only'
    a=[json.loads(l) for l in (out/'updates/epoch_001.jsonl').read_text().splitlines()]
    b=[json.loads(l) for l in (rec_out/'updates/epoch_001.jsonl').read_text().splitlines()]
    assert [(r['sample'],r['pair']) for r in a]==[(r['sample'],r['pair']) for r in b]
    assert all(r['loss_flow']==0 and r['loss_fm']==0 for r in b)


def test_corrupt_cache_rejected(cached):
    root=Path(cached['paths']['cache_dir']);manifest=validate_cache(cached)
    with (root/manifest['real'][0]['path']).open('ab') as f:f.write(b'changed')
    with pytest.raises(ValueError,match='変化'):validate_cache(cached)


def test_configuration_validation(tmp_path):
    config=yaml.safe_load(Path('config_flow_gan_check.yaml').read_text());config['training']['lambda_fm']=float('nan')
    path=tmp_path/'bad.yaml';path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='有限'):load_settings(path)


def test_actual_raft_feature_matching_gradient():
    from src.models.flow_features import DifferentiableFrozenRAFT,flow_features
    from src.models.local_refiner import FlowGANRefiner
    path=Path('weights/raft/raft-chairs.pth')
    if not path.exists():pytest.skip('公式RAFT重みなし')
    torch.set_num_threads(2);torch.manual_seed(23)
    raft=DifferentiableFrozenRAFT(str(path),iterations=1)
    refiner=FlowGANRefiner();disc=FlowDiscriminator();disc.requires_grad_(False)
    y,x=torch.meshgrid(torch.arange(128),torch.arange(128),indexing='ij')
    image=17+3*torch.sin(x/11)+2*torch.cos(y/17)
    restored=torch.stack([image.roll(i,1) for i in (0,2,4)])[None]
    mask=torch.ones(1,1,128,128);mask[:,:,32:96,32:96]=0
    pred,_,_=refiner(restored,torch.zeros(1,6,128,128),disc)
    fake=flow_features(raft(restored[:,:1],pred))
    _,features=disc.forward_with_features(fake)
    with torch.no_grad():_,real_features=disc.forward_with_features(torch.zeros(3,3,128,128))
    loss=feature_matching_loss(features,real_features);loss.backward()
    norm=sum(p.grad.square().sum() for p in refiner.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(norm) and norm>0
    assert all(p.grad is None for p in raft.parameters())
    assert all(p.grad is None for p in disc.parameters())


def test_interrupted_epoch_resume_matches_uninterrupted(cached,monkeypatch):
    from src.train import flow_gan_check_training as training
    config=cached
    train_check(config,'cpu')
    full=torch.load(Path(config['paths']['run_dir'])/'adv_fm/latest.pth',weights_only=True)
    restarted=copy.deepcopy(config);restarted['paths']['run_dir']=str(Path(config['paths']['run_dir']).with_name('interrupted'))
    def stop_at_second(out,epoch,*args):
        if epoch==2:raise RuntimeError('模擬中断')
    monkeypatch.setattr(training,'previews',stop_at_second)
    with pytest.raises(RuntimeError,match='模擬中断'):train_check(restarted,'cpu')
    partial_path=Path(restarted['paths']['run_dir'])/'adv_fm/latest.pth'
    assert torch.load(partial_path,weights_only=True)['epoch']==1
    monkeypatch.setattr(training,'previews',lambda *a,**k:None)
    train_check(restarted,'cpu',resume=True)
    resumed=torch.load(partial_path,weights_only=True)
    assert resumed['epoch']==2
    for key in ('refiner','discriminator'):
        assert all(torch.equal(full[key][name],resumed[key][name]) for name in full[key])


def test_same_as_rejects_replaced_samples(tmp_path, monkeypatch):
    import sys
    from src.train import run_flow_gan_check as runner
    from src.train.flow_gan_check_data import fingerprint
    old = tmp_path/'old'/'adv_fm'
    old.mkdir(parents=True)
    cache = tmp_path/'cache'
    cache.mkdir()
    manifest = {'stage1': list(range(768))}
    (old/'experiment.json').write_text(json.dumps({'identity': {'cache_manifest_hash': fingerprint(manifest)}}))
    monkeypatch.setattr(sys, 'argv', ['check', '--phase', 'train', '--same-as', str(old.parent), '--cache-dir', str(cache)])
    calls = []
    monkeypatch.setattr(runner, 'run', lambda *args: calls.append(args))
    (cache/'manifest.json').write_text(json.dumps(manifest))
    runner.main()
    manifest['stage1'][0] = 999
    (cache/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(SystemExit):
        runner.main()
    assert len(calls) == 1


def test_main_year_cache(cached,tmp_path):
    from src.train.main_monthly_gan import MONTHS, check_rows, check_baseline
    cached['paths']['cache_dir']=str(tmp_path/'main')
    cached['sampling'].update(scope='main_2025',satellite_months=MONTHS,
                              real_months=[],satellite_per_month=0)
    m=prepare_cache(cached,'cpu')
    assert len(m['stage1'])==2 and not m['real']
    assert m['monthly']['2025-11']['accepted']==0
    assert prepare_cache(cached,'cpu',resume=True)==m
    check_rows(m['stage1'])
    check_baseline(dict(epoch=20,config=dict(data=dict(training_months=MONTHS))))
    with pytest.raises(ValueError):
        check_baseline(dict(epoch=20,config=dict(data=dict(training_months=MONTHS+['2026-01']))))
    m['stage1'][0]['times'][-1]='2026-01-01T00:00:00'
    with pytest.raises(ValueError):
        check_rows(m['stage1'])


def test_main_prepared_output(tmp_path, monkeypatch):
    from src.train.main_monthly_gan import prepare_output
    from src.train import seasonal_gan
    identity = dict(signature={}, references={'encoder.pth':'hash'})
    a = SimpleNamespace(output=tmp_path, resume=True, epochs=20)
    (tmp_path/'main_inputs.json').write_text(json.dumps(identity))
    (tmp_path/'monthly_samples.json').write_text('{}')
    (tmp_path/'encoder.pth').write_bytes(b'prepared')
    prepare_output(a,identity,True)
    prepare_output(a,identity,True)
    def reached_cache(args):
        raise StopIteration
    monkeypatch.setattr(seasonal_gan,'cache_year',reached_cache)
    with pytest.raises(StopIteration):
        seasonal_gan.run(a)
    a.epochs=10
    with pytest.raises(ValueError):
        prepare_output(a,identity,True)
    (tmp_path/'config.json').unlink()
    (tmp_path/'gan.pth').touch()
    with pytest.raises(ValueError):
        prepare_output(a,identity,True)
    fresh=SimpleNamespace(output=tmp_path/'new',resume=True,epochs=20)
    prepare_output(fresh,identity,False)
    assert (fresh.output/'config.json').is_file()
