# 役割: 偏差画像・RAFT移動ベクトル・フロー有効マスクを並べて確認する。
"""保存済み復元フロー、または固定RAFTの単体推論を可視化する。学習は行わない。"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.infer.reconstruct import load_reconstruction_input, resolve_device
from src.models.raft_features import RaftFlowFeatures, validate_flow_config
from src.models.temporal_baseline import temporal_mean_nearest
from src.utils.config import load_config
from src.utils.normalization import anomaly_to_sst_scale


def plot_flow(anomaly_c, observation_mask, flow, valid, path, interval_hours):
    """1サンプルの隣接ペアを表示する。矢印は元画像から次画像への画素移動。"""
    t,h,w=anomaly_c.shape
    fig,axes=plt.subplots(t-1,4,figsize=(14,3*(t-1)),squeeze=False)
    bound=max(float(np.nanmax(np.abs(anomaly_c))),.1)
    magnitude=np.hypot(flow[0],flow[1])
    usable=magnitude[valid]
    vmax=max(float(np.percentile(usable,99)) if usable.size else 1.,.1)
    cmap=plt.get_cmap('coolwarm').copy();cmap.set_bad('lightgray')
    step=max(1,min(h,w)//16)
    yy,xx=np.mgrid[:h:step,:w:step]
    for i in range(t-1):
        for col,k in ((0,i),(1,i+1)):
            im=axes[i,col].imshow(np.where(observation_mask[k],anomaly_c[k],np.nan),
                                  cmap=cmap,vmin=-bound,vmax=bound,origin='upper')
            axes[i,col].set_title(f'Anomaly t{k} ({k*interval_hours:g} h)')
            fig.colorbar(im,ax=axes[i,col],label='deg C',shrink=.75)
        im=axes[i,2].imshow(np.where(valid[i],magnitude[i],np.nan),vmin=0,vmax=vmax,origin='upper')
        keep=valid[i,::step,::step]
        axes[i,2].quiver(xx[keep],yy[keep],flow[0,i,::step,::step][keep],flow[1,i,::step,::step][keep],
                          angles='xy',scale_units='xy',scale=1,color='red')
        axes[i,2].set_title(f'Forward t{i} -> t{i+1}; arrows in pixels')
        fig.colorbar(im,ax=axes[i,2],label='pixels',shrink=.75)
        axes[i,3].imshow(valid[i],vmin=0,vmax=1,cmap='gray',origin='upper')
        axes[i,3].set_title(f'Flow observed support: {valid[i].mean()*100:.1f}%')
        for ax in axes[i]:
            ax.set_xlabel('Column');ax.set_ylabel('Row')
    fig.suptitle('Frozen FlyingChairs RAFT on anomalies; mask is NOT accuracy confidence',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.985));fig.savefig(path,dpi=120);plt.close(fig)


def visualize(config, input_path, output, *, reconstruction=None, device='cpu'):
    settings=validate_flow_config(config)
    if not settings['enabled']:
        raise ValueError('RAFTを有効にした設定を指定してください')
    output=Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('新しい出力フォルダを指定してください')
    dev=resolve_device(device)
    inputs=load_reconstruction_input(input_path)
    # 大きなバッチを可視化目的で一括推論しない。先頭サンプルだけを確認する。
    sst=inputs['sst_volume'][:1].to(dev);mask=inputs['mask_volume'][:1].to(dev)
    baseline=temporal_mean_nearest(sst,mask)['baseline']
    anomaly=((sst-baseline.unsqueeze(2))/anomaly_to_sst_scale(config['data'])).clamp(-1,1)
    anomaly=torch.where(mask>0,anomaly,0.)
    if reconstruction:
        with np.load(reconstruction,allow_pickle=False) as data:
            if str(data['flow_direction'])!='adjacent_forward_source_grid':
                raise ValueError('フロー方向が異なります')
            if float(data['flow_interval_hours'])!=float(config['data']['time_interval_hours']):
                raise ValueError('フローの時間間隔が設定と異なります')
            flow=np.array(data['flow_pixels'][0]);valid=np.array(data['flow_valid_mask'][0,0])>0
            if not np.allclose(data['pred_weekly'][:1],baseline.cpu().numpy(),rtol=0,atol=1e-6):
                raise ValueError('入力と復元結果の基準SSTが一致しません')
            # 同じ基準平均でも入力時系列が異なる可能性があるため、保存した入力指紋も照合する。
            from src.infer.reconstruct import flow_input_hash
            if str(data['flow_input_sha256']) != flow_input_hash(inputs['sst_volume'],inputs['mask_volume']):
                raise ValueError('フロー作成時の入力と指定入力が異なります')
    else:
        model=RaftFlowFeatures(settings).to(dev).eval()
        print('固定RAFTで8組のアノマリー移動を推定します。',flush=True)
        features=model(anomaly,mask).cpu().numpy()[0]
        flow=features[:2]*settings['flow_scale_pixels'];valid=features[2]>0
    values=anomaly[0,0].cpu().numpy()*config['data']['anomaly_range']
    observed=mask[0,0].cpu().numpy()>0
    if flow.shape!=(2,*values.shape) or valid.shape!=values.shape:
        raise ValueError('フローと入力の形状が一致しません')
    output.mkdir(parents=True,exist_ok=True)
    plot_flow(values,observed,flow,valid,output/'raft_anomaly_flow.png',config['data']['time_interval_hours'])
    np.savez_compressed(output/'raft_diagnostics.npz',anomaly_celsius=values,observation_mask=observed,
                        flow_pixels=flow,flow_valid_mask=valid)
    report=dict(input=str(Path(input_path).resolve()),reconstruction=str(reconstruction) if reconstruction else None,
                pair_direction='adjacent_forward_source_grid',interval_hours=config['data']['time_interval_hours'],
                weights='official raft-chairs.pth',note='観測可能性マスクであり、推定精度を保証しない。最後の時刻はフローなし。',
                valid_fraction_per_pair=[float(x.mean()) for x in valid[:-1]],
                mean_magnitude_pixels=[float(np.hypot(flow[0,i],flow[1,i])[v].mean()) if v.any() else None
                                       for i,v in enumerate(valid[:-1])])
    (output/'statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(f'保存先: {output}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='config_temporal_mean_raft.yaml')
    p.add_argument('--input',required=True,help='既存のpreview_input.npz')
    p.add_argument('--output',required=True)
    p.add_argument('--reconstruction',help='RAFT付きで復元したNPZ。指定時は再推定しない')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    visualize(load_config(a.config),a.input,a.output,reconstruction=a.reconstruction,device=a.device)


if __name__=='__main__':main()
