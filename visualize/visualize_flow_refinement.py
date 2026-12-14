# 役割: 後段の局所補正前後・移送候補・適用領域を同じ温度尺度で比較する。
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    with np.load(a.input,allow_pickle=False) as z:arrays={k:np.array(z[k]) for k in z.files}
    ocean=arrays['ocean'][0]>0
    panels=[('Stage 1',arrays['base'][0]),('Transport candidate',arrays['candidate'][0]),
            ('Refined SST',arrays['refined'][0]),('Correction (deg C)',arrays['correction'][0]),
            ('Correction gate',arrays['gate'][0]),('Observed support',arrays['support'][0])]
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    lo=float(np.min(arrays['base'][0][ocean]));hi=float(np.max(arrays['base'][0][ocean]))
    for i,(ax,(name,value)) in enumerate(zip(axes.flat,panels)):
        limits=(lo,hi) if i<3 else ((-2,2) if i==3 else (0,1))
        im=ax.imshow(np.ma.masked_where(~ocean,value),vmin=limits[0],vmax=limits[1],cmap='coolwarm' if i<4 else 'gray')
        ax.set_title(name);fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(out/'refinement.png',dpi=150);plt.close(fig)
    if 'truth_c' in arrays:
        # 補正された部分だけに限定せず、元の海上欠損全体で前後を比較する。
        valid=ocean&(arrays['observed_mask'][0]==0)&(arrays['truth_mask'][0]>0)&np.isfinite(arrays['truth_c'][0])
        metrics={'scope':'synthetic_hidden_ocean','pixels':int(valid.sum())}
        for name in ('base','refined'):
            error=(arrays[name][0]-arrays['truth_c'][0])[valid]
            metrics[name]={'mse_c2':float(np.mean(error**2)) if len(error) else None,
                           'rmse_c':float(np.sqrt(np.mean(error**2))) if len(error) else None}
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(out/'refinement.png')


if __name__=='__main__':main()
