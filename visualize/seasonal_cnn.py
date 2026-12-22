"""月間で同じ色範囲を使い、特徴チャンネルと補正前後を描画する。"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    months = [f'2025{i:02d}' for i in range(1,13)]
    data = []
    for key in months:
        with np.load(root/f'{key}.npz') as z:
            data.append(dict(z))
    for field in ('mean','std','count'):
        for i in range(1 if field=='count' else 8):
            fig,axes=plt.subplots(3,4,figsize=(15,10),layout='constrained')
            values=[d[field] if field=='count' else np.where(d['count']>0,d[field][i],np.nan) for d in data]
            limit=max(float(np.nanpercentile(np.abs(values),99)),1e-6)
            cmap=plt.get_cmap('RdBu_r' if field=='mean' else 'viridis').copy()
            cmap.set_bad('lightgray')
            for ax,key,v,d in zip(axes.flat,months,values,data):
                im=ax.pcolormesh(d['lon'],d['lat'],v,cmap=cmap,vmin=-limit if field=='mean' else 0,vmax=limit,shading='nearest')
                ax.set_title(key)
            label=field if field=='count' else f'{field}_ch{i+1}'
            fig.suptitle(label)
            fig.colorbar(im,ax=axes.ravel().tolist())
            fig.savefig(root/f'features_{label}.png',dpi=110)
            plt.close(fig)


def preview(path,arrays):
    fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    for ax,k in zip(axes,['base','refined','correction']):
        lo,hi,cmap=(-.1,.1,'coolwarm') if k=='correction' else (0,35,'turbo')
        im=ax.imshow(arrays[k],vmin=lo,vmax=hi,cmap=cmap)
        ax.set_title(k)
        fig.colorbar(im,ax=ax)
    fig.suptitle(f"JCOPE {arrays['month']} / feature loss {arrays['before']:.4g} -> {arrays['after']:.4g}")
    fig.savefig(path,dpi=120)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
