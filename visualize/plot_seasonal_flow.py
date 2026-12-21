"""保存した季節別統計を共通の色範囲で再描画する。"""
import argparse
import json
from pathlib import Path
import numpy as np


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    info = json.loads((root/'settings.json').read_text())
    keys = ['DJF','MAM','JJA','SON']
    names = ['Winter (Jan, Feb, Dec)','Spring (Mar-May)','Summer (Jun-Aug)','Autumn (Sep-Nov)']
    label = 'SMOKE / one pair per season' if info['smoke'] else '2025 / JCOPE SST / RAFT'
    for field in ['speed_mean','speed_std','u_mean','v_mean','u_std','v_std',
                  'curl_mean','abs_curl_mean','curl_std','divergence_mean','divergence_std',
                  'speed_count','curl_count']:
        maps = []
        for k in keys:
            with np.load(root/(k+'.npz')) as z:
                lat,lon = z['lat'],z['lon']
                maps.append(z[field].astype(float))
        signed = field in ('u_mean','v_mean','curl_mean','divergence_mean')
        count = field.endswith('count')
        vals = np.abs(np.asarray(maps))
        top = np.nanmax(vals) if count else np.nanpercentile(vals,99)
        top = top if np.isfinite(top) and top>0 else 1
        fig,axes = plt.subplots(2,2,figsize=(12,10),layout='constrained')
        cmap = plt.get_cmap('RdBu_r' if signed else 'viridis').copy()
        cmap.set_bad('lightgray')
        for ax,k,name,m in zip(axes.flat,keys,names,maps):
            if count:
                m[m==0]=np.nan
            im=ax.imshow(m,extent=(lon[0]-(lon[1]-lon[0])/2,lon[-1]+(lon[-1]-lon[-2])/2,
                                   lat[0]-(lat[1]-lat[0])/2,lat[-1]+(lat[-1]-lat[-2])/2),
                         origin='lower',vmin=-top if signed else 0,vmax=top,cmap=cmap,interpolation='nearest')
            ax.set_xlim(min(lon),max(lon));ax.set_ylim(min(lat),max(lat))
            if field=='speed_mean':
                with np.load(root/(k+'.npz')) as z:
                    step=max(1,len(lat)//24)
                    s=slice(step//2,None,step)
                    q=ax.quiver(lon[s],lat[s],z['u_mean'][s,s],z['v_mean'][s,s],
                                scale=top*18,color='white',width=.003)
                    ax.quiverkey(q,.78,.05,top/2,f'{top/2:.2g} px',labelcolor='white')
            ax.set_title(f"{name} / {info['pairs'][k]} pairs")
            ax.set_xlabel('Longitude (E)');ax.set_ylabel('Latitude (N)')
        unit='valid pairs' if count else ('per 6 h (grid derivative)' if 'curl' in field or 'divergence' in field else 'pixels / 6 h')
        fig.colorbar(im,ax=axes,label=unit,extend='neither' if count else 'both' if signed else 'max')
        fig.suptitle(f'{label} / {field}'+(' / arrows: mean displacement' if field=='speed_mean' else ''))
        fig.savefig(root/(field+'.png'),dpi=145)
        plt.close(fig)
    print(f'統計マップ保存完了: {root}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    plot(p.parse_args().root)
