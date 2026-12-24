"""Run from any directory. All tables and graphics go beside this file."""
from pathlib import Path
from dataclasses import replace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from model import Terms, paths, waterfall, metrics, par_coupon

OUT = Path(__file__).resolve().parent / 'results'
BLUE, RED, INK = '#137b87', '#c44228', '#172c46'
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'text.color':INK, 'axes.labelcolor':INK, 'font.size':11})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name+'.png'), dpi=160)
    plt.close(fig)


def illustrations(a, x, t):
    fig, ax = plt.subplots(figsize=(9,5))
    for i in range(16):
        stop = x.day[i]
        ax.plot(np.arange(stop+1)/252, a[i,:stop+1], lw=1, alpha=.7)
        ax.scatter(stop/252, a[i,stop], color=INK, s=16, zorder=3)
    ax.axhline(t.floor, color=RED, ls='--', label='Floor · $37.5M')
    ax.axvline(2.5, color=INK, ls=':', label='Fifth coupon')
    ax.set(yscale='log', xlim=(0,3), xlabel='Years', ylabel='BTC collateral ($M, log scale)',
           title='Jump diffusion  |  Each dot marks liquidation')
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:g}'))
    ax.legend()
    save(fig,'paths')

    fig, ax = plt.subplots(figsize=(9,5))
    v = a[:,-1]
    bounds = np.geomspace(v.min(), v.max(), 80)
    ax.hist([v[v<t.face],v[v>=t.face]], bins=bounds, stacked=True,
            color=[RED,BLUE], label=['Below face','At or above face'])
    ax.axvline(t.face,color=INK,ls='--',label='$30M face')
    ax.set(xscale='log', xlabel='Unliquidated collateral ($M, log scale)', ylabel='Paths',
           title=f'If held for three years  |  {(v<t.face).mean():.1%} end below face')
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:g}'))
    ax.legend()
    save(fig,'terminal')


def sensitivity(t):
    # Fixed BTC, reserve and coupon rate. Vary face, keeping identical shocks.
    ltvs = [.15,.20,.25,1/3,.40,.50,.60,.70]
    vols = [.30,.45,.60,.75,.90,1.05]
    grid = np.zeros((2,len(vols),len(ltvs)))
    for i,s in enumerate(vols):
        a = paths(replace(t,sigma=s))
        for j,l in enumerate(ltvs):
            x = waterfall(a,replace(t,face=l*t.assets))
            grid[:,i,j] = x.default.mean(), (x.reason=='floor').mean()
        del a
    fig, axes = plt.subplots(2,1,figsize=(10,7))
    for ax,g,name,title in zip(axes,grid,['all','floor'],
            ['Any trigger','Margin floor first']):
        pd.DataFrame(g,index=vols,columns=ltvs).to_csv(OUT/f'pd_{name}.csv',index_label='sigma / LTV')
        ax.imshow(g,cmap='Blues',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(len(ltvs)),[f'{l:.1%}' for l in ltvs])
        ax.set_yticks(range(len(vols)),[f'{s:.0%}' for s in vols])
        ax.set(title=title, ylabel='Diffusion volatility')
        for (i,j),p in np.ndenumerate(g):
            ax.text(j,i,f'{p:.1%}',ha='center',va='center',color='white' if p>.55 else INK)
    axes[-1].set_xlabel('Initial debt / BTC value')
    fig.suptitle('Three-year default probability  |  Jump diffusion',weight='bold')
    save(fig,'sensitivity')


def main():
    OUT.mkdir(exist_ok=True)
    t = Terms()
    rows = {}
    for name,jumps in [('GBM',False),('Merton',True)]:
        a = paths(t,jumps)
        x = waterfall(a,t)
        x.to_csv(OUT/f'{name}_paths.csv',index_label='path')
        row = metrics(a,x,t)
        if jumps:
            illustrations(a,x,t)
        del a
        q = paths(t,jumps,pricing=True)
        row['price_per_100'] = 100*waterfall(q,t).pv.mean()/t.face
        row['par_coupon'] = par_coupon(q,t)
        row['spread_bp'] = 10000*(row['par_coupon']-t.rate)
        rows[name] = row
        del q
    summary = pd.DataFrame(rows)
    print(summary.to_string())
    summary.to_csv(OUT/'summary.csv')
    sensitivity(t)


if __name__ == '__main__':
    main()
