#!/usr/bin/env python3
"""Standalone figures from the already exported descriptive views; no inference."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itm.models.mdm_correction import read,artifact
from run_expanded_canonical_training import write


def plot(root):
    output=root/'figures'
    if output.exists():raise FileExistsError(output)
    output.mkdir()
    data=read(root/'semantics.json');colors=dict(GT='#64748b',MDM='#7a56a8',absolute='#146f90',delta='#a85526')
    groups=[]
    for arm in ('MDM','absolute','delta'):
        for seed in ([None] if arm=='MDM' else [20261012,20261013,20261014]):
            rows=[r for r in data['FID'] if r['arm']==arm and r['training_seed']==seed]
            groups.append(dict(label=f'{arm}\n{seed or "frozen"}',arm=arm,mean=float(np.mean([r['mean_shift'] for r in rows])),cov=float(np.mean([r['covariance_shift'] for r in rows]))))
    fig,ax=plt.subplots(figsize=(11,4.7),constrained_layout=True);x=np.arange(len(groups));means=[r['mean'] for r in groups];cov=[r['cov'] for r in groups]
    ax.bar(x,means,color=[colors[r['arm']] for r in groups],label='Mean shift')
    ax.bar(x,cov,bottom=means,color=[colors[r['arm']] for r in groups],alpha=.35,label='Covariance shift')
    for i,row in enumerate(groups):ax.text(i,row['mean']+row['cov']+.04,f"{row['mean']+row['cov']:.3f}",ha='center',fontsize=9)
    ax.set_xticks(x,[r['label'] for r in groups]);ax.set_ylabel('Original512-dimensional FID');ax.legend();ax.set_title('All157 validation sources | mean of3 sampling repeats per trained model')
    fig.savefig(output/'FID_components.png',dpi=180);fig.savefig(output/'FID_components.pdf');plt.close(fig)
    for mid in ('012696','014437'):
        packet=read(root/'events'/(mid+'.json'));times=packet['timestamps']
        for sample in (20261112,20261113,20261114):
            fig,axes=plt.subplots(2,2,figsize=(12,7.8),constrained_layout=True)
            for ax,signal in zip(axes.flat,('right_ankle','left_ankle','pelvis','head')):
                for arm in ('GT','MDM','absolute','delta'):
                    key='GT' if arm=='GT' else f'{arm}-{0 if arm=="MDM" else 20261012}-{sample}'
                    p=packet['packets'][key];ys=p['signals'][signal]
                    ax.plot(times,ys,color=colors[arm],ls='--' if arm=='GT' else '-',lw=1.6,label=arm)
                    frames=p['diagnostics'][signal]['height_peak_candidate_frames']
                    ax.scatter(np.asarray(times)[frames],np.asarray(ys)[frames],c=colors[arm],s=16)
                ax.set_title(signal.replace('_',' ')+' world height');ax.set_xlabel('Original time (s)');ax.set_ylabel('m');ax.grid(alpha=.2);ax.legend(fontsize=8)
            fig.suptitle(f'{mid} | train20261012 | sampling{sample}\nHeight peaks are candidates, not action counts. All3 predeclared sampling repeats are shown.')
            name=f'{mid}-20261012-{sample}';fig.savefig(output/(name+'.png'),dpi=180);fig.savefig(output/(name+'.pdf'));plt.close(fig)
    write(output/'manifest.json',dict(status='completed',training_updates=0,generator_forwards=0,
        scope='First predeclared training seed, all3 sampling repeats for both diagnostic sources; post-view user preference does not select aggregate results.',
        sources=[artifact(root/'semantics.json'),artifact(root/'events/012696.json'),artifact(root/'events/014437.json')],
        figures=[artifact(p) for p in sorted(output.iterdir())]))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args();plot(args.root.resolve())
