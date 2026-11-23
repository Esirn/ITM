#!/usr/bin/env python3
"""Fixed metadata-selected GT examples; no generated-result selection or FK."""
from pathlib import Path
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from itm.models.mdm_correction import artifact, read
from run_expanded_canonical_training import ROOT, write


def main():
    folder=ROOT/'outputs/itm_rework/analysis/publication-data-20261014-v1'
    destination=ROOT/'outputs/itm_rework/analysis/publication-data-qualitative-20261014-v1'
    destination.mkdir(parents=True,exist_ok=False)
    manifest=read(folder/'manifest.json')
    requested=[('BMLmovi','val'),('CMU','val'),('BioMotionLab_NTroje','val'),('DFaust_67','train')]
    cases=[next(r for r in manifest['cases'] if r['subdataset']==name and r['split']==split and not r['retained'] and r['review_priority']) for name,split in requested]
    fig,axes=plt.subplots(4,8,figsize=(17,11))
    chains=[[0,1,4,7,10],[0,2,5,8,11],[0,3,6,9,12,15],[9,13,16,18,20],[9,14,17,19,21]]
    colors=['#3978b6','#358251','#475569','#3978b6','#358251']
    for row,case in enumerate(cases):
        data=read(folder/(case['motion_id']+'.json'));p=np.asarray(data['motion'])
        local=p-p[:,0:1];yaw=-.7;x=local[:,:,0]*np.cos(yaw)-local[:,:,2]*np.sin(yaw);y=p[:,:,1]
        indices=np.rint(np.linspace(0,len(p)-1,8)).astype(int)
        extent=max(.6,np.max(np.abs(x))+.08)
        lower=min(0,y.min())-.1;upper=y.max()+.12
        for col,index in enumerate(indices):
            ax=axes[row,col]
            for chain,color in zip(chains,colors):ax.plot(x[index,chain],y[index,chain],color=color,lw=2)
            ax.scatter(x[index,15],y[index,15],color='#f97316',s=18,zorder=3)
            ax.axhline(0,color='#ccd4df',lw=.7);ax.set_xlim(-extent,extent);ax.set_ylim(lower,upper)
            ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f"{data['timestamps'][index]:.2f} s",fontsize=9)
            for spine in ax.spines.values():spine.set_visible(False)
        caption=f"{case['motion_id']} / {case['split']} / {case['subdataset']} : {case['caption']}"
        fig.text(.04,.954-row*.232,'\n'.join(textwrap.wrap(caption,150)),fontsize=10,va='top')
    fig.subplots_adjust(left=.025,right=.985,bottom=.04,top=.89,hspace=.70,wspace=.05)
    fig.text(.04,.015,'GT only | uniformly sampled actual20Hz times | root XZ centered per frame; world Y retained | blue=left, green=right | semantic certification pending',fontsize=9)
    for suffix in ('png','pdf'):fig.savefig(destination/('GT_examples.'+suffix),dpi=160)
    plt.close(fig)
    write(destination/'selection.json',dict(selection='First newly admitted review-priority source in frozen order for each requested subdataset/split; no score selection.',
        examples=cases,manifest=artifact(folder/'manifest.json'),renderer=artifact(Path(__file__)),
        model_calls=0,FK_calls=0,semantic_certification=False))
    write(destination/'artifact_index.json',[artifact(p) for p in sorted(destination.iterdir())])
    print([r['motion_id'] for r in cases])


if __name__=='__main__':main()
