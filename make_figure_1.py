from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).parent
z=np.load(BASE/'data_v3/geo/china_mask.npz');la,lo=np.meshgrid(z['lat'],z['lon'],indexing='ij');m=z['mask'].astype(bool)
masks={'CN':m,'NW':m&(lo<106)&(la>=35),'NC':m&(lo>=106)&(lo<120)&(la>=35),'NE':m&(lo>=120)&(la>=40),'SW':m&(lo<106)&(la<35),'CC':m&(lo>=106)&(lo<120)&(la>=25)&(la<35),'EC':m&(lo>=120)&(la>=25)&(la<40),'SC':m&(la<25)}
fig,axs=plt.subplots(2,4,figsize=(10,4.6),layout='constrained')
for ax,(name,sel) in zip(axs.flat,masks.items()):
 ax.scatter(lo[m],la[m],s=.5,c='#dddddd');ax.scatter(lo[sel],la[sel],s=.9,c='#287da8');ax.set_title(name,fontsize=10);ax.set_xlim(72,136);ax.set_ylim(15,55);ax.tick_params(labelsize=7);ax.set_aspect(1.2)
fig.savefig(BASE/'Figure_01.pdf');plt.close(fig)
