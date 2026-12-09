from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
s=pd.read_csv(P/'family_ci.csv');order=['linear','euclidean','clustered','outlier'];fig,ax=plt.subplots(figsize=(6.6,3.25),layout='constrained');plt.rcParams.update({'font.size':10})
for off,co,label,c,marker in [(-.13,'original','Original cohort (5/family)','#4a6f91','o'),(.13,'validation','New cohort (15/family)','#a45a31','s')]:
 g=s[s.cohort==co].set_index('family').loc[order];x=np.arange(4)+off;y=g.mean8.to_numpy();ax.errorbar(x,y,yerr=np.stack([y-g.ci_low.to_numpy(),g.ci_high.to_numpy()-y]),fmt=marker,color=c,capsize=4,ms=5,elinewidth=1.3,label=label)
ax.set_xticks(np.arange(4),[x.capitalize() for x in order]);ax.set_ylabel('Mean travel saving at B = 8 (%)');ax.set_ylim(0,9);ax.grid(axis='y',color='#cccccc',linewidth=.5);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='upper right',fontsize=9);fig.savefig(P/'family_validation.png',dpi=300,bbox_inches='tight');plt.close(fig)
