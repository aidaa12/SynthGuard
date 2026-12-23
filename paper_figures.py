"""Redraws Figs. 2-5 of the paper from results/ and samples/. Run from the repository root."""
import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as mp, sys, os
import pretty_midi
M='figures/'
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif'],'font.size':8,'axes.linewidth':.7,'savefig.dpi':400,'xtick.major.width':.6,'ytick.major.width':.6})
C=['#8c8c8c','#c9a227','#9db4d3','#1f3a63','#3b7a57']
# Fig 2
f=plt.figure(figsize=(4.802,1.406)); a=f.add_axes([0,0,1,1]); a.set_xlim(0,4.802);a.set_ylim(0,1.406);a.axis('off')
def box(x,w,t,y=.72,h=.46):
    a.add_patch(mp.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02',lw=.8,ec='#22344a',fc='#e8eff5')); a.text(x+w/2,y+h/2,t,ha='center',va='center')
def arr(p,q): a.annotate('',xy=q,xytext=p,arrowprops=dict(arrowstyle='->',lw=.9,shrinkA=0,shrinkB=0))
box(.05,.78,'GRU melody\ngenerator'); box(1.12,.72,'8-note\nsample'); box(2.13,.72,'Symbolic\nchecker'); box(3.32,.68,'DP\nrepair'); box(4.27,.46,'Valid\nmelody')
arr((.86,.95),(1.09,.95)); arr((1.87,.95),(2.10,.95)); arr((2.88,.95),(3.29,.95)); arr((4.03,.95),(4.24,.95))
a.text(3.085,1.0,'invalid',ha='center',fontsize=7)
a.plot([2.49,2.49,4.5],[.69,.42,.42],color='k',lw=.9); arr((4.5,.42),(4.5,.69)); a.text(3.5,.46,'valid: returned unchanged',ha='center',fontsize=7)
a.text(2.4,.13,'Baselines: raw sample, greedy projection, rejection sampling, online masking',ha='center',fontsize=7.5)
f.savefig(M+'fig2_pipeline.png');plt.close(f)
s=pd.read_csv('results/summary.csv'); t=pd.read_csv('results/trial_results.csv')
# Fig 3
f,a=plt.subplots(figsize=(4.375,1.7708),layout='constrained'); w=.16
for j,(m,l) in enumerate([('raw','Raw'),('greedy_scale','Greedy'),('rejection','Rejection'),('repair','Repair'),('masked','Masked')]):
    v=s[s.method==m].set_index('spec').loc[['relaxed','standard','strict']].success_pct
    a.bar([k+(j-2)*w for k in range(3)],v,w,color=C[j],label=l,edgecolor='white',lw=.3)
a.set_xticks(range(3),['Relaxed','Standard','Strict']);a.set_ylabel('Success rate (%)');a.set_ylim(0,105)
f.legend(ncol=5,loc='outside upper center',frameon=False,fontsize=7.5,columnspacing=1,handlelength=1.2);a.spines[['top','right']].set_visible(False)
f.savefig(M+'fig3_success.png');plt.close(f)
# Fig 4
v=t[(t.spec=='standard')&(t.method=='raw')]; f,a=plt.subplots(figsize=(3.5417,1.4375),layout='constrained')
y=[(v[k]>0).mean()*100 for k in ['scale_range','duration_overlap','leap','cadence']]; print(y)
b=a.bar(range(4),y,.6,color=C[3]);a.bar_label(b,fmt='%.1f',fontsize=7.5);a.set_ylim(0,90)
a.set_xticks(range(4),['Pitch class','Duration','Leap','Final C']);a.set_ylabel('Melodies (%)');a.spines[['top','right']].set_visible(False)
f.savefig(M+'fig4_violations.png');plt.close(f)
# Fig 5
g=lambda n:pretty_midi.PrettyMIDI(f'samples/standard_{n}.mid').instruments[0].notes
raw,rep=g('raw'),g('repair'); f,ax=plt.subplots(2,1,figsize=(4.1667,1.8229),sharex=True,layout='constrained')
for a,ns,ti in zip(ax,[raw,rep],['Raw sample','Repaired']):
    for i,n in enumerate(ns):
        ed=(raw[i].pitch!=rep[i].pitch) or abs(raw[i].end-rep[i].end)>1e-3
        a.broken_barh([(n.start*2,(n.end-n.start)*2)],(n.pitch-.55,1.1),facecolors=('#c0392b' if ti=='Raw sample' else '#2a6fb5') if ed else '#8c8c8c',edgecolors='k',lw=.4)
    print(ti,[(n.pitch,round(2*(n.end-n.start),2)) for n in ns])
    lo=min(n.pitch for n in raw+rep);hi=max(n.pitch for n in raw+rep)
    a.set_ylim(lo-2,hi+2);a.set_yticks([60,65,70]);a.set_xlim(0,8.6);a.set_ylabel(ti+'\nMIDI pitch',fontsize=7.5);a.grid(axis='x',alpha=.25,lw=.5)
ax[1].set_xlabel('Beat');f.savefig(M+'fig5_example.png');plt.close(f)
