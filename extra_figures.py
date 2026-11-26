from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pretty_midi
R=Path(__file__).resolve().parent
F=R/'figures'
fig,ax=plt.subplots(figsize=(10,3.0));ax.set_xlim(0,11.3);ax.set_ylim(0,3.1);ax.axis('off')
boxes=[(0.3,1.05,2.0,1.05,'Conditional GRU\nmelody generator'),(3,1.05,2,1.05,'MIDI events\n(8 notes)'),(5.75,1.05,2.05,1.05,'Symbolic checker\n(scale, leap, etc.)'),(8.55,1.05,2.4,1.05,'Dynamic-programming\nminimum-cost repair')]
for x,y,w,h,t in boxes:
 ax.add_patch(patches.FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',linewidth=1.2,edgecolor='#22344a',facecolor='#e8eff5'))
 ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10)
for a,b in [(2.4,2.9),(5.1,5.65),(7.9,8.45)]:
 ax.annotate('',xy=(b,1.56),xytext=(a,1.56),arrowprops={'arrowstyle':'->','linewidth':1.4})
ax.text(6.77,2.60,'Validity report',ha='center',fontsize=9)
ax.text(9.7,2.60,'Valid repaired MIDI',ha='center',fontsize=9)
ax.annotate('',xy=(9.65,2.15),xytext=(9.65,2.50),arrowprops={'arrowstyle':'->'})
ax.text(5.4,.28,'Baselines: raw output | independent rejection sampling | per-note greedy projection | online mask',ha='center',fontsize=10)
fig.tight_layout();fig.savefig(F/'architecture.pdf',bbox_inches='tight');plt.close(fig)
raw=pretty_midi.PrettyMIDI(str(R/'samples'/'standard_raw.mid')).instruments[0].notes
rep=pretty_midi.PrettyMIDI(str(R/'samples'/'standard_repair.mid')).instruments[0].notes
fig,axs=plt.subplots(2,1,figsize=(9,4),sharex=True,sharey=True)
for ax,notes,title,c in zip(axs,[raw,rep],['Unconstrained neural sample','Symbolically repaired sample'],['#8B4F50','#237D77']):
 for i,n in enumerate(notes):
  ax.broken_barh([(n.start,n.end-n.start)],(n.pitch-.42,.84),facecolors=c,edgecolors='white')
  ax.text(n.start+0.03,n.pitch+.05,str(i+1),color='white',fontsize=8)
 ax.set_xlim(-.05,4.55);ax.set_ylim(59,80);ax.set_yticks([60,62,64,65,67,69,71,72,74,76,77,79]);ax.set_ylabel('MIDI pitch');ax.set_title(title,loc='left',fontsize=10)
 ax.grid(axis='x',alpha=.2)
axs[-1].set_xlabel('Time (seconds); beat = 0.5 s');fig.tight_layout();fig.savefig(F/'example_piano_roll.pdf',bbox_inches='tight');plt.close(fig)
