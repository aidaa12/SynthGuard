"""SynthGuard: controlled synthetic pilot of neurosymbolic melody repair.

The corpus is procedurally generated and is NOT a corpus of human music.
Run: python synthguard.py [--train-only] [--eval-only]
Dependencies: numpy, scipy, pandas, torch, matplotlib, pretty_midi.
"""
from __future__ import annotations
import argparse, collections, itertools, json, random, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
import pretty_midi

ROOT=Path(__file__).resolve().parent
(ROOT/'results').mkdir(exist_ok=True)
(ROOT/'figures').mkdir(exist_ok=True)
(ROOT/'samples').mkdir(exist_ok=True)
SEED=173
KEYS={'C':(0,),'G':(7,),'D':(2,),'F':(5,),'Am':(9,)}
DUR=(0.5,1.0,1.5)
LOW,HIGH=60,79
PITCHES=list(range(LOW,HIGH+1))
TOKENS=[(p,d) for p in PITCHES for d in DUR]
TOKEN_INDEX={x:i for i,x in enumerate(TOKENS)}
V=len(TOKENS)
KEY_INDEX={k:V+i for i,k in enumerate(KEYS)}
SCALE_MAJOR={0,2,4,5,7,9,11}
SCALE_MINOR={0,2,3,5,7,8,10}


def scale(key):
    root=KEYS[key][0]; steps=SCALE_MINOR if key=='Am' else SCALE_MAJOR
    return [p for p in PITCHES if (p-root)%12 in steps]

def synthetic_phrase(rng,key='C', n=8):
    """Generate motifs from handcrafted grammar, not real music."""
    valid=scale(key); root=KEYS[key][0]
    on_scale=[p for p in valid if (p-root)%12 in {0,4,7}] or valid
    p=int(rng.choice(on_scale))
    pitches=[p]
    for t in range(1,n):
        if t==n-1 and rng.random()<0.72:
            endings=[x for x in valid if x%12==root]
            p=min(endings,key=lambda x:abs(x-p))
        else:
            ix=valid.index(p)
            shift=int(rng.choice([-3,-2,-1,0,1,2,3],p=[.04,.13,.24,.18,.24,.13,.04]))
            p=valid[max(0,min(len(valid)-1,ix+shift))]
        pitches.append(p)
    durs=rng.choice(DUR,size=n,p=[.23,.66,.11])
    return [TOKEN_INDEX[(p,float(d))] for p,d in zip(pitches,durs)]

class TinyGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V+len(KEYS),32)
        self.rnn=nn.GRU(32,64,batch_first=True)
        self.head=nn.Linear(64,V)
    def forward(self, seq):
        z,_=self.rnn(self.emb(seq))
        return self.head(z)
    @torch.no_grad()
    def sample(self,key='C',seed=0,n=8,allowed=None):
        rng=np.random.default_rng(seed)
        h=None; token=KEY_INDEX[key]; out=[]; probsum=0.
        for step in range(n):
            x=torch.tensor([[token]],dtype=torch.long)
            z,h=self.rnn(self.emb(x),h)
            logits=self.head(z)[0,0]
            lp=torch.log_softmax(logits,dim=-1).detach().numpy()
            probs=np.exp(lp)
            if allowed is not None:
                valid=allowed(out,step,n)
                if not valid: raise RuntimeError('No feasible tokens remain')
                indices=np.fromiter(valid,dtype=int)
                q=probs[indices]; q=q/q.sum()
                token=int(rng.choice(indices,p=q))
            else:
                token=int(rng.choice(V,p=probs))
            probsum+=float(lp[token]);out.append(token)
        return out,probsum/n
    @torch.no_grad()
    def score(self,key,seq):
        h=None; last=KEY_INDEX[key]; tot=0.0
        for tok in seq:
            out,h=self.rnn(self.emb(torch.tensor([[last]])),h)
            tot+=float(torch.log_softmax(self.head(out)[0,0],dim=0)[tok])
            last=tok
        return tot/len(seq)

def build_train(seed=SEED, n_train=3600, n_test=600):
    rng=np.random.default_rng(seed)
    names=list(KEYS)
    pairs=[]
    for _ in range(n_train+n_test):
        key=names[int(rng.integers(0,len(names)))]
        seq=synthetic_phrase(rng,key)
        pairs.append(([KEY_INDEX[key]]+seq[:-1],seq))
    X=torch.tensor([a for a,_ in pairs]);Y=torch.tensor([b for _,b in pairs]);
    return (X[:n_train],Y[:n_train]),(X[n_train:],Y[n_train:])

def train_model(epochs=7):
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model=TinyGRU(); optim=torch.optim.Adam(model.parameters(),lr=0.003)
    (X,Y),(Xt,Yt)=build_train();
    losses=[]
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(X));bl=[]
        for ids in order.split(96):
            optim.zero_grad(set_to_none=True)
            pred=model(X[ids])
            loss=nn.functional.cross_entropy(pred.reshape(-1,V),Y[ids].reshape(-1))
            loss.backward();optim.step();bl.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            valid=nn.functional.cross_entropy(model(Xt).reshape(-1,V),Yt.reshape(-1)).item()
        losses.append({'epoch':epoch+1,'train_loss':np.mean(bl),'heldout_loss':valid})
        print('train',epoch+1,round(np.mean(bl),3),round(valid,3),flush=True)
    torch.save({'state':model.state_dict(),'config':{'seed':SEED,'epochs':epochs,'train_examples':len(X)}},ROOT/'results'/'model.pt')
    pd.DataFrame(losses).to_csv(ROOT/'results'/'train_losses.csv',index=False)
    return model

@dataclass(frozen=True)
class Spec:
    name:str
    low:int
    high:int
    leap:int
    require_tonic:bool
    allowed_durations:tuple=(0.5,1.0)
    key:str='C'
    def pitches(self):
        return [p for p in scale(self.key) if self.low<=p<=self.high]
    def ending(self):
        return [p for p in self.pitches() if (p-KEYS[self.key][0])%12==0]
SPECS=[Spec('relaxed',60,79,12,False),Spec('standard',60,79,7,True),Spec('strict',60,72,5,True)]

def decode(tokens):return [TOKENS[t] for t in tokens]

def failures(tokens,spec):
    notes=decode(tokens); pitches=[p for p,_ in notes]
    bad={'scale_range':sum(p not in spec.pitches() for p in pitches),
         'duration_overlap':sum(d not in spec.allowed_durations for _,d in notes),
         'leap':sum(abs(a-b)>spec.leap for a,b in zip(pitches,pitches[1:])),
         'cadence':int(spec.require_tonic and pitches[-1] not in spec.ending())}
    return bad

def valid(seq,spec):return sum(failures(seq,spec).values())==0

def feasibility(p,spec,k):
    """Can p be followed by k further pitches, ending on tonic if required?"""
    if not spec.require_tonic:return True
    reachable=set(spec.ending())
    allowed=spec.pitches()
    for _ in range(k):
        reachable={a for a in allowed if any(abs(a-b)<=spec.leap for b in reachable)}
    return p in reachable

def token_mask(spec):
    allowed_pitch=set(spec.pitches());allowed_dur=set(spec.allowed_durations)
    def fn(seq,step,n):
        prev=TOKENS[seq[-1]][0] if seq else None
        choices=set()
        for i,(p,d) in enumerate(TOKENS):
            if p not in allowed_pitch or d not in allowed_dur:continue
            if prev is not None and abs(p-prev)>spec.leap:continue
            if not feasibility(p,spec,n-step-1):continue
            choices.add(i)
        return choices
    return fn

def price(a,b):
    return abs(a[0]-b[0])+4.0*abs(a[1]-b[1])

def repair_dp(seq,spec):
    """Exact minimum-cost path in a layered DAG, fixed pitches and note onsets."""
    originals=decode(seq); poses=spec.pitches(); n=len(seq)
    duration_choices=spec.allowed_durations
    optimal_durs=[min(duration_choices,key=lambda v:4*abs(v-d)) for _,d in originals]
    costs={p:abs(p-originals[0][0]) for p in poses}
    parents=[]
    for i in range(1,n):
        nxt={};prevmap={}
        for p in poses:
            q_options=[(costs[q]+abs(p-originals[i][0]),q) for q in costs if abs(p-q)<=spec.leap]
            if q_options:
                cost,prev=min(q_options,key=lambda x:(x[0],x[1]));nxt[p]=cost;prevmap[p]=prev
        costs=nxt;parents.append(prevmap)
    ending=spec.ending() if spec.require_tonic else poses
    finals=[(costs[p],p) for p in ending if p in costs]
    if not finals:raise RuntimeError('Constraint has no feasible repair')
    cost,last=min(finals,key=lambda x:(x[0],x[1]));pitches=[last]
    for pp in reversed(parents):pitches.append(pp[pitches[-1]])
    pitches=pitches[::-1]
    seqout=[TOKEN_INDEX[(p,d)] for p,d in zip(pitches,optimal_durs)]
    assert valid(seqout,spec)
    cost=sum(price(a,b) for a,b in zip(originals,decode(seqout)))
    return seqout,cost

def brute_force_optimal(seq,spec):
    pitches=spec.pitches();ds=spec.allowed_durations
    choices=[TOKEN_INDEX[(p,d)] for p in pitches for d in ds]
    assert len(seq)<=3
    poss=[]
    for cand in itertools.product(choices,repeat=len(seq)):
        if valid(cand,spec):poss.append(sum(price(a,b) for a,b in zip(decode(seq),decode(cand))))
    return min(poss)

def test_repair():
    toy=Spec('toy',60,62,12,False)
    for s in itertools.islice(itertools.product([TOKEN_INDEX[(60,.5)], TOKEN_INDEX[(61,1.)],TOKEN_INDEX[(62,1.5)]],repeat=3),15):
        got,cost=repair_dp(s,toy)
        ref=brute_force_optimal(s,toy)
        assert abs(cost-ref)<1e-7,(s,cost,ref)
    for spec in SPECS:
        for k in range(10):
            rng=np.random.default_rng(k)
            s=rng.integers(0,V,size=8).tolist()
            out,cost=repair_dp(s,spec)
            assert valid(out,spec)
    print('tests passed',flush=True)

def save_midi(seq,path):
    midi=pretty_midi.PrettyMIDI(initial_tempo=120)
    inst=pretty_midi.Instrument(program=0)
    for i,(p,d) in enumerate(decode(seq)):
        start=0.5*i
        inst.notes.append(pretty_midi.Note(velocity=90,pitch=int(p),start=start,end=start+.5*d))
    midi.instruments.append(inst)
    midi.write(str(path))

def diversity(seqs):
    pitch_seqs=[[TOKENS[t][0] for t in s] for s in seqs]
    tri=[tuple(v[i:i+3]) for v in pitch_seqs for i in range(len(v)-2)]
    return {'distinct_3gram_fraction':len(set(tri))/max(1,len(tri)),
            'distinct_melody_fraction':len(set(tuple(x) for x in pitch_seqs))/max(1,len(pitch_seqs)),
            'pitch_class_entropy_bits':float(-sum(p*np.log2(p) for p in np.bincount([p%12 for seq in pitch_seqs for p in seq],minlength=12)/max(1,sum(len(seq) for seq in pitch_seqs)) if p>0))}

def exact_binomial_CI(vals, alpha=0.05):
    """Clopper--Pearson exact 95% interval; handles observed 100% safely."""
    from scipy.stats import beta
    a=np.asarray(vals,dtype=int); k=int(a.sum());n=len(a)
    lower=0.0 if k==0 else float(beta.ppf(alpha/2,k,n-k+1))
    upper=1.0 if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))
    return lower,upper

def evaluate(model,n_per_spec=180,budget=16):
    allrows=[]; allnotes={}
    stored_sequences={(sp.name,m):[] for sp in SPECS for m in ['raw','rejection','repair','masked','greedy_scale']}
    for spec in SPECS:
        print('eval',spec.name,flush=True)
        grouped={x:[] for x in ['raw','rejection','repair','masked','greedy_scale']}
        for trial in range(n_per_spec):
            seed=100_000+trial*101
            t0=time.perf_counter();raw,_=model.sample(seed=seed);sample_time=(time.perf_counter()-t0)*1000
            assert len(raw)==8
            t0=time.perf_counter();fixed,editcost=repair_dp(raw,spec);fix_time=(time.perf_counter()-t0)*1000
            # Greedy independently projects each note into the scale, duration, cadence; no leap lookahead.
            t0=time.perf_counter(); projected=[]
            for i,(p,d) in enumerate(decode(raw)):
                pool=spec.ending() if spec.require_tonic and i==7 else spec.pitches()
                pnew=min(pool,key=lambda x:(abs(x-p),x))
                dnew=min(spec.allowed_durations,key=lambda x:abs(x-d))
                projected.append(TOKEN_INDEX[(pnew,dnew)])
            greedy_time=(time.perf_counter()-t0)*1000
            t0=time.perf_counter();masked,_=model.sample(seed=seed,allowed=token_mask(spec));mask_time=(time.perf_counter()-t0)*1000
            t0=time.perf_counter();rej=None;attempts=0
            # Independent rejection draws include first raw draw, then 15 newly seeded draws.
            for j in range(budget):
                proposed=raw if j==0 else model.sample(seed=seed+j*100003)[0]
                attempts+=1
                if valid(proposed,spec):rej=proposed;break
            reject_time=(time.perf_counter()-t0)*1000+sample_time
            for method,seq,ms,draws,edit in [('raw',raw,sample_time,1,0),('repair',fixed,sample_time+fix_time,1,editcost),('masked',masked,mask_time,1,np.nan),('rejection',rej,reject_time,attempts,np.nan),('greedy_scale',projected,sample_time+greedy_time,1,np.nan)]:
                if seq is None:
                    row={'spec':spec.name,'trial':trial,'method':method,'success':0,'ms':ms,'draws':draws,'editcost':edit,'mean_logprob':np.nan,'edited_notes':np.nan,'duration_edits':np.nan,'scale_range':np.nan,'duration_overlap':np.nan,'leap':np.nan,'cadence':np.nan}
                else:
                    f=failures(seq,spec)
                    row={'spec':spec.name,'trial':trial,'method':method,'success':int(valid(seq,spec)),'ms':ms,'draws':draws,'editcost':edit,'mean_logprob':model.score('C',seq),'edited_notes':sum(a!=b for a,b in zip(raw,seq)) if method in ('repair','greedy_scale') else np.nan,'duration_edits':sum(TOKENS[a][1]!=TOKENS[b][1] for a,b in zip(raw,seq)) if method in ('repair','greedy_scale') else np.nan,**f}
                    grouped[method].append(seq)
                    stored_sequences[(spec.name,method)].append(seq)
                    if trial==0: allnotes[(spec.name,method)]=seq
                allrows.append(row)
        for method,seqs in grouped.items():
            print(spec.name,method,'valid',np.mean([valid(x,spec) for x in seqs]) if seqs else None,'num',len(seqs))
    df=pd.DataFrame(allrows);df.to_csv(ROOT/'results'/'trial_results.csv',index=False)
    diversity_rows=[]
    for spec_name in [sp.name for sp in SPECS]:
        # Diversity computed from individual outputs over all trials, not only examples.
        for method in ['raw','rejection','repair','masked','greedy_scale']:
            sset=stored_sequences[(spec_name,method)]
            diversity_rows.append({'spec':spec_name,'method':method,'n_output':len(sset),**diversity(sset)} if sset else {'spec':spec_name,'method':method,'n_output':0})
    pd.DataFrame(diversity_rows).to_csv(ROOT/'results'/'diversity.csv',index=False)
    summary=[]
    for (spec,method),g in df.groupby(['spec','method']):
        g=g.copy();ids=g['success'].to_numpy();lo,hi=exact_binomial_CI(ids)
        seqs=[allnotes.get((spec,method))] if False else None
        summary.append({'spec':spec,'method':method,'n':len(g),'success_pct':100*g.success.mean(),'ci95_low_pct':100*lo,'ci95_high_pct':100*hi,'ms_median':g.ms.median(),'ms_mean':g.ms.mean(),'mean_draws':g.draws.mean(),'mean_logprob':g.mean_logprob.mean(),'mean_repair_cost':g.editcost.mean(),'mean_edited_notes':g.edited_notes.mean(),'mean_duration_edits':g.duration_edits.mean(),'mean_violations':g[['scale_range','duration_overlap','leap','cadence']].sum(axis=1,min_count=1).mean()})
    summ=pd.DataFrame(summary);summ.to_csv(ROOT/'results'/'summary.csv',index=False)
    for method in ['raw','repair','masked','rejection','greedy_scale']:
        seq=allnotes.get(('standard',method))
        if seq is not None:save_midi(seq,ROOT/'samples'/f'standard_{method}.mid')
    make_charts(df,summ)
    print('\nSUMMARY\n'+summ.to_string(index=False),flush=True)
    return df,summ

def make_charts(df,s):
    order=['raw','greedy_scale','rejection','repair','masked']
    x=np.arange(3); width=.16
    fig,ax=plt.subplots(figsize=(8.4,3.5))
    for j,method in enumerate(order):
        rows=s[s.method==method].set_index('spec').reindex(['relaxed','standard','strict'])
        ax.bar(x+(j-2)*width,rows.success_pct,width,label=method.replace('_',' '))
    ax.set_xticks(x,['Relaxed','Standard','Strict']);ax.set_ylim(0,110);ax.set_ylabel('Constraint satisfaction (%)')
    ax.legend(ncol=5,loc='upper center',bbox_to_anchor=(.5,1.21),fontsize=8)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(ROOT/'figures'/'success_by_spec.pdf',bbox_inches='tight');plt.close(fig)
    sf=s[s.spec=='standard'].set_index('method').reindex(order)
    fig,ax=plt.subplots(figsize=(7.5,3.3))
    ax.bar(range(len(order)),sf.ms_median)
    ax.set_xticks(range(len(order)),[x.replace('_','\n') for x in order]);ax.set_ylabel('Median wall-clock time (ms)')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(ROOT/'figures'/'runtime_standard.pdf',bbox_inches='tight');plt.close(fig)
    v=df[(df.spec=='standard')&(df.method=='raw')]
    fig,ax=plt.subplots(figsize=(7.5,3.1))
    keys=['scale_range','duration_overlap','leap','cadence']
    counts=[(v[k]>0).mean()*100 for k in keys]
    ax.bar(range(4),counts);ax.set_xticks(range(4),['Scale/range','Duration/overlap','Large leap','Final cadence']);ax.set_ylabel('Melodies with violation (%)')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(ROOT/'figures'/'raw_violation_types.pdf',bbox_inches='tight');plt.close(fig)


def extra_checks(model):
    rng = np.random.default_rng(0)

    for spec in SPECS[1:]:
        for n in (3, 4):
            choices = [
                (p, d)
                for p in spec.pitches()
                for d in spec.allowed_durations
            ]

            cands = [
                c for c in itertools.product(choices, repeat=n)
                if valid([TOKEN_INDEX[x] for x in c], spec)
            ]

            for _ in range(25):
                s = rng.integers(0, V, size=n).tolist()
                _, cost = repair_dp(s, spec)

                best = min(
                    sum(price(a, b) for a, b in zip(decode(s), c))
                    for c in cands
                )

                assert abs(cost - best) < 1e-7

    print("Brute force passed")

    fresh = [
        model.sample(seed=s)[0]
        for s in range(1_000_000, 1_020_000)
    ]

    for spec in SPECS:
        rate = np.mean([valid(x, spec) for x in fresh])
        print(f"{spec.name}: {rate:.4%}")

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--eval-only',action='store_true');ap.add_argument('--train-only',action='store_true');ap.add_argument('--trials',type=int,default=180);args=ap.parse_args()
    test_repair()
    torch.set_num_threads(1)
    if args.eval_only:
        ck=torch.load(ROOT/'results'/'model.pt',map_location='cpu',weights_only=False);model=TinyGRU();model.load_state_dict(ck['state']);model.eval()
    else: model=train_model()
    if not args.train_only:evaluate(model,args.trials)
