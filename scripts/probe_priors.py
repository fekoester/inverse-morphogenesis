#!/usr/bin/env python
"""Probe the priors: stiffness, regime counts, acceptance, raw-field mosaics (out/)."""
import sys,time,torch,numpy as np
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from morpho.models import MODELS, SimNuisancePrior
from morpho.simulate import simulate, SimConfig, pattern_score, required_substeps
from morpho.stability import stability_summary
from morpho.pngio import save_png, tile
Path("out").mkdir(exist_ok=True)
torch.manual_seed(0)
for m in ['ai','as']:
    n=384
    th=MODELS[m].prior.sample_log10(n); nu=SimNuisancePrior().sample(n)
    nr=required_substeps(th,nu)
    print(m,'n_req quantiles',np.percentile(nr.numpy(),[10,50,90,99]).round(1), 'max',nr.max().item())
    st=stability_summary(m,th)
    print(' regimes',torch.bincount(st['regime'],minlength=4).tolist(),'multiroot',(st['n_roots']>1).sum().item())
    # simulate in sorted chunks
    order=torch.argsort(nr); outs=[];oks=[];t0=time.time()
    for ch in order.split(128):
        o,ok,_=simulate(m,th[ch],{k:v[ch] for k,v in nu.items()},SimConfig())
        outs.append((ch,o,ok))
    A=torch.empty(n,128,256); OK=torch.zeros(n,dtype=torch.bool)
    for ch,o,ok in outs: A[ch]=o; OK[ch]=ok
    dt=time.time()-t0
    ps=pattern_score(A)
    pat=OK&(ps>0.05)
    print(f' time {dt:.1f}s ok {OK.float().mean():.2f} patterned {pat.float().mean():.2f}')
    for r in range(4): print('  regime',r,'n',(st['regime']==r).sum().item(),'patterned frac', (pat[st['regime']==r].float().mean().item() if (st['regime']==r).any() else None))
    idx=torch.nonzero(pat)[:48,0]
    imgs=[]
    for i in idx:
        x=A[i]; x=x/ (x.max()+1e-8); imgs.append(x.numpy())
    save_png(f'out/preview_raw_{m}.png', tile(imgs,8))
    torch.save({'th':th,'nu':nu,'A':A[:96].half(),'ok':OK,'ps':ps,'st':st},f'out/probe_{m}.pt')
