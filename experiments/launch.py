import argparse
from collections import Counter
import hashlib
import json
import numpy as np
from pathlib import Path

import torch
from torch.profiler import profile, ProfilerActivity

from train import build_model, build_optimizer, batch, write_json
from experiments.profiling import group_kernel
from experiments.dispatch import settings
from experiments.execution import Execution
from experiments.analysis_io import save_csv


def single(root, mode, m, seed):
    folder=root / "launch"
    folder.mkdir(exist_ok=True,parents=True)
    c=settings("dispatch",seed,m,mode)
    dest=folder / f"s{seed}_m{m}_{mode}.json"
    if dest.exists():
        return
    path=Path(c.data_dir)
    tokens=np.load(path/"train.npy",mmap_mode="r")
    starts=np.random.default_rng(seed).integers(0,len(tokens)-c.seq_len,size=(13,c.batch_size))
    model=build_model(c,json.loads((path/"meta.json").read_text())["vocab_size"]).cuda()
    opt=build_optimizer(model,c)
    engine=Execution(mode)
    engine.prepare(model,*batch(tokens,starts[0],c),c)
    rows=[]
    for step, offsets in enumerate(starts,1):
        if step not in (5,9,13):
            engine(model,opt,*batch(tokens,offsets,c),c,step)
            continue
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
            loss,norm,_=engine(model,opt,*batch(tokens,offsets,c),c,step)
            torch.cuda.synchronize()
        host=Counter()
        kernels=Counter()
        ms=Counter()
        for e in p.events():
            if e.device_type==torch.autograd.DeviceType.CUDA:
                kind=group_kernel(e.name)
                if kind!="memory":
                    kernels[e.name]+=1
                    ms[kind]+=e.time_range.elapsed_us()/1000
            elif "launch" in e.name.lower() and e.name.startswith("cu"):
                host[e.name]+=1
        fingerprint=hashlib.sha256(json.dumps(sorted(kernels.items())).encode()).hexdigest()
        print(m, mode,seed, step, host, sum(kernels.values()), round(sum(ms.values()),2),flush=True)
        rows.append(dict(seed=seed,mode=mode,micro=m,step=step,loss=loss.item(),norm=norm.item(),
                    host=dict(host),kernels=sum(kernels.values()),kernel_digest=fingerprint,
                    family_ms=dict(ms)))
        del p
    write_json(dest,rows)


def summarize(root,out):
    table=[]
    for f in sorted((root/"launch").glob("*.json")):
        for r in json.loads(f.read_text()):
            host=r.pop("host")
            ms=r.pop("family_ms")
            table.append(dict(**r,kernel_launches=sum(n for k,n in host.items() if "kernel" in k.lower()),
                  graph_launches=sum(n for k,n in host.items() if "graph" in k.lower()),
                  kernel_ms=sum(ms.values()),elementwise_ms=ms.get("elementwise",0.)))
    save_csv(out/"launch.csv",table)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["eager","graph","summary"])
    p.add_argument("--micro",type=int)
    p.add_argument("--seed",type=int)
    p.add_argument("--root",type=Path,default=Path("runs"))
    p.add_argument("--out",type=Path,default=Path("runs/analysis"))
    a=p.parse_args()
    if a.mode=="summary":
        summarize(a.root,a.out)
    else:
        single(a.root,a.mode,a.micro,a.seed)
