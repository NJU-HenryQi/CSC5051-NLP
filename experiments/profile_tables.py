import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import statistics as st
from experiments.analysis_io import group, read, save_csv

COMPARISONS = {
    "120M 16-32": (("confirm120",16), ("confirm120",32)),
    "487M 8-16": (("confirm487",8), ("confirm487",16)),
    "B64 32-64": (("extended",32), ("extended",64)),
    "tile B32": (("confirm120",32), ("tile120",32)),
    "tile B64": (("extended",64), ("tile64",64))
}


def family(op, shapes, c):
    dims = [s for s in shapes if isinstance(s,list) and s]
    if any(len(s)==4 and s[1:]==[c["heads"],c["seq_len"],c["seq_len"]] for s in dims):
        return "attention map"
    if any(len(s)==3 and s[1:]==[c["seq_len"],c["d_ffn"]] for s in dims):
        return "FFN intermediate"
    if any(len(s)==3 and s[1:]==[c["seq_len"],c["hidden"]] for s in dims):
        return "hidden"
    if any(len(s)==4 and sorted(s[1:3])==sorted([c["heads"],c["seq_len"]]) for s in dims):
        return "head"
    if any(len(s)==3 and s[1:]==[c["seq_len"],4096] for s in dims):
        return "logits"
    h,f = c["hidden"],c["d_ffn"]
    if any(s in ([h,h],[h,f],[f,h]) for s in dims):
        return "weight matrix"
    return "other"


def sample_file(kind, file, ops, layouts):
    d=read(file)
    c=d["config"]
    key=dict(kind=kind,study=d["study"],micro=c["micro_batch_size"],seed=c["seed"],step=d["step"])
    row=dict(**key,kernels=d["kernels"],sum_ms=d["kernel_ms"],loss=d["train_loss"],
             **{k+"_ms":d["ms"].get(k,0.) for k in ("gemm","elementwise","reduce","multi_tensor","softmax","other","memory")})
    if kind=="shapes":
        totals=Counter()
        shapes=Counter()
        by_pair=Counter()
        with gzip.open(file.parent/"operators.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                if r["family"]!="elementwise":
                    continue
                op=r["op"].removeprefix("aten::")
                area=family(op,json.loads(r["shapes"]),c)
                t=float(r["ms"])
                totals[op]+=t
                shapes[area]+=t
                by_pair[(area,op)]+=t
        assert abs(sum(totals.values())/row["elementwise_ms"]-1)<.02
        for group_type, bucket in (("op",totals),("layout",shapes)):
            for name,ms in bucket.items():
                ops.append(dict(**key,dimension=group_type,name=name,ms=ms))
        for (name,op),ms in by_pair.items():
            layouts.append(dict(**key,layout=name,op=op,ms=ms))
    return row


def repeated(records, keys):
    return [{**dict(zip(keys,k)), "n":len(items), "mean_ms": st.mean(a["ms"] for a in items),
            "min_ms":min(a["ms"] for a in items),"max_ms":max(a["ms"] for a in items)}
            for k,items in group(records,*keys).items()]


def contrasts(samples, records):
    output=[]
    for category in ("device","op","layout"):
        bucket={}
        if category=="device":
            for r in samples:
                if r["kind"]=="device":
                    bucket[(r["study"],r["micro"],r["seed"],r["step"])]={k[:-3]:t for k,t in r.items() if k.endswith("_ms")}
        else:
            for r in records:
                if r["dimension"]==category:
                    bucket.setdefault((r["study"],r["micro"],r["seed"],r["step"]),{})[r["name"]]=r["ms"]
        for contrast,(left,right) in COMPARISONS.items():
            pairs=[(v,bucket[right+(s,t)]) for (study,m,s,t),v in bucket.items()
                   if (study,m)==left and right+(s,t) in bucket]
            if not pairs:
                continue
            names=sorted(set().union(*(set(a)|set(b) for a,b in pairs)))
            for name in names:
                a=[v.get(name,0.) for v,_ in pairs]
                b=[v.get(name,0.) for _,v in pairs]
                delta=[j-i for i,j in zip(a,b)]
                output.append(dict(contrast=contrast,dimension=category,name=name,n=len(pairs),
                    left_ms=st.mean(a),right_ms=st.mean(b),delta_ms=st.mean(delta),
                    min_delta_ms=min(delta),max_delta_ms=max(delta),positive=sum(i>0 for i in delta)))
    return output


def main(folder, out, partial):
    ops,layout,raw=[],[],[]
    for file in sorted(folder.glob("*/*/*/*/sample.json")):
        raw.append(sample_file(file.relative_to(folder).parts[0],file,ops,layout))
    groups=group(raw,"kind","study","micro")
    if not partial:
        assert sum(r["kind"]=="device" for r in raw)==15*8
        assert sum(r["kind"]=="shapes" for r in raw)==8*8
        for v in groups.values():
            assert {(r["seed"],r["step"]) for r in v}=={(s,i) for s in [42,137] for i in [5,9,13,16]}
    for k,v in group(raw,"study","micro","seed","step").items():
        assert max(r["loss"] for r in v)-min(r["loss"] for r in v)<1e-4,k
    agg=[]
    for (kind,study,m),v in groups.items():
        r=dict(kind=kind,study=study,micro=m,n=len(v))
        for key in v[0]:
            if key.endswith("_ms") or key=="kernels":
                values=[a[key] for a in v]
                r[key]=st.mean(values)
                r[key+"_sd"]=st.stdev(values) if len(v)>1 else 0
        agg.append(r)
    save_csv(out/"profiles.csv",raw)
    save_csv(out/"profile_means.csv",agg)
    save_csv(out/"elementwise.csv",ops)
    save_csv(out/"op_layout.csv",repeated(layout,("study","micro","layout","op")))
    changes=contrasts(raw,ops)
    save_csv(out/"profile_changes.csv",changes)
    print(len(raw),"profiles")
    for key,items in group(changes,"contrast","dimension").items():
        print(*key, [(r["name"],round(r["delta_ms"],2),r["positive"]) for r in
              sorted(items,key=lambda r:-abs(r["delta_ms"]))[:6]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("runs/profiles"))
    p.add_argument("--out",type=Path,default=Path("runs/analysis"))
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    main(args.root,args.out,args.partial)
