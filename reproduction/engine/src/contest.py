"""Partition the pinned corpus without publishing any prompt text."""
from pathlib import Path
import csv, hashlib, json
from corpus import ROOT, turns
BASE = ROOT/"baseline"
def read(p):
    with p.open() as f: return list(csv.DictReader(f))

def dump(p,rows):
    with p.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def suite(name):
    if name in ("worker","public"):
        bysig={r[0]:r for r in turns("test")}
        for row in read(BASE/f"gemma_{name}_cases.csv"):
            h,i,x,_=bysig[row["input_sha256"]]
            assert i==int(row["idx"]) and hashlib.sha256(x.encode()).hexdigest()==h
            yield row["suite"],i,x,int(row["seed"]),int(row["limit"]),h
        return
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str(ROOT/"model/tokenizer.json"))
    seen={r["input_sha256"] for tag in ("gemma_public","gemma_followup")
          for r in read(BASE/f"{tag}_cases.csv")}
    split="test" if name.startswith("new") else "train"
    if split=="test":seen.update(row[0] for row in turns("train"))
    else:
        old=set(json.loads((BASE/"gemma_train.json").read_text())["training_rows"])
        seen.update(row[0] for row in turns("train") if row[1] in old)
    steps=int(name[3:]) if split=="test" else int(name[3:])
    stream=turns(split)
    for group in range(steps+1):
        quota=dict(short=32,longer_input=16,sustained=12)
        for h,i,x,_ in stream:
            if h in seen:continue
            n=1+len(t.encode(x,add_special_tokens=False).ids)
            if n>128:continue
            kind="short" if n<32 else "longer_input"
            if quota[kind]==0:kind="sustained"
            if quota[kind]==0 or (kind=="sustained" and n>64):continue
            quota[kind]-=1;seen.add(h)
            if group==steps:yield kind,i,x,34000+i,128 if kind=="sustained" else 24,h
            if not any(quota.values()):break
        if any(quota.values()):raise ValueError(quota)

