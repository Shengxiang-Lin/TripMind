"""Tie-aware, equal-source user-macro metrics and paired user bootstrap."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, math
import numpy as np

def read_rows(root,split):
    return [json.loads(line) for p in sorted(root.glob(f'*-{split}.jsonl')) for line in p.open() if line.strip()]
def categories(row):return [c['category'] for c in [row['positive_candidate'],*row['negative_candidates']]]
def shuffled_rows(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['source_dataset']].append(r)
    result=[]
    for row in rows:
        donors=[r for r in groups[row['source_dataset']] if r['user_key']!=row['user_key']]
        index=int(hashlib.sha256(('shuffle-v2'+row['context_id']).encode()).hexdigest()[:16],16)%len(donors)
        result.append(dict(row,history_categories=donors[index]['history_categories']))
    return result


def metrics_per_user(rows,scores):
    users=defaultdict(list)
    for row,values in zip(rows,scores):
        values=np.asarray(values,float)
        greater=int(np.sum(values[1:]>values[0]));tied=1+int(np.sum(values[1:]==values[0]))
        pair=(np.sum(values[1:]<values[0])+.5*(tied-1))/len(values[1:])
        hit=1/tied if greater==0 else 0.
        ndcg=float(np.mean([1/math.log2(k+1) for k in range(greater+1,greater+tied+1)]))
        users[(row['source_dataset'],row['user_key'])].append([pair,hit,ndcg])
    return {k:np.mean(v,axis=0) for k,v in users.items()}

def checkpoint_digest(checkpoint):
    h=hashlib.sha256()
    files=[checkpoint/'score_head.safetensors',*(checkpoint/'backbone').rglob('*.safetensors'),*(checkpoint/'backbone').glob('*.json')]
    for file in sorted(files):
        h.update(str(file.relative_to(checkpoint)).encode());h.update(file.read_bytes())
    return h.hexdigest()


def metrics(rows,scores):
    users=metrics_per_user(rows,scores);groups=defaultdict(list)
    for (source,user),m in users.items():groups[source].append(m)
    means={s:np.mean(v,axis=0) for s,v in groups.items()}
    mean=np.mean(list(means.values()),axis=0);keys=['pairwise_accuracy','hit_at_1','ndcg']
    return dict(contexts=len(rows),users=len(users),**dict(zip(keys,map(float,mean))),
        per_source={s:dict(users=len(groups[s]),**dict(zip(keys,map(float,v)))) for s,v in means.items()})

def difference(rows,full,other):
    a,b=metrics_per_user(rows,full),metrics_per_user(rows,other);groups=defaultdict(list)
    for (source,user),m in a.items():groups[source].append(m-b[(source,user)])
    arrays=[np.asarray(v) for v in groups.values()];rng=np.random.default_rng(20261130);samples=[]
    for _ in range(5000):samples.append(np.mean([v[rng.integers(0,len(v),len(v))].mean(axis=0) for v in arrays],axis=0))
    points=np.mean([v.mean(axis=0) for v in arrays],axis=0);samples=np.asarray(samples)
    return {name:dict(delta=float(points[i]),ci95=[float(np.quantile(samples[:,i],.025)),float(np.quantile(samples[:,i],.975))])
            for i,name in enumerate(['pairwise_accuracy','hit_at_1','ndcg'])}

