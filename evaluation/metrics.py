"""Tie-aware, equal-source user-macro metrics and paired user bootstrap."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, math
import numpy as np

def read_rows(root,split):
    rows=[]
    for p in sorted(root.glob(f'*-{split}.jsonl')):
        with p.open() as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows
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


TOPK_CUTOFFS = (1, 3, 5, 10)
TOPK_KEYS = [f'hr_at_{k}' for k in TOPK_CUTOFFS] + [f'ndcg_at_{k}' for k in TOPK_CUTOFFS] + ['mrr_at_5']
LEGACY_KEYS = ['pairwise_accuracy', 'hit_at_1', 'ndcg']


def topk_per_user(rows, scores):
    """One relevant candidate at index 0; average over uniformly broken ties."""
    if len(rows) != len(scores) or not rows:
        raise ValueError('Rows and scores must have equal nonzero lengths')
    users = defaultdict(list)
    for row, values in zip(rows, scores):
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError('Each score vector must contain finite positive/negative scores')
        greater = int(np.sum(values[1:] > values[0]))
        tied = 1 + int(np.sum(values[1:] == values[0]))
        ranks = np.arange(greater + 1, greater + tied + 1, dtype=float)
        hits = [float(np.mean(ranks <= k)) for k in TOPK_CUTOFFS]
        discounts = 1 / np.log2(ranks + 1)
        ndcg = [float(np.mean(np.where(ranks <= k, discounts, 0.))) for k in TOPK_CUTOFFS]
        mrr = float(np.mean(np.where(ranks <= 5, 1 / ranks, 0.)))
        users[(row['source_dataset'], row['user_key'])].append(hits + ndcg + [mrr])
    return {key: np.mean(values, axis=0) for key, values in users.items()}


def combined_per_user(rows, scores):
    topk = topk_per_user(rows, scores)
    legacy = metrics_per_user(rows, scores)
    return {key: np.concatenate([legacy[key], topk[key]]) for key in legacy}


def metrics(rows,scores):
    users=combined_per_user(rows,scores);groups=defaultdict(list)
    for (source,user),m in users.items():groups[source].append(m)
    means={s:np.mean(v,axis=0) for s,v in groups.items()}
    mean=np.mean(list(means.values()),axis=0);keys=LEGACY_KEYS+TOPK_KEYS
    counts=sorted({len(v) for v in scores})
    return dict(candidate_counts=counts,legacy_ndcg_cutoff=counts[0] if len(counts)==1 else None,positive_candidates=1,ranking_scope='sampled_candidates',contexts=len(rows),users=len(users),**dict(zip(keys,map(float,mean))),
        per_source={s:dict(users=len(groups[s]),**dict(zip(keys,map(float,v)))) for s,v in means.items()})

def difference(rows,full,other):
    a,b=combined_per_user(rows,full),combined_per_user(rows,other);groups=defaultdict(list)
    for (source,user),m in a.items():groups[source].append(m-b[(source,user)])
    arrays=[np.asarray(v) for v in groups.values()];rng=np.random.default_rng(20261130);samples=[]
    for _ in range(5000):samples.append(np.mean([v[rng.integers(0,len(v),len(v))].mean(axis=0) for v in arrays],axis=0))
    points=np.mean([v.mean(axis=0) for v in arrays],axis=0);samples=np.asarray(samples)
    return {name:dict(delta=float(points[i]),ci95=[float(np.quantile(samples[:,i],.025)),float(np.quantile(samples[:,i],.975))])
            for i,name in enumerate(LEGACY_KEYS+TOPK_KEYS)}

