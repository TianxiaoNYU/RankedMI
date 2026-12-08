"""Initial 12-section conditional shared-label sensitivity, from separate cell metadata."""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import h5py
import numpy as np
import pandas as pd
from numba import njit
from .spatial import KNNMoran
from .core import make_half,seed
from .brain import read_col
from .evaluate import bank,matrices,scores
ROOT=Path(__file__).resolve().parents[2]
DATA=Path(os.environ.get('RANKEDMI_DATA_DIR',str(ROOT.parent/'Zenodo_inputs')))
OUT=Path(os.environ.get('RANKEDMI_OUTPUT_DIR',str(ROOT/'results/recomputed')))/'shared'
LEVELS=['class','subclass','supertype','cluster']
B=999

@njit(cache=True)
def moran_packed(labels, rows, neighbors, indegrees, starts, counts,
                 eligible, profile_offsets):
    """Integer edge-count Moran calculation for all ten half graphs."""
    result = np.empty(len(eligible), np.float64)
    categories = counts.shape[1]
    for graph in range(10):
        begin, end = starts[graph], starts[graph + 1]
        n = end - begin
        same_edges = np.zeros(categories, np.int64)
        incoming_edges = np.zeros(categories, np.int64)
        for row in range(begin, end):
            focal = rows[row]
            for level in range(4):
                incoming_edges[labels[focal, level]] += indegrees[row]
            for edge in range(10):
                dest = neighbors[row, edge]
                for level in range(4):
                    a = labels[focal, level]
                    if a == labels[dest, level]:
                        same_edges[a] += 1
        for j in range(profile_offsets[graph*4], profile_offsets[(graph+1)*4]):
            a = eligible[j]
            count = counts[graph, a]
            result[j] = (same_edges[a]/(10.*count) - incoming_edges[a]/(10.*n))/(1.-count/n)
    return result


def process_section(sample):
    with h5py.File(DATA/'brain'/(sample+'.h5')) as h:
        xy=np.column_stack([read_col(h,'x'),read_col(h,'y')]).astype(float)
        native=np.column_stack([np.unique(read_col(h,l).astype(str),return_inverse=True)[1] for l in LEVELS]).astype(np.int32)
    n=len(xy);masks=np.stack([make_half(native[:,3],np.random.default_rng(seed('annotation-v8',sample,r))) for r in range(5)])
    signatures=sum(masks[r].astype(np.int32)<<r for r in range(5));blocks=[np.flatnonzero(signatures==b) for b in range(32)]
    offsets=np.r_[0,np.cumsum(native.max(axis=0)+1)].astype(np.int32);labels=native+offsets[:-1]
    rows=[];neighbors=[];indegrees=[];starts=[0];counts=[];eligible=[];profile_offsets=[0]
    for r in range(5):
        for side in range(2):
            ids=np.flatnonzero(masks[r] if side==0 else ~masks[r]);graph=KNNMoran(xy[ids],k=10)
            rows.append(ids);neighbors.append(ids[graph.neighbors]);indegrees.append(np.bincount(graph.neighbors.ravel(),minlength=len(ids)))
            starts.append(starts[-1]+len(ids));counts.append(np.bincount(labels[ids].ravel(),minlength=offsets[-1]))
            for l in range(4):
                full=np.bincount(native[:,l],minlength=offsets[l+1]-offsets[l])
                eligible.extend(np.flatnonzero((full>=10)&(full<n))+offsets[l]);profile_offsets.append(len(eligible))
    args=(np.concatenate(rows).astype(np.int32),np.concatenate(neighbors).astype(np.int32),
          np.concatenate(indegrees).astype(np.int64),np.array(starts,np.int64),np.stack(counts).astype(np.int64),
          np.array(eligible,np.int32),np.array(profile_offsets,np.int64))
    values=np.empty((B+1,len(eligible)));values[0]=moran_packed(labels,*args)
    for r in range(B):
        rng=np.random.default_rng(seed('overlap-shared-v1',sample,r));order=np.arange(n)
        for ids in blocks:order[ids]=rng.permutation(ids)
        values[r+1]=moran_packed(labels[order],*args)
    for a,b in zip(profile_offsets[:-1],profile_offsets[1:]):values[:,a:b].sort(axis=1)
    np.savez_compressed(OUT/'sections'/(sample+'.npz'),values=values,profile_offsets=profile_offsets)
    return {'sample':sample,'cells':n}


def compute(workers=3):
    samples=sorted(pd.read_csv(ROOT/'data/derived/supporting/brain_ranks.csv.gz')['sample'].unique())
    assert len(samples)==12;(OUT/'sections').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(process_section,s) for s in samples]
        for f in as_completed(futures):print('Shared-label section',f.result(),flush=True)
    stored={}
    for sample in samples:
        with np.load(OUT/'sections'/(sample+'.npz')) as z:stored[sample]=(z['values'],z['profile_offsets'])
    total=np.zeros((3,B+1,2,4))
    for r in range(5):
        banks={}
        for side in range(2):
            for l in range(4):
                vectors=[]
                for sample in samples:
                    values,offsets=stored[sample];a,b=offsets[(2*r+side)*4+l:(2*r+side)*4+l+2];vectors.append(values[:,a:b])
                banks[side,l]=bank(vectors)
        for direction in range(2):
            for a in range(4):
                for b in range(4):
                    ds=matrices(banks[direction,a],banks[1-direction,b]);comp=int(a!=b)
                    for method in range(3):total[method,:,comp]+=scores(ds[method]).mean(axis=1)/(40 if comp==0 else 120)
        print('Shared-label scoring split',r+1,flush=True)
    rows=[]
    for method,name in enumerate(['profile','centered','standardized']):
        for comp,label in enumerate(['within','across']):
            null=total[method,1:,comp,0];obs=total[method,0,comp,0]
            rows.append(dict(method=name,comparison=label,scheme='shared_overlap_strata_999',observed_accuracy=obs,
                randomizations=B,null_mean=null.mean(),null_q025=np.quantile(null,.025),null_q975=np.quantile(null,.975),
                empirical_p_greater=(1+int((null>=obs-1e-12).sum()))/(B+1)))
    result=pd.DataFrame(rows);result.to_csv(OUT/'pooled_comparison.csv',index=False)
    print(result.to_string(index=False),flush=True)
