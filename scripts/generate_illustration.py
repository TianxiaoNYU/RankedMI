"""Two spatial arrangements with graded profiles and closely matched moments.

This is a constructive information-content example. No biological process or
classification performance is simulated. Geometry, graph and population counts
are identical across the two arrangements in this single worked example.
"""
from pathlib import Path
import argparse
import os
import sys
import tempfile
sys.dont_write_bytecode=True
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(tempfile.gettempdir())/'rankedmi-numba'))
import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'results/recomputed/illustration'
N=1200
K=10
NEIGHBORS=10
RADIUS=.0202
SEED=100
SCENARIOS={'baseline':(.30,.10)}
MAX_TARGET_ERROR=6e-5


TEMPLATE_SOURCE=BASE/'data/derived/survey/six_dataset_ranks.csv.gz'
TEMPLATE_SAMPLES={'A':('Xenium_liver','10-023'),'B':('MERFISH_brain','ABCA-1.027')}


def target_templates():
    measured=pd.read_csv(TEMPLATE_SOURCE);rows=[]
    for family,(cohort,sample) in TEMPLATE_SAMPLES.items():
        selected=measured[(measured.cohort==cohort)&(measured['sample']==sample)].sort_values('rank')
        assert len(selected)==K
        values=selected.I.to_numpy()
        for rank,value in enumerate(values,1):
            rows.append(dict(family=family,population=rank,source_cohort=cohort,source_sample=sample,
                             source_rank=rank,source_I=value,source_mean=values.mean(),source_sd=values.std()))
    return pd.DataFrame(rows)


def targets():
    templates=target_templates()
    shapes={f:templates[templates.family==f].source_I.to_numpy() for f in TEMPLATE_SAMPLES}
    standardized={f:(v-v.mean())/v.std() for f,v in shapes.items()}
    return {s:{f:m+sd*v for f,v in standardized.items()} for s,(m,sd) in SCENARIOS.items()}


def point_cloud(seed):
    rng=np.random.default_rng(seed+20260929)
    all_xy=qmc.PoissonDisk(2,radius=RADIUS,ncandidates=30,rng=rng).fill_space()
    assert len(all_xy)>=N, 'Radius did not produce enough points.'
    xy=all_xy[rng.choice(len(all_xy),N,replace=False)]
    all_centers=qmc.PoissonDisk(2,radius=.18,ncandidates=30,
                              rng=np.random.default_rng(seed+4600)).fill_space()
    assert len(all_centers)>=K
    centers=all_centers[rng.choice(len(all_centers),K,replace=False)]
    _,labels=cKDTree(centers).query(xy)
    permutation=np.random.default_rng(seed+7500).permutation(K)
    labels=permutation[labels].astype(np.int16)
    counts=np.bincount(labels,minlength=K)
    assert counts.min()>=10
    distances,near=cKDTree(xy).query(xy,k=NEIGHBORS+1,workers=1)
    assert np.array_equal(near[:,0],np.arange(N))
    nn=near[:,1:].astype(np.int32)
    indegree=np.bincount(nn.ravel(),minlength=N)
    sources=np.repeat(np.arange(N),NEIGHBORS)
    incoming_sources=sources[np.argsort(nn.ravel(),kind='stable')].astype(np.int32)
    incoming_ptr=np.r_[0,np.cumsum(indegree)].astype(np.int32)
    return xy,labels,nn,indegree,incoming_sources,incoming_ptr


def patch_labels(xy,counts,seed):
    rng=np.random.default_rng(seed+9500)
    all_centers=qmc.PoissonDisk(2,radius=.08,ncandidates=30,rng=rng).fill_space()
    centers=all_centers[rng.choice(len(all_centers),K*4,replace=False)].reshape(K,4,2)
    cost=np.min(cdist(xy,centers.reshape(-1,2),'sqeuclidean').reshape(len(xy),K,4),axis=2)
    # Deterministic global greedy nearest-center assignment with exact quotas.
    # The field is initialized without using any achieved Moran values.
    order=np.argsort(cost,axis=None,kind='stable')
    remaining=counts.copy();labels=np.full(len(xy),-1,np.int16);assigned=0
    for ix in order:
        i,p=divmod(int(ix),K)
        if labels[i]<0 and remaining[p]>0:
            labels[i]=p;remaining[p]-=1;assigned+=1
            if assigned==len(xy):break
    assert assigned==len(xy) and np.array_equal(np.bincount(labels,minlength=K),counts)
    return labels,centers

def sufficient(labels,nn,indegree):
    h=np.bincount(labels,weights=(labels[:,None]==labels[nn]).sum(1),minlength=K)
    d=np.bincount(labels,weights=indegree,minlength=K)
    return h.astype(np.int64),d.astype(np.int64)


def moran(labels,nn,indegree):
    counts=np.bincount(labels,minlength=K);p=counts/len(labels)
    h,d=sufficient(labels,nn,indegree)
    return (h-p*d)/(counts*nn.shape[1]*(1-p))


@njit(cache=True)
def realize(labels,nn,indegree,sources,ptr,h,d,target,rng_seed,max_steps=30000000):
    np.random.seed(rng_seed)
    counts=np.bincount(labels,minlength=len(target));p=counts/len(labels)
    denominator=counts*nn.shape[1]*(1-p)
    scale=2520.0
    errors=((h-p*d)/denominator-target)*scale
    accepted=0
    for it in range(max_steps):
        if it>=500000 and it%5000==0 and np.max(np.abs(errors))/scale<MAX_TARGET_ERROR:
            return labels,h,d,it,accepted,float(np.max(np.abs(errors))/scale)
        u=np.random.randint(len(labels));v=np.random.randint(len(labels))
        a,b=labels[u],labels[v]
        if a==b:continue
        ua=ub=va=vb=adjacent=0
        for j in range(nn.shape[1]):
            lu,lv=labels[nn[u,j]],labels[nn[v,j]]
            ua+=lu==a;ub+=lu==b;va+=lv==a;vb+=lv==b
            adjacent+=(nn[u,j]==v)+(nn[v,j]==u)
        for j in range(ptr[u],ptr[u+1]):
            lab=labels[sources[j]];ua+=lab==a;ub+=lab==b
        for j in range(ptr[v],ptr[v+1]):
            lab=labels[sources[j]];va+=lab==a;vb+=lab==b
        dh_a=va-ua-adjacent;dh_b=ub-vb-adjacent
        dd=indegree[v]-indegree[u]
        ea=(dh_a-p[a]*dd)/denominator[a]*scale
        eb=(dh_b+p[b]*dd)/denominator[b]*scale
        delta=2*errors[a]*ea+ea*ea+2*errors[b]*eb+eb*eb
        temperature=4.0 if it<100000 else (.05 if it<500000 else .0005)
        if it>=5000000 and it%1000000<10000:temperature=.01
        if delta<=0 or np.random.random()<np.exp(-delta/temperature):
            labels[u],labels[v]=b,a
            h[a]+=dh_a;h[b]+=dh_b;d[a]+=dd;d[b]-=dd
            errors[a]+=ea;errors[b]+=eb;accepted+=1
    return labels,h,d,max_steps,accepted,float(np.max(np.abs(errors))/scale)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    output=parser.parse_args().output;output.mkdir(parents=True,exist_ok=True)
    targets_by_family=targets()['baseline']
    xy,base,nn,degree,sources,ptr=point_cloud(SEED)
    counts=np.bincount(base,minlength=K)
    initial_b,centers_b=patch_labels(xy,counts,SEED)
    arrays=dict(coordinates=xy,neighbors=nn,initial_labels=base,initial_B=initial_b,
                patch_centers_B=centers_b,counts=counts)
    rows=[]
    for index,(family,target) in enumerate(targets_by_family.items()):
        initial=base if family=='A' else initial_b
        h,d=sufficient(initial,nn,degree)
        labels,h,d,steps,accepted,residual=realize(initial.copy(),nn,degree,sources,ptr,h,d,target,SEED*100+index)
        values=moran(labels,nn,degree);arrays['baseline_'+family]=labels
        for population,value in enumerate(values):
            rows.append(dict(family=family,population=population+1,cells=int(counts[population]),
                             target_I=float(target[population]),I=float(value)))
        print(f'Sample {family}: mean={values.mean():.6f}, SD={values.std():.6f}',flush=True)
    np.savez_compressed(output/'cloud_100.npz',**arrays)
    pd.DataFrame(rows).to_csv(output/'illustration_profiles.csv',index=False)
    print('Saved the single Figure 1 illustration to',output,flush=True)


if __name__=='__main__':main()
