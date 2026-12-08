"""Memory-bounded row-stochastic kNN Moran and exact empirical W2 distance."""
import numpy as np
from scipy.spatial import cKDTree


class KNNMoran:
    def __init__(self,xy,groups=None,k=10):
        xy=np.asarray(xy,float);self.n=len(xy);self.k=k
        groups=np.zeros(self.n,dtype=int) if groups is None else np.asarray(groups)
        self.neighbors=np.empty((self.n,k),dtype=np.int32)
        self.kth_distance=np.empty(self.n,dtype=np.float32)
        for group in np.unique(groups):
            indices=np.flatnonzero(groups==group)
            if len(indices)<=k:raise ValueError('Every field must contain more than k cells.')
            tree=cKDTree(xy[indices])
            for start in range(0,len(indices),200000):
                local=np.arange(start,min(start+200000,len(indices)))
                dist,ids=tree.query(xy[indices[local]],k=k+1,workers=1)
                order=np.argsort(ids==local[:,None],axis=1,kind='stable')[:,:k]
                neighbors=np.take_along_axis(ids,order,axis=1)
                self.neighbors[indices[local]]=indices[neighbors]
                self.kth_distance[indices[local]]=np.take_along_axis(dist,order,axis=1)[:,-1]
        assert not np.any(self.neighbors==np.arange(self.n)[:,None])
        self.in_weight=np.bincount(self.neighbors.ravel(),minlength=self.n)/k

    def __call__(self,labels,K=None):
        labels=np.asarray(labels,dtype=np.int32)
        K=int(labels.max()+1) if K is None else K
        count=np.bincount(labels,minlength=K);p=count/self.n
        hom=np.zeros(K)
        for start in range(0,self.n,200000):
            stop=min(start+200000,self.n);x=labels[start:stop]
            row_hom=(labels[self.neighbors[start:stop]]==x[:,None]).mean(axis=1)
            hom+=np.bincount(x,weights=row_hom,minlength=K)
        destination=np.bincount(labels,weights=self.in_weight,minlength=K)/self.n
        with np.errstate(divide='ignore',invalid='ignore'):
            return (hom/count-destination)/(1-p)


def w2_squared(a,b):
    a=np.sort(np.asarray(a,float));b=np.sort(np.asarray(b,float))
    if not len(a) or not len(b) or not (np.isfinite(a).all() and np.isfinite(b).all()):return np.nan
    if len(a)==len(b):return float(np.mean((a-b)**2))
    knots=np.unique(np.r_[np.arange(len(a)+1)/len(a),np.arange(len(b)+1)/len(b)])
    middle=(knots[1:]+knots[:-1])/2
    delta=a[np.minimum((middle*len(a)).astype(int),len(a)-1)]-b[np.minimum((middle*len(b)).astype(int),len(b)-1)]
    return float(np.sum(np.diff(knots)*delta**2))


def decomposition(a,b):
    mean=float(np.mean(a)-np.mean(b))
    shape=w2_squared(np.asarray(a)-np.mean(a),np.asarray(b)-np.mean(b))
    full=w2_squared(a,b)
    assert np.isclose(full,mean**2+shape,atol=1e-11)
    return {'profile_W2':float(np.sqrt(full)),'mean_difference':abs(mean),'shape_W2':float(np.sqrt(max(shape,0)))}


def permute_within(labels,blocks,rng,fraction=1.):
    out=labels.copy()
    for ids in blocks:
        selected=ids if fraction==1 else rng.choice(ids,int(round(len(ids)*fraction)),replace=False)
        out[selected]=rng.permutation(out[selected])
    return out


def half_mask(labels,groups,rng):
    mask=np.zeros(len(labels),bool)
    strata=groups*(int(labels.max())+1)+labels
    order=np.argsort(strata,kind='stable');bounds=np.r_[0,np.flatnonzero(np.diff(strata[order]))+1,len(order)]
    for a,b in zip(bounds[:-1],bounds[1:]):
        ids=order[a:b];n=len(ids)//2+(int(rng.integers(2)) if len(ids)%2 else 0)
        mask[rng.choice(ids,n,replace=False)]=True
    return mask
