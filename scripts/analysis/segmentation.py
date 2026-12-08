"""Exact AP-contiguous Wasserstein segmentation."""
import numpy as np

def segment_profiles(distances,K=4,min_sections=10):
 """Exact DP in AP order; cost=sum_{i<j} W2(i,j)^2 / segment size.

 Quantile functions form a Hilbert space, so this is the squared-distance
 dispersion around the segment's Wasserstein barycenter.
 """
 d2=np.asarray(distances)**2;n=len(d2);cost=np.full((n,n+1),np.inf)
 for i in range(n):
  for j in range(i+min_sections,n+1):cost[i,j]=d2[i:j,i:j].sum()/(2*(j-i))
 dp=np.full((K+1,n+1),np.inf);prev=np.zeros((K+1,n+1),int);dp[0,0]=0
 for k in range(1,K+1):
  for j in range(k*min_sections,n+1):
   ids=np.arange((k-1)*min_sections,j-min_sections+1);val=dp[k-1,ids]+cost[ids,j];t=np.argmin(val);dp[k,j]=val[t];prev[k,j]=ids[t]
 assert np.isfinite(dp[K,n])
 end=n;bands=[]
 for k in range(K,0,-1):start=int(prev[k,end]);bands.append((start,end));end=start
 labels=np.zeros(n,int)
 for k,(start,end) in enumerate(bands[::-1],1):labels[start:end]=k
 return labels,float(dp[K,n])

def boundaries(s,labels):
 return [float((s.z.iloc[i-1]+s.z.iloc[i])/2) for i in np.flatnonzero(np.diff(labels))+1]
