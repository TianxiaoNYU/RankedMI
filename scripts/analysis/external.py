"""SPATCH comparisons of native spatial population profiles."""
from pathlib import Path
from itertools import permutations, combinations
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE
import os,h5py
OUT=Path(os.environ.get('RANKEDMI_OUTPUT_DIR',str(BASE/'results/recomputed')))/'external'
DATA=Path(os.environ.get('RANKEDMI_DATA_DIR',str(BASE.parent/'Zenodo_inputs')))
from .spatial import KNNMoran
from .core import representation,distance,METHODS
from .brain import read_col


def score(row,correct):
    row=np.asarray(row)
    tied=np.isclose(row,row.min(),atol=1e-12,rtol=1e-10)
    target=float(row[correct])
    other=np.delete(row,correct)
    equal=np.isclose(other,target,atol=1e-12,rtol=1e-10)
    closer=(other<target)&~equal
    farther=(other>target)&~equal
    return dict(accuracy=float(tied[correct]/tied.sum()),
                pairwise_discrimination=float((farther.sum()+.5*equal.sum())/len(other)),
                reciprocal_midrank=float(1/(1+closer.sum()+.5*equal.sum())),
                self_distance=target,other_median=float(np.median(other)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    meta=[dict(m,kind=m['modality']) for m in json.loads((DATA/'input_manifest.json').read_text())['files'] if m['kind']=='spatch']
    order=pd.read_csv(BASE/'data/derived/external/external_samples.csv.gz')['sample'].drop_duplicates().tolist()
    meta=sorted(meta,key=lambda m:order.index(m['sample']))
    assert len(meta)==18
    profiles={}
    type_rows,sample_rows,rank_rows,audit=[],[],[],[]
    for m in meta:
        sample=m['sample']
        with h5py.File(DATA/m['file']) as z:
            xy=z['xy'][:];names=read_col(z,'annotation').astype(str)
            valid=np.isfinite(xy).all(axis=1)&~np.isin(names,['','nan','None'])
            quality=read_col(z,'high_quality')==1 if 'high_quality' in z['obs'] else np.ones(len(names),bool)
            common=read_col(z,'codex_common')==1
            assert common.any()
        audit.append(dict(sample=sample,source_n=len(names),invalid=int((~valid).sum()),
                          retained_quality=int((valid&quality).sum()),
                          retained_common=int((valid&quality&common).sum())))
        for mode,mask in [('full',valid&quality),('common',valid&quality&common)]:
            coords=xy[mask];labels=names[mask]
            unique,codes=np.unique(labels,return_inverse=True)
            counts=np.bincount(codes);eligible=(counts>=10)&(counts<len(labels))
            for k in [5,10,20]:
                graph=KNNMoran(coords,k=k)
                values=graph(codes)
                assert np.isfinite(values[eligible]).all()
                radius=float(np.median(graph.kth_distance))
                rep=representation(values[eligible],counts[eligible]/counts.sum(),radius)
                profiles[sample,mode,k]=rep
                row=dict(sample=sample,tissue=m['tissue'],platform=m['platform'],kind=m['kind'],
                         mode=mode,k=k,n=len(labels),native_K=len(unique),K=int(eligible.sum()),
                         cell_coverage=float(counts[eligible].sum()/len(labels)),
                         mean_I=float(values[eligible].mean()),sd_I=float(values[eligible].std()),
                         radius=radius,partition='confirmation' if m['tissue']=='OV' else 'discovery')
                sample_rows.append(row)
                for i,name in enumerate(unique):
                    type_rows.append(dict(**{t:row[t] for t in ['sample','tissue','platform','kind','mode','k']},
                                          name=name,count=int(counts[i]),I=float(values[i]),eligible=bool(eligible[i])))
                order=np.flatnonzero(eligible)[np.argsort(-values[eligible])]
                for r,i in enumerate(order):
                    rank_rows.append(dict(sample=sample,mode=mode,k=k,rank=r+1,K=len(order),
                                          name=unique[i],I=float(values[i])))
            print(sample,mode,len(labels),int(eligible.sum()),flush=True)
    S=pd.DataFrame(sample_rows);S.to_csv(OUT/'external_samples.csv',index=False)
    pd.DataFrame(type_rows).to_csv(OUT/'external_types.csv',index=False)
    pd.DataFrame(rank_rows).to_csv(OUT/'external_ranks.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'external_qc.csv',index=False)
    pairs,queries=[],[]
    for mode in ['full','common']:
        for k in [5,10,20]:
            sf=S[(S['mode']==mode)&(S.k==k)]
            for method in METHODS:
                for a,b in combinations(sf['sample'],2):
                    pairs.append(dict(mode=mode,k=k,method=method,sample_a=a,sample_b=b,
                                      distance=distance(profiles[a,mode,k],profiles[b,mode,k],method)))
            platforms=sorted(sf.platform.unique())
            rna=sf[sf.kind=='transcriptome'];codex=sf[sf.kind=='proteome']
            tasks=[]
            for a,b in permutations(platforms,2):
                tasks.append(('RNA_to_RNA',rna[rna.platform==a],rna[rna.platform==b]))
            tasks.extend([('RNA_to_CODEX',rna,codex),('CODEX_to_RNA',codex,rna)])
            for task,qrows,rrows in tasks:
                rrows=rrows.sort_values('sample').reset_index(drop=True)
                for q in qrows.itertuples():
                    target=(rrows.tissue==q.tissue)
                    if task!='RNA_to_RNA':target=target&(rrows.platform==q.platform)
                    correct=int(np.flatnonzero(target)[0])
                    for method in METHODS:
                        ds=np.array([distance(profiles[q.sample,mode,k],profiles[r.sample,mode,k],method)
                                     for r in rrows.itertuples()])
                        tied=np.isclose(ds,ds.min(),atol=1e-12,rtol=1e-10)
                        same_tissue=(rrows.tissue==q.tissue).to_numpy()
                        queries.append(dict(task=task,mode=mode,k=k,method=method,query=q.sample,
                                            tissue=q.tissue,partition=q.partition,query_platform=q.platform,
                                            reference_platform='all' if task!='RNA_to_RNA' else rrows.platform.iloc[0],
                                            candidates=len(rrows),**score(ds,correct),
                                            tissue_accuracy=float(tied[same_tissue].sum()/tied.sum())))
    pd.DataFrame(pairs).to_csv(OUT/'external_pair_distances.csv',index=False)
    Q=pd.DataFrame(queries);Q.to_csv(OUT/'external_queries.csv',index=False)
    metrics=['accuracy','tissue_accuracy','pairwise_discrimination','reciprocal_midrank']
    Q.groupby(['task','mode','k','method'])[metrics].mean().to_csv(OUT/'external_benchmark.csv')
    Q.groupby(['task','mode','k','partition','method'])[metrics].mean().to_csv(OUT/'external_confirmation.csv')
    primary=Q[(Q.k==10)&(((Q.task=='RNA_to_RNA')&(Q['mode']=='full'))|((Q.task!='RNA_to_RNA')&(Q['mode']=='common')))]
    print(primary.groupby(['task','method'])[metrics].mean().round(3).to_string())
    (OUT/'external_summary.json').write_text(json.dumps(dict(sources=len(meta),
        source_cells=int(pd.DataFrame(audit).source_n.sum()),
        quality_cells=int(pd.DataFrame(audit).retained_quality.sum()),
        common_cells=int(pd.DataFrame(audit).retained_common.sum()),queries=len(Q)),indent=2)+'\n')


if __name__=='__main__':main()
