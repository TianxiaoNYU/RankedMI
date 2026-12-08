"""Recompute the regional brain atlas from separately stored millimeter coordinates."""
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd
from .spatial import KNNMoran
from .brain import read_col
from .evaluate import bank,matrices
from .segmentation import segment_profiles,boundaries

def compute(data_dir,output):
    repo=Path(__file__).resolve().parents[2];out=Path(output)/'axis';out.mkdir(parents=True,exist_ok=True)
    metadata=pd.read_csv(repo/'data/derived/axis/sections.csv.gz').query('k==10 and min_cells==10').set_index('section')
    records=[];class_rows=[];profiles={};counts_by_section={}
    for i,path in enumerate(sorted((Path(data_dir)/'brain').glob('*.h5'))):
        name='Zhuang-'+path.stem
        with h5py.File(path) as h:
            xy=h['axis_xy_mm'][:];z=float(read_col(h,'z')[0]);classes,labels=np.unique(read_col(h,'class'),return_inverse=True)
        counts=np.bincount(labels);counts_by_section[name]=dict(zip(classes,counts))
        for k in [5,10,20]:
            graph=KNNMoran(xy,k=k);values=graph(labels,len(classes))
            for threshold in [10,30]:
                eligible=(counts>=threshold)&(counts<len(labels));v=values[eligible]
                profiles[name,k,threshold]=np.sort(v)[::-1]
                records.append(dict(section=name,z=z,k=k,min_cells=threshold,n_cells=len(labels),n_raw=int(metadata.loc[name,'n_raw']),
                    K=len(v),mean_I=v.mean(),sd_I=v.std(),fraction_over_05=float(np.mean(v>.5)),median_neighbor_distance=float(np.median(graph.kth_distance))))
            if k==10:
                class_rows += [dict(section=name,z=z,population=c,n=int(n),I=float(v),eligible=bool(n>=10)) for c,n,v in zip(classes,counts,values)]
        if i%25==0:print('Regional brain',i+1,'/147',flush=True)
    table=pd.DataFrame(records).sort_values(['k','min_cells','z','section']);table.to_csv(out/'sections.csv',index=False)
    values=pd.DataFrame(class_rows);values.to_csv(out/'class_values.csv',index=False)
    primary=table.query('k==10 and min_cells==10').sort_values(['z','section']).reset_index(drop=True)
    names=primary.section.tolist();distances={}
    for k in [5,10,20]:
        for threshold in [10,30]:
            bb=bank([profiles[name,k,threshold][None,::-1].copy() for name in names]);ds=matrices(bb,bb)
            for i,mode in enumerate(['full','centered','standardized']):
                d=ds[i,0];np.fill_diagonal(d,0);distances[k,threshold,mode]=d
                if (k,threshold)==(10,10):np.save(out/(mode+'_distances.npy'),d)
    labels,cost=segment_profiles(distances[10,10,'centered']);primary['AP_region']=labels
    eligible=values[values.eligible]
    leading=eligible.sort_values('I',ascending=False).groupby('section').first().population
    primary['leading_population']=primary.section.map(leading)
    primary['cerebellar_fraction']=primary.apply(lambda r:sum(counts_by_section[r.section].get(c,0) for c in ['28 CB GABA','29 CB Glut'])/r.n_cells,axis=1)
    primary.to_csv(out/'ap_regions.csv',index=False)
    np.savez_compressed(out/'profiles.npz',**{name:profiles[name,10,10] for name in names})
    np.savez_compressed(out/'sensitivity_profiles.npz',**{f'{name}__{k}__{t}':profiles[name,k,t] for name in names for k in [5,10,20] for t in [10,30]})
    q=(np.arange(400)+.5)/400;rows=[]
    for group in range(1,5):
        curves=np.stack([profiles[name,10,10][np.minimum((q*len(profiles[name,10,10])).astype(int),len(profiles[name,10,10])-1)] for name in primary.loc[primary.AP_region.eq(group),'section']])
        for j,rank in enumerate(q):rows.append(dict(AP_region=group,fractional_rank=rank,median=np.median(curves[:,j]),q25=np.quantile(curves[:,j],.25),q75=np.quantile(curves[:,j],.75)))
    pd.DataFrame(rows).to_csv(out/'ap_region_rank_curves.csv',index=False)
    sensitivity=[]
    for mode in ['full','centered','standardized']:
        for minimum in [10,15,20]:
            ll,c=segment_profiles(distances[10,10,mode],min_sections=minimum);cuts=boundaries(primary,ll)
            sensitivity.append(dict(descriptor=mode,k=10,min_cells=10,min_sections=minimum,cut1=cuts[0],cut2=cuts[1],cut3=cuts[2],dispersion=c))
    for k in [5,10,20]:
        for threshold in [10,30]:
            ll,c=segment_profiles(distances[k,threshold,'centered']);cuts=boundaries(primary,ll)
            sensitivity.append(dict(descriptor='centered',k=k,min_cells=threshold,min_sections=10,cut1=cuts[0],cut2=cuts[1],cut3=cuts[2],dispersion=c))
    pd.DataFrame(sensitivity).to_csv(out/'ap_segmentation_sensitivity.csv',index=False)
    (out/'ap_region_record.json').write_text(json.dumps({'method':'Exact AP-contiguous Wasserstein segmentation','groups':4,'minimum_sections':10,'boundary_midpoints_mm':boundaries(primary,labels),'dispersion':cost,'single_mouse':True},indent=2)+'\n')

