"""Recompute the six-dataset survey from separate metadata-only inputs."""
from pathlib import Path
import hashlib,json
import h5py
import numpy as np
import pandas as pd
from .spatial import KNNMoran
from .brain import read_col

def compute(data_dir,output,sample=None):
    repo=Path(__file__).resolve().parents[2];out=Path(output)/'survey';out.mkdir(parents=True,exist_ok=True)
    inventory=pd.read_csv(repo/'data/derived/survey/six_dataset_samples.csv.gz')
    manifest=json.loads((Path(data_dir)/'input_manifest.json').read_text())['files']
    lookup={(r.get('cohort'),r['sample']):r for r in manifest if r['kind'] in ['survey','brain']}
    samples=[];types=[];ranks=[]
    for row in inventory.itertuples():
        if sample and row.sample!=sample:continue
        key=row.cohort+'__'+row.sample;m=lookup[row.cohort,row.sample]
        with h5py.File(Path(data_dir)/m['file']) as h:
            frame=pd.DataFrame({'x':read_col(h,'x'),'y':read_col(h,'y'),
                'cell_type':read_col(h,'class' if row.cohort=='MERFISH_brain' else 'cell_type',missing=True)})
            frame['field']=read_col(h,'field') if 'field' in h['obs'] else 'section'
        valid=frame.cell_type.notna()&np.isfinite(frame[['x','y']].to_numpy(float)).all(axis=1)
        valid &= ~frame.cell_type.astype(str).str.strip().str.lower().isin(['unlabeled','unlabelled','unknown','nan','none'])
        frame=frame.loc[valid].reset_index(drop=True)
        field_n=frame.groupby('field').size();frame=frame.loc[~frame.field.isin(field_n[field_n<=21].index)].reset_index(drop=True)
        names,labels=np.unique(frame.cell_type.astype(str),return_inverse=True)
        _,groups=np.unique(frame.field.astype(str),return_inverse=True)
        counts=np.bincount(labels);eligible=(counts>=10)&(counts<len(frame));graph=KNNMoran(frame[['x','y']].to_numpy(float),groups,k=10)
        values=graph(labels);rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
        blocks=[np.flatnonzero(groups==g) for g in np.unique(groups)];null=np.empty((199,len(names)))
        for b in range(199):
            shuffled=labels.copy()
            for ids in blocks:shuffled[ids]=rng.permutation(shuffled[ids])
            null[b]=graph(shuffled)
        order=np.flatnonzero(eligible)[np.argsort(-values[eligible])]
        sorted_null=np.sort(null[:,eligible],axis=1)[:,::-1]
        summary=dict(cohort=row.cohort,sample=row.sample,n=len(frame),native_K=len(names),K=int(eligible.sum()),
            type_coverage=float(eligible.mean()),cell_coverage=float(counts[eligible].sum()/len(frame)),
            mean_I=float(values[eligible].mean()),sd_I=float(values[eligible].std()),max_I=float(values[eligible].max()),
            min_I=float(values[eligible].min()),median_10nn_distance=float(np.median(graph.kth_distance)),
            p_mean=float((1+(sorted_null.mean(axis=1)>=values[eligible].mean()).sum())/200))
        samples.append(summary)
        for j,name in enumerate(names):types.append(dict(cohort=row.cohort,sample=row.sample,name=name,count=int(counts[j]),I=float(values[j]),eligible=bool(eligible[j])))
        for rank,j in enumerate(order):ranks.append(dict(cohort=row.cohort,sample=row.sample,rank=rank+1,K=len(order),fraction_left=rank/len(order),fraction_right=(rank+1)/len(order),name=names[j],I=float(values[j]),null_median=float(np.median(sorted_null[:,rank])),null_lo=float(np.quantile(sorted_null[:,rank],.025)),null_hi=float(np.quantile(sorted_null[:,rank],.975))))
        (out/'nulls').mkdir(exist_ok=True);np.savez_compressed(out/'nulls'/f'{key}.npz',I=values,counts=counts,names=names,null=null)
        print('Survey',key,len(frame),flush=True)
    for name,rows in [('samples',samples),('types',types),('ranks',ranks)]:pd.DataFrame(rows).to_csv(out/f'six_dataset_{name}.csv',index=False)

