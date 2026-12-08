"""Full-series retrieval, the initial 12-section subset, and annotation concordance."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import time
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import spearmanr
from .brain import ROOT, OUT, LEVELS, B

RANDOM_METHODS = ['profile', 'centered', 'standardized', 'neighbor_agreement', 'entropy_deficit']
METRICS = ['accuracy', 'self_distance', 'pairwise_discrimination', 'reciprocal_midrank']
OLD = ROOT/'data/derived/supporting'

def bank(vectors):
    sizes = np.array([v.shape[1] for v in vectors], np.int32)
    starts = np.r_[0, np.cumsum([v.size for v in vectors])].astype(np.int64)
    flat = np.concatenate([v.ravel() for v in vectors])
    means = np.stack([v.mean(axis=1) for v in vectors], axis=1)
    sds = np.stack([v.std(axis=1) for v in vectors], axis=1)
    centered = np.concatenate([(v-v.mean(axis=1, keepdims=True)).ravel() for v in vectors])
    return flat, centered, starts, sizes, means, sds

@njit(cache=True)
def profile_matrices(ca, oa, ka, ma, sa, cb, ob, kb, mb, sb):
    nr, n = ma.shape
    result = np.empty((3, nr, n, n))
    for i in range(n):
        for j in range(n):
            na, nb = ka[i], kb[j]
            ia = np.empty(na+nb, np.int32)
            ib = np.empty(na+nb, np.int32)
            weights = np.empty(na+nb)
            a, b, previous, nk = 0, 0, 0, 0
            while a < na and b < nb:
                right = min((a+1)*nb, (b+1)*na)
                ia[nk], ib[nk] = a, b
                weights[nk] = (right-previous)/(na*nb)
                nk += 1
                previous = right
                if (a+1)*nb == right:
                    a += 1
                if (b+1)*na == right:
                    b += 1
            for r in range(nr):
                cross = 0.
                for k in range(nk):
                    cross += weights[k]*ca[oa[i]+r*na+ia[k]]*cb[ob[j]+r*nb+ib[k]]
                center = max(0., sa[r, i]**2+sb[r, j]**2-2*cross)
                result[0, r, i, j] = np.sqrt(center+(ma[r, i]-mb[r, j])**2)
                result[1, r, i, j] = np.sqrt(center)
                if sa[r, i] > 1e-12 and sb[r, j] > 1e-12:
                    result[2, r, i, j] = np.sqrt(max(0., 2-2*cross/(sa[r, i]*sb[r, j])))
                elif sa[r, i] <= 1e-12 and sb[r, j] <= 1e-12:
                    result[2, r, i, j] = 0.
                else:
                    result[2, r, i, j] = 1.
    return result

def matrices(a, b):
    return profile_matrices(a[1], a[2], a[3], a[4], a[5], b[1], b[2], b[3], b[4], b[5])

def scores(ds):
    n = ds.shape[-1]
    idx = np.arange(n)
    self_d = ds[:, idx, idx]
    tied = np.isclose(ds, ds.min(axis=2, keepdims=True), atol=1e-12, rtol=1e-10)
    equal = np.isclose(ds, self_d[:, :, None], atol=1e-12, rtol=1e-10)
    other = ~np.eye(n, dtype=bool)[None, :, :]
    closer = ((ds < self_d[:, :, None]) & ~equal & other).sum(axis=2)
    farther = ((ds > self_d[:, :, None]) & ~equal & other).sum(axis=2)
    equals = (equal & other).sum(axis=2)
    return np.stack([tied[:, idx, idx]/tied.sum(axis=2), self_d,
                     (farther+.5*equals)/(n-1), 1/(1+closer+.5*equals)], axis=-1)

def evaluate_repeat(repeat):
    started = time.monotonic()
    samples = sorted(p.stem for p in (OUT/'sections').glob('*.npz'))
    assert len(samples) == 147
    old_samples = sorted(pd.read_csv(OLD/'brain_ranks.csv.gz')['sample'].unique())
    old_idx = np.array([samples.index(s) for s in old_samples])
    vectors, abundance, control, radii = {}, {}, {}, {}
    for side in range(2):
        for l in range(4):
            vectors[side, l], abundance[side, l], control[side, l], radii[side, l] = [], [], [], []
    for sample in samples:
        with np.load(OUT/'sections'/f'{sample}.npz') as z:
            vv, off, cc, rr, abund = z['values'], z['profile_offsets'], z['controls'], z['radii'], z['abundances']
            for side in range(2):
                g = 2*repeat+side
                for l in range(4):
                    a, b = off[g*4+l:g*4+l+2]
                    vectors[side, l].append(vv[:, a:b].copy())
                    abundance[side, l].append(abund[a:b][None, :].copy())
                    control[side, l].append(cc[:, g, l].copy())
                    radii[side, l].append(rr[g])
    banks = {k:bank(v) for k, v in vectors.items()}
    abanks = {k:bank(v) for k, v in abundance.items()}
    control = {k:np.stack(v, axis=1) for k, v in control.items()}
    null_out = np.empty((2, 4, 4, 5, B+1, len(samples), 4))
    old_null_out = np.empty((2, 4, 4, 5, B+1, 12, 4))
    observed_rows, old_rows, summary_rows = [], [], []
    for direction in range(2):
        for la, a in enumerate(LEVELS):
            for lb, b in enumerate(LEVELS):
                x, y = banks[direction, la], banks[1-direction, lb]
                ds = matrices(x, y)
                observed = {}
                for mi, method in enumerate(RANDOM_METHODS):
                    d = ds[mi] if mi < 3 else abs(control[direction, la][:, :, mi-3, None]-control[1-direction, lb][:, None, :, mi-3])
                    outcome = scores(d)
                    old_outcome = scores(d[:, old_idx][:, :, old_idx])
                    null_out[direction, la, lb, mi] = outcome
                    old_null_out[direction, la, lb, mi] = old_outcome
                    observed[method] = (outcome[0], old_outcome[0])
                    averages = outcome.mean(axis=1)
                    for r in range(B+1):
                        summary_rows.append(dict(repeat=repeat, direction=direction, query_level=a,
                            reference_level=b, method=method, randomization=r-1,
                            **dict(zip(METRICS, map(float, averages[r])))))
                ma, mb, sa, sb = x[4][0], y[4][0], x[5][0], y[5][0]
                extras = dict(mean=abs(ma[:, None]-mb[None, :]), sd=abs(sa[:, None]-sb[None, :]),
                    mean_sd=np.hypot(ma[:, None]-mb[None, :], sa[:, None]-sb[None, :]),
                    type_count=abs(x[3][:, None]-y[3][None, :]).astype(float),
                    geometry=abs(np.array(radii[direction, la])[:, None]-np.array(radii[1-direction, lb])[None, :]),
                    ranked_abundance=matrices(abanks[direction, la], abanks[1-direction, lb])[0, 0])
                for method, d in extras.items():
                    observed[method] = (scores(d[None])[0], scores(d[np.ix_(old_idx, old_idx)][None])[0])
                for method, (whole, old) in observed.items():
                    for target, names, outcome in [(observed_rows, samples, whole), (old_rows, old_samples, old)]:
                        for i, sample in enumerate(names):
                            target.append(dict(repeat=repeat, direction=direction, query_level=a,
                                reference_level=b, method=method, sample=sample,
                                **dict(zip(METRICS, map(float, outcome[i])))))
        print(f'Scored repeat={repeat} direction={direction} elapsed={time.monotonic()-started:.1f}', flush=True)
    np.savez_compressed(OUT/f'outcomes_repeat{repeat}.npz', outcomes=null_out, original_subset_outcomes=old_null_out,
                        samples=np.array(samples), original_samples=np.array(old_samples),
                        methods=np.array(RANDOM_METHODS), metrics=np.array(METRICS))
    pd.DataFrame(observed_rows).to_csv(OUT/f'observed_queries_repeat{repeat}.csv.gz', index=False)
    pd.DataFrame(old_rows).to_csv(OUT/f'original_subset_queries_repeat{repeat}.csv.gz', index=False)
    pd.DataFrame(summary_rows).to_csv(OUT/f'ordered_randomizations_repeat{repeat}.csv.gz', index=False)
    return dict(repeat=repeat, seconds=time.monotonic()-started)

def summarize():
    q = pd.concat([pd.read_csv(OUT/f'observed_queries_repeat{r}.csv.gz') for r in range(5)], ignore_index=True)
    q['comparison'] = np.where(q.query_level==q.reference_level, 'within', 'across')
    observed = q.groupby(['method','comparison'])[METRICS].mean().reset_index()
    observed['queries'] = observed.comparison.map({'within':5880, 'across':17640})
    observed.to_csv(OUT/'observed_summary.csv', index=False)
    q.groupby(['query_level','reference_level','method'])[METRICS].mean().reset_index().to_csv(OUT/'ordered_level_summary.csv', index=False)
    q.groupby(['sample','method','comparison'])[METRICS].mean().reset_index().to_csv(OUT/'per_section_summary.csv', index=False)
    q.groupby(['repeat','method','comparison'])[METRICS].mean().reset_index().to_csv(OUT/'split_summary.csv', index=False)
    ss = pd.concat([pd.read_csv(OUT/f'ordered_randomizations_repeat{r}.csv.gz') for r in range(5)], ignore_index=True)
    ss['comparison'] = np.where(ss.query_level==ss.reference_level, 'within', 'across')
    rep = ss.groupby(['method','comparison','randomization'])[METRICS].mean().reset_index()
    rep.to_csv(OUT/'randomization_replicates.csv', index=False)
    rows = []
    for (method, comp), f in rep.groupby(['method','comparison']):
        obs = float(f[f.randomization==-1].accuracy.iloc[0])
        null = f[f.randomization>=0].accuracy
        rows.append(dict(method=method, comparison=comp, observed_accuracy=obs, null_mean=float(null.mean()),
            null_q025=float(null.quantile(.025)), null_q975=float(null.quantile(.975)),
            null_min=float(null.min()), null_max=float(null.max()), randomizations=B,
            null_ge_observed=int((null>=obs-1e-12).sum()), empirical_p_greater=(1+int((null>=obs-1e-12).sum()))/(B+1)))
    pd.DataFrame(rows).to_csv(OUT/'randomization_summary.csv', index=False)
    print('OBSERVED_SUMMARY\n'+observed.pivot(index='method',columns='comparison',values='accuracy').to_string(),flush=True)
    print('RANDOMIZATIONS\n'+pd.DataFrame(rows).to_string(index=False),flush=True)

def full_distances():
    samples = sorted(p.stem for p in (OUT/'sections').glob('*.npz'))
    raw, counts, names, radii = {}, {}, {}, {}
    for sample in samples:
        with np.load(OUT/'sections'/f'{sample}.npz') as z:
            offsets, cnt = z['type_offsets'], z['full_counts']
            for k in [5,10,20]:
                v = z[f'full_I_k{k}']
                for l, level in enumerate(LEVELS):
                    a,b = offsets[l:l+2]
                    raw[sample,k,level] = v[a:b]
                    counts[sample,level] = cnt[a:b]
                    names[sample,level] = z['names_'+level]
                    radii[sample,k] = float(z[f'full_radius_k{k}'])
    rows, ranks, pair_rows = [], [], []
    tri = np.triu_indices(len(samples),1)
    for k, threshold in [(10,10),(5,10),(20,10),(10,5),(10,30),(10,100)]:
        banks = {}
        for level in LEVELS:
            vv=[]
            for sample in samples:
                eligible=counts[sample,level]>=threshold
                v=raw[sample,k,level][eligible]
                vv.append(np.sort(v)[None,:])
                if (k,threshold)==(10,10):
                    ii=np.flatnonzero(eligible)[np.argsort(-v)]
                    for r,j in enumerate(ii):
                        ranks.append(dict(sample=sample,level=level,rank=r+1,K=len(ii),name=names[sample,level][j],count=counts[sample,level][j],I=raw[sample,k,level][j]))
            banks[level]=bank(vv)
        distances={}
        for level in LEVELS:
            bb=banks[level]
            d=matrices(bb,bb)
            for mi,method in enumerate(['profile','centered','standardized']):
                distances[level,method]=d[mi,0][tri]
                if (k,threshold)==(10,10):
                    np.save(OUT/f'full_distances_{level}_{method}.npy',d[mi,0])
        for la,a in enumerate(LEVELS):
            for b in LEVELS[la+1:]:
                for method in ['profile','centered','standardized']:
                    rho=float(spearmanr(distances[a,method],distances[b,method]).statistic)
                    rows.append(dict(k=k,threshold=threshold,level_a=a,level_b=b,method=method,spearman=rho,pairs=len(tri[0])))
        print('Full-section concordance',k,threshold,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'brain_concordance.csv',index=False)
    pd.DataFrame(ranks).to_csv(OUT/'brain_ranks.csv',index=False)
