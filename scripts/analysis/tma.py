"""Tissue microarray benchmark behind Supplementary Fig. 6 and Supplementary Table 7.

Data: the processed sections of an FFPE benchmark of Xenium, CosMx and MERSCOPE on three tissue microarrays
(tTMA1: seven carcinoma types from 37 patients, with tumor and adjacent normal cores; tTMA2: 19 tumor types;
nTMA: 16 normal tissues), with the core annotations of its Source Data (Fig. 1).

Each section is clustered on its own (k-means with 12, 20 or 30 clusters on 30 principal components of
log-normalized counts), so no cluster is matched between sections or depths. Every core with at least 200 cells
gets a ranked profile (10-nearest-neighbour graph, populations of at least 10 cells). Groups of cores are compared
with the group test of the rankedmi package: tumor against adjacent normal cores of the same patients, tumor cores of
one patient against those of other patients with the same cancer type, and tissue types. Across sections, the
per-patient tumor-normal differences are correlated, patients and tissue types are matched through their
barycenters, and single cores are matched for completeness.
"""
from pathlib import Path
import io
import itertools
import json
import sys
import tempfile
import time
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SRC = Path(__file__).resolve().parents[2]/'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
import rankedmi as rmi  # noqa: E402

DEPTHS = (12, 20, 30)
K, MIN_CELLS, MIN_CORE, MIN_COUNTS = 10, 10, 200, 10
COMPONENTS, FIT_CELLS = 30, 40000
MIN_SECTION_CELLS = 20000
PERMUTATIONS = 999
CONTROLS = 'Blank|NegPrb|Negative|SystemControl|NegControl|Unassigned|antisense|BLANK'
GRID = (np.arange(200)+.5)/200
PLATFORM = {'xenium': 'Xenium', 'cosmx': 'CosMx', 'merscope': 'MERSCOPE'}
PANEL = {'breast': 'breast', 'lung': 'lung', 'panhuman': 'multi-tissue', 'multitissue': ''}
TTMA1 = {'BlC': 'Bladder', 'BrC': 'Breast', 'CRC': 'Colorectal', 'HNSCC': 'Head and neck', 'Mel': 'Melanoma',
         'NSCLC': 'Lung', 'OvC': 'Ovarian'}
DEPTH_PAIRS = [(12, 12), (20, 20), (30, 30), (12, 30), (30, 12)]


def section_info(name):
    year, platform, panel, array = name.split('_')
    label = ' '.join(x for x in [PLATFORM[platform], PANEL[panel], year] if x)
    return dict(section=name, array=array, platform=PLATFORM[platform], panel=PANEL[panel] or '1k', year=int(year),
                label=label)


# ---------------------------------------------------------------------------------------------------- inputs
def core_metadata(source_zip):
    """Core annotations from the Source Data of the benchmark (Fig. 1): array, core, type, tumor, patient."""
    with zipfile.ZipFile(source_zip) as z:
        book = pd.ExcelFile(io.BytesIO(z.read('Fig_1.xlsx')))
        t1, t2, tn = (book.parse(s) for s in ['tTMA1_metadata', 'tTMA2_metadata', 'nTMA_metadata'])
    t1.columns = ['core', 'code', 'tumor', 'patient', 'pdl1', 'row', 'column']
    t1['type'] = t1.code.map(TTMA1).fillna(t1.code)
    t1['patient'] = [f'{c}-{int(p)}' if p == p else np.nan for c, p in zip(t1.code, t1.patient)]
    t2.columns = ['core', 'code', 'extra', 'patient', 'row', 'column']
    t2['type'] = [c if e != e else f'{c} ({e})' for c, e in zip(t2.code, t2.extra)]
    t2['patient'] = [f'{c}-{int(p)}' if p == p else np.nan for c, p in zip(t2.type, t2.patient)]
    t2['tumor'] = np.nan
    tn.columns = ['core', 'type', 'row', 'column']
    tn['patient'], tn['tumor'] = np.nan, np.nan
    frames = []
    for array, t in [('tTMA1', t1), ('tTMA2', t2), ('nTMA', tn)]:
        t = t.assign(array=array, core=t.core.astype(int).astype(str))
        t['marker'] = t.type.str.startswith('Marker') | (t.get('code', t.type) == 'Marker')
        frames.append(t[['array', 'core', 'type', 'tumor', 'patient', 'marker']])
    return pd.concat(frames, ignore_index=True)


def cluster_section(h5ad):
    """Independent clustering of one section: cells with at least 10 counts, log-normalized counts scaled per gene,
    30 principal components fitted on 40,000 cells, and k-means with 12, 20 and 30 clusters."""
    import h5py
    from sklearn.cluster import MiniBatchKMeans
    f = h5py.File(h5ad, 'r')

    def cat(k):
        g = f['obs'][k]
        return g['categories'].asstr()[:][g['codes'][:]]
    core = cat('core')
    xy = f['obsm']['spatial'][:]
    genes = f['var']['_index'].asstr()[:]
    keep = ~pd.Series(genes).str.contains(CONTROLS, case=False).to_numpy()
    X = f['X']
    n = X.shape[0]
    counts = np.zeros(n)
    for s in range(0, n, 50000):
        counts[s:s+50000] = X[s:s+50000][:, keep].sum(1)
    ok = (counts >= MIN_COUNTS) & (core != 'nan')
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(ok)
    sub = np.sort(rng.choice(idx, min(FIT_CELLS, len(idx)), replace=False))

    def norm(block, cnt):
        b = block[:, keep].astype(np.float32)
        return np.log1p(b/np.maximum(cnt[:, None], 1)*100)
    S = norm(X[sub], counts[sub])
    mu, sd = S.mean(0), S.std(0)+1e-6
    Z = np.clip((S-mu)/sd, -10, 10)
    _, _, Vt = np.linalg.svd(Z-Z.mean(0), full_matrices=False)
    P = Vt[:COMPONENTS].T
    pcs = np.zeros((len(idx), COMPONENTS), np.float32)
    for s in range(0, len(idx), 50000):
        ii = idx[s:s+50000]
        lo, hi = ii[0], ii[-1]+1
        pcs[s:s+len(ii)] = (np.clip((norm(X[lo:hi][ii-lo], counts[ii])-mu)/sd, -10, 10)-Z.mean(0))@P
    out = pd.DataFrame(dict(core=core[idx], x=xy[idx, 0], y=xy[idx, 1], counts=counts[idx]))
    for k in DEPTHS:
        km = MiniBatchKMeans(n_clusters=k, batch_size=20000, n_init=3, random_state=0).fit(pcs)
        out[f'k{k}'] = km.labels_.astype(np.int16)
    f.close()
    return out, dict(cells=int(n), kept=int(len(idx)), genes=int(keep.sum()))


def section_profiles(cells, name):
    """Ranked profiles (Moran's I) and sorted population fractions of every core with at least 200 cells."""
    rows, cores = [], []
    for core, g in cells.groupby('core', sort=False):
        if len(g) < MIN_CORE:
            continue
        xy = g[['x', 'y']].to_numpy()
        w = rmi.knn_graph(xy, k=K)
        for d in DEPTHS:
            lab = g[f'k{d}'].to_numpy()
            try:
                p = rmi.profile(labels=lab, graph=w, min_cells=MIN_CELLS)
            except ValueError:
                continue
            frac = np.sort(np.bincount(pd.factorize(lab)[0])/len(lab))[::-1]
            cores.append(dict(section=name, depth=d, core=str(core), cells=len(g), K=p.K, mean=p.mean, sd=p.sd,
                              concentration=rmi.concentration(p)))
            rows += [(name, d, str(core), 'moran', r+1, v) for r, v in enumerate(p.values)]
            rows += [(name, d, str(core), 'fraction', r+1, v) for r, v in enumerate(frac)]
    values = pd.DataFrame(rows, columns=['section', 'depth', 'core', 'kind', 'rank', 'value'])
    return pd.DataFrame(cores), values


def load(derived):
    """{(section, depth): {core: dict(values, frac, cells, mean)}} from the derived tables."""
    derived = Path(derived)
    cores = pd.read_csv(derived/'cores.csv.gz', dtype={'core': str})
    values = pd.read_csv(derived/'core_profiles.csv.gz', dtype={'core': str})
    P = {}
    for (s, d, c, kind), g in values.groupby(['section', 'depth', 'core', 'kind'], sort=False):
        P.setdefault((s, d), {}).setdefault(c, {})['values' if kind == 'moran' else 'frac'] = g.value.to_numpy()
    for r in cores.itertuples():
        P[(r.section, r.depth)][r.core].update(cells=r.cells, mean=r.mean, sd=r.sd)
    return P, cores


# ---------------------------------------------------------------------------------------------------- helpers
def embed(items, kind='profile'):
    """Euclidean embedding whose distances are exact W2 (profile, composition) or (mean, SD) distances."""
    if kind == 'mean_sd':
        return np.array([[np.mean(v['values']), np.std(v['values'])] for v in items])
    Q, w = rmi.quantile_matrix([v['values' if kind == 'profile' else 'frac'] for v in items], 'full')
    return Q*np.sqrt(w)


def cdist(A, B):
    return np.sqrt(np.clip((A**2).sum(1)[:, None]+(B**2).sum(1)[None]-2*A@B.T, 0, None))


def truth_ranks(D):
    """Rank of the diagonal entry in each row of D (1 = nearest; ties share the mean rank)."""
    own = np.diag(D)[:, None]
    return 1+(D < own).sum(1)+.5*((D == own).sum(1)-1)


def mantel(DA, DB, permutations=PERMUTATIONS, seed=0):
    """Spearman correlation of two distance matrices over the same items, with a permutation P value."""
    iu = np.triu_indices(len(DA), 1)

    def ranks(D):
        R = np.zeros_like(D, dtype=float)
        R[iu] = rankdata(D[iu])
        return R+R.T
    a = ranks(DA)[iu]
    a = (a-a.mean())/a.std()
    RB = ranks(DB)

    def corr(p):
        b = RB[p][:, p][iu]
        return float(np.mean(a*(b-b.mean())/b.std()))
    r = corr(np.arange(len(DB)))
    rng = np.random.default_rng(seed)
    null = np.array([corr(rng.permutation(len(DB))) for _ in range(permutations)])
    return r, float((1+np.sum(null >= r-1e-12))/(1+permutations))


def dispersion_null(X, groups, strata=None, permutations=PERMUTATIONS, seed=0):
    """Share of the total dispersion between group barycenters, observed and averaged over label permutations
    (within strata when given, as in the group test)."""
    Xc = X-X.mean(0)
    G = Xc@Xc.T
    types, y = np.unique(groups, return_inverse=True)
    nt = np.bincount(y)
    rng = np.random.default_rng(seed)
    blocks = [np.arange(len(y))] if strata is None else [np.flatnonzero(np.asarray(strata) == s) for s in np.unique(strata)]

    def shuffle():
        lab = y.copy()
        for b in blocks:
            lab[b] = rng.permutation(lab[b])
        return lab
    Y = np.vstack([y]+[shuffle() for _ in range(permutations)])
    onehot = np.zeros((len(Y), len(y), len(types)))
    onehot[np.arange(len(Y))[:, None], np.arange(len(y))[None], Y] = 1
    stats = (np.einsum('pit,ij,pjt->pt', onehot, G, onehot)/nt).sum(1)/np.trace(G)
    return float(stats[0]), float(stats[1:].mean())


def patients_with_both(cores, meta):
    m = meta.loc[[c for c in cores if c in meta.index]]
    m = m[m.tumor.isin([0, 1]) & m.patient.notna()]
    both = m.groupby('patient').tumor.agg(lambda s: s.nunique() == 2)
    return m[m.patient.isin(both[both].index)]


def per_patient_difference(d, m):
    """Tumor minus adjacent normal mean Moran's I per patient (cores averaged within each group)."""
    x = pd.DataFrame(dict(v=[d[c]['mean'] for c in m.index], t=m.tumor.to_numpy(), p=m.patient.to_numpy()))
    g = x.groupby(['p', 't']).v.mean().unstack()
    return g[1.0]-g[0.0]


# ---------------------------------------------------------------------------------------------------- analyses
def tumor_normal(P, meta, sections, cells=None):
    """Tumor against adjacent normal cores of the same patients (group test permuting within patients)."""
    rows, curves = [], []
    meta = meta[meta.array == 'tTMA1'].set_index('core')
    for s in sections:
        for d in DEPTHS:
            prof = P[(s, d)]
            m = patients_with_both(prof, meta)
            vals = [prof[c]['values'] for c in m.index]
            res = {mode: rmi.group_test(vals, m.tumor.astype(int).to_numpy(), mode=mode, permutations=PERMUTATIONS,
                                        strata=m.patient.to_numpy()) for mode in ['full', 'centered']}
            diff = per_patient_difference(prof, m)
            row = dict(analysis='tumor_normal', array='tTMA1', section=s, depth=d, cores=len(m), groups=len(diff),
                       P=res['full'].pvalue, P_centered=res['centered'].pvalue, effect=float(diff.median()),
                       positive=float((diff > 0).mean()))
            if cells is not None:
                row['P_size_matched'], row['effect_size_matched'] = size_matched(cells[s], m, d)
            rows.append(row)
            if d == 20:
                Q = pd.DataFrame([np.sort(prof[c]['values'])[::-1][np.minimum((GRID*len(prof[c]['values'])).astype(int),
                                  len(prof[c]['values'])-1)] for c in m.index], index=m.index)
                tumor = Q[m.tumor == 1].groupby(m.patient[m.tumor == 1]).mean()
                normal = Q[m.tumor == 0].groupby(m.patient[m.tumor == 0]).mean().loc[tumor.index]
                curves.append(pd.DataFrame(dict(section=s, rank=GRID, tumor=tumor.mean().to_numpy(),
                                                normal=normal.mean().to_numpy(),
                                                difference=(tumor-normal).mean().to_numpy(),
                                                patients=len(tumor))))
    return rows, pd.concat(curves, ignore_index=True)


def size_matched(cells, m, d, seed=0):
    """Same test after subsampling every core of a patient to the patient's smallest core."""
    rng = np.random.default_rng(seed)
    cells = cells[cells.core.isin(m.index)]
    size = cells.groupby('core').size()
    smallest = size.loc[m.index].groupby(m.patient).min()
    vals, grp, strata, means = [], [], [], []
    for c, g in cells.groupby('core', sort=False):
        g = g.iloc[np.sort(rng.choice(len(g), smallest[m.loc[c, 'patient']], replace=False))]
        try:
            p = rmi.profile(g[['x', 'y']].to_numpy(), g[f'k{d}'].to_numpy(), k=K, min_cells=MIN_CELLS)
        except ValueError:
            continue
        vals.append(p.values)
        grp.append(int(m.loc[c, 'tumor']))
        strata.append(m.loc[c, 'patient'])
        means.append(p.mean)
    r = rmi.group_test(vals, grp, mode='full', permutations=PERMUTATIONS, strata=strata)
    x = pd.DataFrame(dict(v=means, t=grp, p=strata)).groupby(['p', 't']).v.mean().unstack().dropna()
    return r.pvalue, float((x[1]-x[0]).median())


def patient_identity(P, meta, sections):
    """Tumor cores of one patient against those of other patients with the same cancer type."""
    rows = []
    meta = meta[meta.array == 'tTMA1'].set_index('core')
    for s in sections:
        for d in DEPTHS:
            prof = P[(s, d)]
            m = meta.loc[[c for c in prof if c in meta.index]]
            m = m[(m.tumor == 1) & m.patient.notna()]
            n = m.patient.value_counts()
            m = m[m.patient.isin(n[n >= 2].index)]
            vals = [prof[c]['values'] for c in m.index]
            r = rmi.group_test(vals, m.patient.to_numpy(), mode='full', permutations=PERMUTATIONS,
                               strata=m.type.to_numpy())
            share, null = dispersion_null(embed([prof[c] for c in m.index]), m.patient.to_numpy(), m.type.to_numpy())
            rows.append(dict(analysis='patient_identity', array='tTMA1', section=s, depth=d, cores=len(m),
                             groups=m.patient.nunique(), P=r.pvalue, effect=share, chance=null))
    return rows


def patient_agreement(P, meta, sections):
    """Across sections: correlation of per-patient tumor-normal differences, and matching of patients' tumor
    barycenters among patients with the same cancer type."""
    rows = []
    meta = meta[meta.array == 'tTMA1'].set_index('core')
    for a, b in itertools.combinations(sections, 2):
        for da, db in DEPTH_PAIRS:
            A, B = P[(a, da)], P[(b, db)]
            x, y = per_patient_difference(A, patients_with_both(A, meta)), per_patient_difference(B, patients_with_both(B, meta))
            shared = x.index.intersection(y.index)
            if len(shared) >= 8:
                rows.append(dict(analysis='patient_difference_agreement', array='tTMA1', section=a, section_b=b,
                                 depth=da, depth_b=db, groups=len(shared), effect=spearmanr(x[shared], y[shared])[0]))
            ca = [c for c in A if c in meta.index and meta.loc[c, 'tumor'] == 1 and meta.loc[c, 'patient'] == meta.loc[c, 'patient']]
            cb = [c for c in B if c in meta.index and meta.loc[c, 'tumor'] == 1 and meta.loc[c, 'patient'] == meta.loc[c, 'patient']]
            pa, pb = meta.loc[ca, 'patient'].to_numpy(), meta.loc[cb, 'patient'].to_numpy()
            pids = sorted(set(pa) & set(pb))
            if len(pids) < 8:
                continue
            X = embed([A[c] for c in ca]+[B[c] for c in cb])
            XA, XB = X[:len(ca)], X[len(ca):]
            BA = np.array([XA[pa == p].mean(0) for p in pids])
            BB = np.array([XB[pb == p].mean(0) for p in pids])
            D = cdist(BA, BB)
            ty = np.array([meta[meta.patient == p].type.iloc[0] for p in pids])
            same = ty[:, None] == ty[None]
            hits, chance = [], []
            for M in [D, D.T]:
                for i in range(len(pids)):
                    others = same[i] & (np.arange(len(pids)) != i)
                    hits.append(float(np.all(M[i, i] < M[i, others])))
                    chance.append(1/(1+others.sum()))
            rows.append(dict(analysis='patient_matching', array='tTMA1', section=a, section_b=b, depth=da, depth_b=db,
                             groups=len(pids), effect=float(np.mean(hits)), chance=float(np.mean(chance))))
    return rows


def typed(P, meta, s, d):
    """Cores of a section with their tissue type, keeping types with at least two cores (markers excluded)."""
    array = section_info(s)['array']
    meta = meta[(meta.array == array) & ~meta.marker].set_index('core')
    prof = P[(s, d)]
    cores = [c for c in prof if c in meta.index]
    t = meta.loc[cores, 'type'].to_numpy()
    n = pd.Series(t).value_counts()
    keep = np.isin(t, n[n >= 2].index)
    return [c for c, k in zip(cores, keep) if k], t[keep]


def tissue_within(P, meta, sections):
    """Share of the profile dispersion between tissue-type barycenters, with a group test over types."""
    rows = []
    for s in sections:
        for d in DEPTHS:
            cores, t = typed(P, meta, s, d)
            prof = P[(s, d)]
            r = rmi.group_test([prof[c]['values'] for c in cores], t, mode='full', permutations=PERMUTATIONS)
            share, null = dispersion_null(embed([prof[c] for c in cores]), t)
            rows.append(dict(analysis='tissue_type', array=section_info(s)['array'], section=s, depth=d,
                             cores=len(cores), groups=len(set(t)), P=r.pvalue, effect=share, chance=null))
    return rows


def tissue_across(P, meta, sections):
    """Across sections of one array: matching of tissue-type barycenters (both directions) and Mantel correlation
    of the between-type distances, for profiles, (mean, SD) and ranked composition."""
    rows, distances = [], []
    for a, b in itertools.combinations(sections, 2):
        if section_info(a)['array'] != section_info(b)['array']:
            continue
        for da, db in DEPTH_PAIRS:
            ca, ta = typed(P, meta, a, da)
            cb, tb = typed(P, meta, b, db)
            types = sorted(set(ta) & set(tb))
            ka, kb = np.isin(ta, types), np.isin(tb, types)
            ca, ta, cb, tb = [c for c, k in zip(ca, ka) if k], ta[ka], [c for c, k in zip(cb, kb) if k], tb[kb]
            for kind in ['profile', 'mean_sd', 'composition']:
                X = embed([P[(a, da)][c] for c in ca]+[P[(b, db)][c] for c in cb], kind)
                XA, XB = X[:len(ca)], X[len(ca):]
                BA = np.array([XA[ta == t].mean(0) for t in types])
                BB = np.array([XB[tb == t].mean(0) for t in types])
                D = cdist(BA, BB)
                rk = np.r_[truth_ranks(D), truth_ranks(D.T)]
                r, p = mantel(cdist(BA, BA), cdist(BB, BB))
                rows.append(dict(analysis='tissue_matching', array=section_info(a)['array'], section=a, section_b=b,
                                 depth=da, depth_b=db, descriptor=kind, groups=len(types), effect=float(np.mean(rk == 1)),
                                 chance=1/len(types), auc=float(np.mean((len(types)-rk)/(len(types)-1))),
                                 mantel=r, P=p))
                if kind == 'profile' and da == db == 20:
                    distances.append(pd.DataFrame(D, index=types, columns=types).rename_axis('type_a').reset_index()
                                     .melt('type_a', var_name='type_b', value_name='W2').assign(section=a, section_b=b))
    return rows, pd.concat(distances, ignore_index=True)


def single_cores(P, meta, sections):
    """The same core across two sections, among all cores both sections share (markers excluded)."""
    rows = []
    markers = set(zip(meta.loc[meta.marker, 'array'], meta.loc[meta.marker, 'core']))
    for a, b in itertools.combinations(sections, 2):
        array = section_info(a)['array']
        if array != section_info(b)['array']:
            continue
        for da, db in [(20, 20)]:
            shared = sorted((set(P[(a, da)]) & set(P[(b, db)])) - {c for arr, c in markers if arr == array}, key=int)
            for kind in ['profile', 'mean_sd', 'composition']:
                X = embed([P[(a, da)][c] for c in shared]+[P[(b, db)][c] for c in shared], kind)
                D = cdist(X[:len(shared)], X[len(shared):])
                rk = np.r_[truth_ranks(D), truth_ranks(D.T)]
                n = len(shared)
                rows.append(dict(analysis='single_core', array=array, section=a, section_b=b, depth=da, depth_b=db,
                                 descriptor=kind, cores=n, effect=float(np.mean(rk == 1)), chance=1/n,
                                 auc=float(np.mean((n-rk)/(n-1)))))
    return rows


# ---------------------------------------------------------------------------------------------------- driver
def save_csv(table, path):
    """Write a table atomically, so that an interrupted run never leaves a partial file behind."""
    path = Path(path)
    tmp = path.with_name('.tmp-'+path.name)
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def cached(path, make):
    """Read a finished step from disk, or run it and save it, so that an interrupted run resumes."""
    path = Path(path)
    if path.exists():
        return pd.read_csv(path, dtype={'core': str})
    table = make()
    save_csv(table, path)
    return table


def compute(data_dir, output, workers=1):
    """Cluster every section, build core profiles and run all comparisons; every step is cached under ``output``.
    ``data_dir`` holds the benchmark's IST_benchmarking_H5AD.zip (Zenodo 10.5281/zenodo.16847476; also accepted as
    h5ad.zip) and Source_Data.zip (Zenodo 10.5281/zenodo.16848917)."""
    data_dir, output = Path(data_dir), Path(output)
    h5ad_zip = next(p for p in [data_dir/'IST_benchmarking_H5AD.zip', data_dir/'h5ad.zip'] if p.exists())
    out, cache = output/'tma', output/'tma_cells'
    parts = out/'parts'
    for d in [out, cache, parts]:
        d.mkdir(parents=True, exist_ok=True)
    meta = core_metadata(data_dir/'Source_Data.zip')
    save_csv(meta, out/'core_metadata.csv')
    info = []
    with zipfile.ZipFile(h5ad_zip) as z:
        names = sorted(n[:-5] for n in z.namelist() if n.endswith('.h5ad') and not n.startswith('__MACOSX'))
        for name in names:
            path, stats_path = cache/f'{name}.npz', cache/f'{name}.json'
            if not (path.exists() and stats_path.exists()):
                t0 = time.time()
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    z.extract(name+'.h5ad', tmp)
                    table, stats = cluster_section(Path(tmp)/(name+'.h5ad'))
                tmp = path.with_name('.tmp-'+path.name)
                np.savez_compressed(tmp, **{c: table[c].to_numpy().astype(str if c == 'core' else table[c].dtype)
                                            for c in table.columns})
                stats_path.write_text(json.dumps(stats))
                tmp.replace(path)
                print(name, 'clustered in', round(time.time()-t0), 's', flush=True)
            stats = json.loads(stats_path.read_text())
            info.append(dict(section_info(name), **stats, included=stats['kept'] >= MIN_SECTION_CELLS))

    def cells(name):
        with np.load(cache/f'{name}.npz') as z:
            return pd.DataFrame({k: z[k] for k in z.files})
    sections = pd.DataFrame(info)
    inc = sections[sections.included].section.tolist()
    for name in inc:
        if not (cache/f'{name}.values.csv.gz').exists():
            c, v = section_profiles(cells(name), name)
            save_csv(c, cache/f'{name}.cores.csv.gz')
            save_csv(v, cache/f'{name}.values.csv.gz')
    if not (out/'core_profiles.csv.gz').exists():
        save_csv(pd.concat([pd.read_csv(cache/f'{n}.cores.csv.gz', dtype={'core': str}) for n in inc]), out/'cores.csv.gz')
        save_csv(pd.concat([pd.read_csv(cache/f'{n}.values.csv.gz', dtype={'core': str}) for n in inc]), out/'core_profiles.csv.gz')
    P, cores = load(out)
    medians = {n: float(np.median(np.load(cache/f'{n}.npz')['counts'])) for n in sections.section}
    sections['median_counts'] = sections.section.map(medians)
    sections['cores'] = sections.section.map(cores[cores.depth == 20].groupby('section').core.nunique())
    save_csv(sections, out/'sections.csv')
    by_array = {a: [s for s in inc if section_info(s)['array'] == a] for a in ['tTMA1', 'tTMA2', 'nTMA']}
    results = []
    for s in by_array['tTMA1']:
        def run(s=s):
            rows, curves = tumor_normal(P, meta, [s], {s: cells(s)})
            save_csv(curves, parts/f'curves_{s}.csv')
            return pd.DataFrame(rows)
        results.append(cached(parts/f'tumor_normal_{s}.csv', run))
        results.append(cached(parts/f'patient_identity_{s}.csv', lambda s=s: pd.DataFrame(patient_identity(P, meta, [s]))))
    results.append(cached(parts/'patient_agreement.csv', lambda: pd.DataFrame(patient_agreement(P, meta, by_array['tTMA1']))))
    typed_sections = by_array['nTMA']+by_array['tTMA2']
    results.append(cached(parts/'tissue_within.csv', lambda: pd.DataFrame(tissue_within(P, meta, typed_sections))))

    def across():
        rows, distances = tissue_across(P, meta, typed_sections)
        save_csv(distances, out/'tissue_distances.csv.gz')
        return pd.DataFrame(rows)
    results.append(cached(parts/'tissue_across.csv', across))
    results.append(cached(parts/'single_cores.csv', lambda: pd.DataFrame(single_cores(P, meta, inc))))
    save_csv(pd.concat(results, ignore_index=True), out/'results.csv.gz')
    save_csv(pd.concat([pd.read_csv(parts/f'curves_{s}.csv') for s in by_array['tTMA1']]), out/'tumor_normal_curves.csv.gz')
    record = dict(depths=list(DEPTHS), k=K, min_cells=MIN_CELLS, min_core_cells=MIN_CORE, min_counts=MIN_COUNTS,
                  components=COMPONENTS, fit_cells=FIT_CELLS, min_section_cells=MIN_SECTION_CELLS,
                  permutations=PERMUTATIONS, sections=len(inc),
                  excluded=sections[~sections.included].section.tolist(), versions=dict(rankedmi=rmi.__version__))
    (out/'record.json').write_text(json.dumps(record, indent=1))
    return out
