"""Recompute all 147 brain sections from separately stored observation metadata."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,time
import h5py
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from numba import njit
from .spatial import KNNMoran
from .core import make_half,seed
BASE=Path(__file__).resolve().parents[2]
ROOT=BASE
OUT=Path(os.environ.get('RANKEDMI_OUTPUT_DIR',str(BASE/'results/recomputed')))/'brain'
SOURCE=Path(os.environ.get('RANKEDMI_DATA_DIR',str(BASE.parent/'Zenodo_inputs')))/'brain'
LEVELS=['class','subclass','supertype','cluster']
METHODS=['profile','centered','standardized','mean_sd','mean','sd','neighbor_agreement','entropy_deficit','ranked_abundance','type_count','geometry']
B=99
def write_json(p, value):
    Path(p).write_text(json.dumps(value, indent=2) + '\n')

def read_col(h, key, missing=False):
    """One obs column; with missing=True, cells without a category (code -1) are returned as None."""
    g = h['obs/' + key]
    if isinstance(g, h5py.Group):
        codes = g['codes'][:]
        categories = g['categories'].asstr()[:]
        if missing:
            values = np.empty(len(codes), dtype=object)
            values[codes >= 0] = categories[codes[codes >= 0]]
            return values
        assert (codes >= 0).all(), key
        return categories[codes]
    return g.asstr()[:] if g.dtype.kind in 'OSU' else g[:]

@njit(cache=True)
def packed_features(labels, neighbors, indegrees, counts, offsets, eligible, h0):
    """Integer edge counts and exact local entropy, four nested native levels."""
    n, k = neighbors.shape
    hom = np.zeros(len(counts), np.int64)
    incoming = np.zeros(len(counts), np.int64)
    bins = np.zeros(len(counts), np.int64)
    entropy_sum = np.zeros(4)
    clog = np.zeros(k + 1)
    for c in range(1, k + 1):
        clog[c] = c * np.log(c)
    for i in range(n):
        for l in range(4):
            incoming[labels[i, l]] += indegrees[i]
        for e in range(k):
            j = neighbors[i, e]
            for l in range(4):
                a, b = labels[i, l], labels[j, l]
                hom[a] += int(a == b)
                bins[b] += 1
        for e in range(k):
            j = neighbors[i, e]
            for l in range(4):
                b = labels[j, l]
                c = bins[b]
                if c:
                    entropy_sum[l] += clog[c]
                    bins[b] = 0
    values = np.empty(len(eligible))
    for j in range(len(eligible)):
        a = eligible[j]
        values[j] = (hom[a]/(k*counts[a]) - incoming[a]/(k*n))/(1-counts[a]/n)
    controls = np.empty((4, 2))
    for l in range(4):
        chance, matching = 0., 0.
        for a in range(offsets[l], offsets[l+1]):
            chance += counts[a]*(counts[a]-1)/(n*(n-1))
            matching += hom[a]/(n*k)
        controls[l, 0] = (matching-chance)/(1-chance)
        controls[l, 1] = 1-(np.log(k)-entropy_sum[l]/(n*k))/h0[l]
    return values, controls

def chance_entropy(counts, n, k=10):
    m = np.arange(1, k+1)
    return np.log(k)-np.sum(hypergeom.pmf(m[None, :], n, counts[:, None], k)*(m*np.log(m))[None, :])/k

def section_task(path_string, randomizations=B):
    path = Path(path_string)
    sample = path.stem.split('Zhuang-')[-1].replace('_preprocessed', '')
    destination = OUT/'sections'/f'{sample}.npz'
    with h5py.File(path) as h:
        xy = np.column_stack([read_col(h, 'x'), read_col(h, 'y')]).astype(float)
        labels = np.empty((len(xy), 4), np.int32)
        names, counts, offsets = [], [], [0]
        for l, level in enumerate(LEVELS):
            values, codes, count = np.unique(read_col(h, level).astype(str), return_inverse=True, return_counts=True)
            names.append(values)
            labels[:, l] = codes
            counts.append(count)
            offsets.append(offsets[-1]+len(values))
    assert np.isfinite(xy).all()
    n = len(xy)
    for l in range(3):
        for fine in np.unique(labels[:, l+1]):
            assert len(np.unique(labels[labels[:, l+1] == fine, l])) == 1
    offsets = np.array(offsets, np.int32)
    full_counts = np.concatenate(counts)
    masks = np.stack([make_half(labels[:, 3], np.random.default_rng(seed('annotation-v8', sample, r))) for r in range(5)])
    saved = dict(full_counts=full_counts, type_offsets=offsets, masks=masks)
    for l, level in enumerate(LEVELS):
        saved['names_'+level] = names[l]
    for k in [5, 10, 20]:
        calc = KNNMoran(xy, k=k)
        values = np.concatenate([calc(labels[:, l], len(names[l])) for l in range(4)])
        saved[f'full_I_k{k}'] = values
        saved[f'full_radius_k{k}'] = np.array(np.median(calc.kth_distance))
    profile_offsets, eligible = [0], []
    for r in range(5):
        for side in range(2):
            for l in range(4):
                local = np.flatnonzero((counts[l] >= 10) & (counts[l] < n)) + offsets[l]
                eligible.extend(local)
                profile_offsets.append(len(eligible))
    profile_offsets = np.array(profile_offsets, np.int32)
    values = np.empty((randomizations+1, len(eligible)))
    controls = np.empty((randomizations+1, 10, 4, 2))
    radii = np.empty(10)
    abundances = np.empty(len(eligible))
    packed = labels + offsets[:-1]
    for r in range(5):
        for side in range(2):
            g = r*2+side
            mask = masks[r] if side == 0 else ~masks[r]
            calc = KNNMoran(xy[mask], k=10)
            lab = np.ascontiguousarray(packed[mask])
            count = np.bincount(lab.ravel(), minlength=offsets[-1]).astype(np.int64)
            h0 = np.array([chance_entropy(count[offsets[l]:offsets[l+1]], len(lab)) for l in range(4)])
            begin, end = profile_offsets[g*4], profile_offsets[(g+1)*4]
            elig = np.array(eligible[begin:end], np.int32)
            indegrees = np.bincount(calc.neighbors.ravel(), minlength=len(lab)).astype(np.int64)
            radii[g] = np.median(calc.kth_distance)
            abundances[begin:end] = count[elig]/len(lab)
            for b in range(-1, randomizations):
                shuffled = lab if b == -1 else lab[np.random.default_rng(seed('brain-spatial-controls-v1', sample, r, side, b)).permutation(len(lab))]
                v, c = packed_features(shuffled, calc.neighbors, indegrees, count, offsets, elig, h0)
                values[b+1, begin:end] = v
                controls[b+1, g] = c
    for a, b in zip(profile_offsets[:-1], profile_offsets[1:]):
        values[:, a:b].sort(axis=1)
        abundances[a:b].sort()
    assert np.isfinite(values).all() and np.isfinite(controls).all()
    saved.update(values=values, controls=controls, profile_offsets=profile_offsets, radii=radii, abundances=abundances)
    np.savez_compressed(destination, **saved)
    return dict(sample=sample, cells=n)
def compute(workers=3):
    files=sorted(SOURCE.glob('*.h5'));assert len(files)==147, 'Expected 147 brain metadata files.'
    (OUT/'sections').mkdir(parents=True,exist_ok=True)
    started=time.monotonic();completed=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(section_task,str(p)) for p in files]
        for job in as_completed(jobs):
            result=job.result();completed+=1
            print(f"Brain {completed}/147 {result['sample']} elapsed={time.monotonic()-started:.1f}s",flush=True)
    write_json(OUT/'analysis_settings.json',{'sections':147,'randomizations':B,'levels':LEVELS,'half_pairs':5,'minimum_population_cells':10,'k':10})
