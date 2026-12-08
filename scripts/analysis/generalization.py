"""Profiles beyond the ABCA-1 series: a second mouse brain (Zhuang-ABCA-2).

Whole sections are compared between animals, so composition descriptors use population fractions rather than raw
counts. Labelled descriptors, which need matched labels, are kept as references.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .spatial import KNNMoran, w2_squared
from .core import spatial_controls

K_NEIGHBORS = 10
MIN_CELLS = 10
PROFILE_METHODS = ['profile', 'centered', 'standardized']
DESCRIPTORS = PROFILE_METHODS+['mean_sd', 'neighbor_agreement', 'entropy_deficit', 'ranked_abundance',
                                'labelled_I', 'labelled_composition']


def sample_summary(xy, labels, groups=None, names=None):
    """Moran's I per eligible population and scalar spatial controls for one sample."""
    codes, labels = np.unique(labels, return_inverse=True) if names is None else (names, labels)
    graph = KNNMoran(xy, groups=groups, k=K_NEIGHBORS)
    values = graph(labels, len(codes))
    counts = np.bincount(labels, minlength=len(codes))
    eligible = (counts >= MIN_CELLS) & (counts < len(labels))
    controls, _ = spatial_controls(labels, graph.neighbors)
    return dict(populations=np.asarray(codes)[eligible], I=values[eligible], counts=counts[eligible],
                all_populations=np.asarray(codes), all_counts=counts, controls=controls,
                median_kth=float(np.median(graph.kth_distance)))


def descriptor_distance(a, b, method):
    if method in PROFILE_METHODS:
        va, vb = a['I'], b['I']
        if method == 'centered':
            va, vb = va-va.mean(), vb-vb.mean()
        if method == 'standardized':
            va, vb = (va-va.mean())/va.std(), (vb-vb.mean())/vb.std()
        return float(np.sqrt(w2_squared(va, vb)))
    if method == 'mean_sd':
        return float(np.hypot(a['I'].mean()-b['I'].mean(), a['I'].std()-b['I'].std()))
    if method in ('neighbor_agreement', 'entropy_deficit'):
        return abs(a['controls'][method]-b['controls'][method])
    if method == 'ranked_abundance':
        fa, fb = a['all_counts']/a['all_counts'].sum(), b['all_counts']/b['all_counts'].sum()
        return float(np.sqrt(w2_squared(fa[fa > 0], fb[fb > 0])))
    if method == 'labelled_I':
        ia, ib = dict(zip(a['populations'], a['I'])), dict(zip(b['populations'], b['I']))
        shared = sorted(set(ia) & set(ib))
        return float(np.sqrt(np.mean([(ia[p]-ib[p])**2 for p in shared]))) if len(shared) >= 3 else np.inf
    if method == 'labelled_composition':
        names = sorted(set(a['all_populations']) | set(b['all_populations']))
        fa = dict(zip(a['all_populations'], a['all_counts']/a['all_counts'].sum()))
        fb = dict(zip(b['all_populations'], b['all_counts']/b['all_counts'].sum()))
        return float(np.sqrt(np.sum([(fa.get(p, 0)-fb.get(p, 0))**2 for p in names])))
    raise ValueError(method)


def distance_matrix(queries, references, method):
    return np.array([[descriptor_distance(q, r, method) for r in references] for q in queries])


def nearest(distances, allowed=None):
    """Index of the nearest reference per query; ties share credit through the returned weights."""
    d = distances.copy()
    if allowed is not None:
        d[~allowed] = np.inf
    best = np.isclose(d, d.min(axis=1, keepdims=True), rtol=1e-10, atol=1e-12) & np.isfinite(d)
    return best/best.sum(axis=1, keepdims=True)


def segment_mean(values, start, stop):
    """Exact mean of a ranked profile over the fractional-rank interval [start, stop)."""
    v = np.sort(np.asarray(values, float))[::-1]; edges = np.arange(len(v)+1)/len(v)
    lo, hi = np.clip(edges[:-1], start, stop), np.clip(edges[1:], start, stop)
    return float(np.sum(v*(hi-lo))/(stop-start))


def concentration(values):
    """Mean I over the top quarter of ranks minus the mean over the middle half; unchanged by a constant shift."""
    return segment_mean(values, 0, .25)-segment_mean(values, .25, .75)


def profile_table(samples, meta):
    rows = []
    for name, s in samples.items():
        for p, v, c in zip(s['populations'], s['I'], s['counts']):
            rows.append(dict(sample=name, population=p, I=float(v), count=int(c), **meta.get(name, {})))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ second mouse brain

def abca2(data_dir, output, reference_dir):
    """Class-level profiles of Zhuang-ABCA-2 and their correspondence to the ABCA-1 series."""
    out = Path(output)/'abca2'; out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(Path(data_dir)/'brain_ABCA2/Zhuang-ABCA-2_cells.csv.gz',
                        usecols=['section', 'x', 'y', 'z', 'class'])
    samples, meta = {}, {}
    for section, frame in cells.groupby('section'):
        samples[section] = sample_summary(frame[['x', 'y']].to_numpy(float), frame['class'].to_numpy())
        meta[section] = dict(z=float(frame.z.iloc[0]), n_cells=len(frame))
    table = profile_table(samples, meta)
    table.to_csv(out/'abca2_class_values.csv.gz', index=False)
    summary = pd.DataFrame([dict(section=s, z=meta[s]['z'], n_cells=meta[s]['n_cells'], K=len(v['I']),
                                 mean_I=v['I'].mean(), sd_I=v['I'].std(),
                                 leading_population=v['populations'][np.argmax(v['I'])]) for s, v in samples.items()])
    # ABCA-1 reference: the same class-level profiles that define Fig. 2
    ref = Path(reference_dir)
    regions = pd.read_csv(ref/'axis/ap_regions.csv.gz')
    values = pd.read_csv(ref/'axis/class_values.csv.gz')
    reference = {}
    for section, frame in values.groupby('section'):
        reference[section] = dict(populations=frame.population.to_numpy()[frame.eligible.to_numpy()],
                                  I=frame.I.to_numpy()[frame.eligible.to_numpy()],
                                  all_populations=frame.population.to_numpy(), all_counts=frame.n.to_numpy(),
                                  counts=frame.n.to_numpy()[frame.eligible.to_numpy()])
    names = regions.section.tolist(); ref_z = regions.set_index('section').loc[names, 'z'].to_numpy()
    queries = summary.sort_values('z').section.tolist()
    q_z = summary.set_index('section').loc[queries, 'z'].to_numpy()
    rows, matches = [], []
    for method in ['profile', 'centered', 'standardized', 'mean_sd', 'ranked_abundance', 'labelled_I',
                   'labelled_composition']:
        d = distance_matrix([samples[q] for q in queries], [reference[r] for r in names], method)
        weight = nearest(d)
        matched_z = weight@ref_z
        error = np.abs(matched_z-q_z)
        rows.append(dict(method=method, median_abs_error_mm=float(np.median(error)),
                         within_0p5mm=float(np.mean(error <= .5)), spearman=float(spearmanr(q_z, matched_z)[0])))
        for q, z, mz in zip(queries, q_z, matched_z):
            matches.append(dict(method=method, section=q, z=z, matched_z=float(mz)))
    pd.DataFrame(rows).to_csv(out/'abca2_matching_summary.csv.gz', index=False)
    pd.DataFrame(matches).to_csv(out/'abca2_matches.csv.gz', index=False)
    # Regional groups: ABCA-1 boundaries applied to CCF positions of ABCA-2 sections
    cuts = json.loads((ref/'axis/ap_region_record.json').read_text())['boundary_midpoints_mm']
    summary['AP_region'] = 1+np.searchsorted(np.asarray(cuts), summary.z.to_numpy())
    summary['concentration'] = [concentration(samples[s]['I']) for s in summary.section]
    summary.to_csv(out/'abca2_sections.csv.gz', index=False)
    # Shape along the axis in both animals: ABCA-1 concentration interpolated at ABCA-2 positions
    ref_conc = np.array([concentration(reference[r]['I']) for r in names])
    at_z = np.interp(summary.z.to_numpy(), ref_z, ref_conc)
    # Independent segmentation of ABCA-2 with the ABCA-1 procedure (centered profiles, four groups, >=10 sections)
    from .segmentation import segment_profiles, boundaries
    ordered = summary.sort_values(['z', 'section']).reset_index(drop=True)
    centered = distance_matrix([samples[s] for s in ordered.section], [samples[s] for s in ordered.section],
                               'centered')
    own, cost = segment_profiles(centered)
    sensitivity = []
    for method in PROFILE_METHODS:
        d = centered if method == 'centered' else distance_matrix(
            [samples[s] for s in ordered.section], [samples[s] for s in ordered.section], method)
        for minimum in [10, 12, 15]:
            ll, c = segment_profiles(d, min_sections=minimum)
            sensitivity.append(dict(descriptor=method, min_sections=minimum, **{f'cut{i+1}': b for i, b in
                                    enumerate(boundaries(ordered, ll))}, dispersion=c))
    pd.DataFrame(sensitivity).to_csv(out/'abca2_segmentation_sensitivity.csv.gz', index=False)
    record = dict(abca1_boundaries_mm=cuts, abca2_boundaries_mm=boundaries(ordered, own), abca2_dispersion=cost,
                  concentration_pearson=float(np.corrcoef(summary.concentration, at_z)[0, 1]),
                  concentration_spearman=float(spearmanr(summary.concentration, at_z)[0]),
                  concentration_median_by_group={
                      'ABCA-1': {int(g): float(np.median(ref_conc[regions.set_index('section').loc[names, 'AP_region']
                                                                  .to_numpy() == g])) for g in range(1, 5)},
                      'ABCA-2': {int(g): float(f.concentration.median()) for g, f in summary.groupby('AP_region')}},
                  leading_by_group={int(g): f.leading_population.value_counts().to_dict()
                                    for g, f in summary.groupby('AP_region')},
                  sections_by_group={int(g): int(len(f)) for g, f in summary.groupby('AP_region')},
                  n_cells=int(summary.n_cells.sum()), n_sections=int(len(summary)))
    (out/'abca2_record.json').write_text(json.dumps(record, indent=2)+'\n')
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)
    return summary
