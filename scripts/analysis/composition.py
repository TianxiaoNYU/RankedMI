"""Composition-matched ABCA-1 sections: profile differences that class fractions do not register.

Composition distance is the total variation distance between class fractions. The example pair is the one with
the largest full-profile W2 among pairs whose composition distance lies in the lowest 5% of all 10,731 pairs and
whose eligible classes differ only in classes holding <0.2% of the cells of either section, so that the two
profiles rank essentially the same populations.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

QUANTILE = .05
MAX_UNSHARED = .002


def composition_match(derived):
    derived = Path(derived)
    values = pd.read_csv(derived/'axis/class_values.csv.gz')
    names = pd.read_csv(derived/'axis/ap_regions.csv.gz').sort_values(['z', 'section']).section.tolist()
    full = np.load(derived/'axis/full_distances.npy')
    centered = np.load(derived/'axis/centered_distances.npy')
    populations = sorted(values.population.unique())
    counts = values.pivot_table(index='section', columns='population', values='n', fill_value=0)
    fractions = counts.loc[names, populations].to_numpy(float)
    fractions = fractions/fractions.sum(axis=1, keepdims=True)
    eligible = values.pivot_table(index='section', columns='population', values='eligible', fill_value=False,
                                  aggfunc='first').loc[names, populations].to_numpy(bool)
    i, j = np.triu_indices(len(names), 1)
    tv = .5*np.abs(fractions[i]-fractions[j]).sum(axis=1)
    euclidean = np.sqrt(((fractions[i]-fractions[j])**2).sum(axis=1))
    unshared = eligible[i] != eligible[j]
    unshared_mass = np.maximum((fractions[i]*unshared).sum(axis=1), (fractions[j]*unshared).sum(axis=1))
    threshold = float(np.quantile(tv, QUANTILE))
    candidates = (tv <= threshold) & (unshared_mass < MAX_UNSHARED)
    best = int(np.argmax(np.where(candidates, full[i, j], -np.inf)))
    a, b = names[i[best]], names[j[best]]
    table = pd.DataFrame({a: fractions[i[best]], b: fractions[j[best]]}, index=populations)
    table = table[(table[a] > 0) | (table[b] > 0)]
    ia = values[values.section.eq(a)].set_index('population')
    ib = values[values.section.eq(b)].set_index('population')
    table['I_'+a] = ia.I.where(ia.eligible).reindex(table.index)
    table['I_'+b] = ib.I.where(ib.eligible).reindex(table.index)
    fw = full[i, j]
    return dict(pair=(a, b), fractions=table.sort_values(a, ascending=False),
                tv=float(tv[best]), tv_threshold=threshold, candidates=int(candidates.sum()),
                full_W2=float(fw[best]), full_W2_percentile=float(np.mean(fw < fw[best])),
                centered_W2=float(centered[i[best], j[best]]), median_full_W2=float(np.median(fw)),
                spearman_tv_full=float(spearmanr(tv, fw)[0]),
                spearman_tv_centered=float(spearmanr(tv, centered[i, j])[0]),
                spearman_euclidean_full=float(spearmanr(euclidean, fw)[0]), pairs=int(len(tv)))
