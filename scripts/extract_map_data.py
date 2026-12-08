"""Select the brain sections drawn as tissue maps and store their cell positions and class labels.

Selection uses only the included derived data:
- one representative section per AP group: the medoid under squared mean-centered W2 distance;
- one moment-matched pair: among section pairs whose profile means and SDs both differ by
  less than 0.005, the pair with the largest full-profile W2 distance;
- one composition-matched pair (analysis.composition): among pairs in the lowest 5% of class-composition
  distance, the pair with the largest full-profile W2 distance.
Cell coordinates and class labels are then read from the separately stored cell-level inputs.
"""
from pathlib import Path
import argparse
import json
import sys
import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis.composition import composition_match

BASE = Path(__file__).resolve().parents[1]
AXIS = BASE/'data/derived/axis'
OUT = BASE/'data/derived/maps'
TOLERANCE = 0.005


def select_sections():
    sections = pd.read_csv(AXIS/'ap_regions.csv.gz')
    names = list(np.load(AXIS/'profiles.npz').keys())
    assert names == sections.section.tolist()
    centered = np.load(AXIS/'centered_distances.npy')
    full = np.load(AXIS/'full_distances.npy')
    medoids = {}
    for group, frame in sections.groupby('AP_region'):
        ids = frame.index.to_numpy()
        cost = (centered[np.ix_(ids, ids)]**2).sum(axis=1)
        medoids[int(group)] = sections.section.iloc[ids[np.argmin(cost)]]
    mean, sd = sections.mean_I.to_numpy(), sections.sd_I.to_numpy()
    i, j = np.triu_indices(len(sections), 1)
    matched = (np.abs(mean[i]-mean[j]) < TOLERANCE) & (np.abs(sd[i]-sd[j]) < TOLERANCE)
    best = np.flatnonzero(matched)[np.argmax(full[i[matched], j[matched]])]
    pair = [sections.section.iloc[i[best]], sections.section.iloc[j[best]]]
    record = dict(
        representative_rule='medoid of each AP group under squared mean-centered W2 distance',
        representatives={f'G{g}': s for g, s in medoids.items()},
        matched_pair_rule=f'largest full-profile W2 among pairs with |mean difference| and |SD difference| < {TOLERANCE}',
        matched_pair=pair, matched_pairs=int(matched.sum()),
        matched_pair_full_W2=float(full[i[best], j[best]]),
        median_full_W2_all_pairs=float(np.median(full[i, j])),
        all_pairs=int(len(i)))
    composition = composition_match(BASE/'data/derived')
    record.update(
        composition_pair_rule='largest full-profile W2 among pairs in the lowest 5% of total-variation distance '
                              'between class fractions whose unshared eligible classes hold <0.2% of cells',
        composition_pair=list(composition['pair']), composition_pair_tv=composition['tv'],
        composition_pair_full_W2=composition['full_W2'])
    return record


def read_section(path):
    with h5py.File(path) as h:
        xy = h['axis_xy_mm'][:].astype(np.float32)
        group = h['obs/class']
        classes = group['categories'].asstr()[:][group['codes'][:]]
    return xy, classes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=BASE.parent/'Zenodo_inputs')
    args = parser.parse_args()
    record = select_sections()
    shown = sorted(set(record['representatives'].values()) | set(record['matched_pair']) |
                   set(record['composition_pair']))
    arrays = {}
    for name in shown:
        xy, classes = read_section(args.data_dir/'brain'/(name.replace('Zhuang-', '')+'.h5'))
        names, codes = np.unique(classes, return_inverse=True)
        arrays[name+'__xy'] = xy
        arrays[name+'__code'] = codes.astype(np.uint8)
        arrays[name+'__classes'] = names.astype('U40')
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT/'map_sections.npz', **arrays)
    (OUT/'map_selection.json').write_text(json.dumps(record, indent=2)+'\n')
    print('Stored maps for '+', '.join(shown)+'.')


if __name__ == '__main__':
    main()
