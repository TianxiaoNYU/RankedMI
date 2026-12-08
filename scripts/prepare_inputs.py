"""Write the compact, metadata-only input for the second mouse brain (Zhuang-ABCA-2).

Only cell coordinates, sample identifiers and native annotations are kept; no expression values.

Sources
- Zhuang-ABCA-2 (one male mouse, 66 coronal MERFISH sections; Allen Brain Cell Atlas release files):
  ABCA_2/cell_metadata.csv. Cluster aliases are mapped to class, subclass, supertype and cluster with the
  taxonomy columns of ABCA_1/cell_metadata_with_cluster_annotation.csv (both from the same release).

Example
  python scripts/prepare_inputs.py --output Zenodo_inputs --biccn BICCN
"""
from pathlib import Path
import argparse
import pandas as pd

TAXONOMY = ['class', 'subclass', 'supertype', 'cluster']


def abca2(biccn, output):
    out = output/'brain_ABCA2'; out.mkdir(parents=True, exist_ok=True)
    taxonomy = []
    for chunk in pd.read_csv(biccn/'ABCA_1/cell_metadata_with_cluster_annotation.csv',
                             usecols=['cluster_alias']+TAXONOMY, chunksize=500_000):
        taxonomy.append(chunk.drop_duplicates('cluster_alias'))
    taxonomy = pd.concat(taxonomy).drop_duplicates('cluster_alias').sort_values('cluster_alias')
    taxonomy.to_csv(out/'abc_taxonomy_from_ABCA1.csv', index=False)
    taxonomy = taxonomy.set_index('cluster_alias')
    cells = pd.read_csv(biccn/'ABCA_2/cell_metadata.csv',
                        usecols=['cell_label', 'brain_section_label', 'cluster_alias', 'x', 'y', 'z'])
    mapped = cells.cluster_alias.isin(taxonomy.index)
    cells = cells[mapped].join(taxonomy, on='cluster_alias').rename(columns={'brain_section_label': 'section'})
    cells[['cell_label', 'section', 'x', 'y', 'z']+TAXONOMY].to_csv(out/'Zhuang-ABCA-2_cells.csv.gz', index=False)
    (out/'README.md').write_text(
        f'Zhuang-ABCA-2 cell metadata (Allen Brain Cell Atlas): {len(cells):,} cells in {cells.section.nunique()} '
        'coronal sections of one male mouse. Cluster aliases were mapped to class, subclass, supertype and cluster '
        'with the taxonomy columns of Zhuang-ABCA-1 (abc_taxonomy_from_ABCA1.csv); '
        f'{int((~mapped).sum())} cells whose alias is absent from that table were omitted. x and y are section '
        'coordinates and z the CCF-registered anterior-posterior position (mm).\n')
    print('ABCA-2 cells', len(cells), 'omitted', int((~mapped).sum()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--biccn', type=Path, required=True, help='Folder with ABCA_1 and ABCA_2 release files.')
    args = parser.parse_args()
    abca2(args.biccn, args.output)


if __name__ == '__main__':
    main()
